"""Closed-Loop Val-12 Optimization Round 2 (H1..H6): Preserving Wide Complementary Scan & Testing Isolated Upgrades."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing as mp
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from control.terminal_bayes_controller import CalibratedBayesStopController
import scripts.eval_ieee_cl_benchmark as ev
from sim.procedural_rooms import generate_procedural_room, sample_diverse_episodes
from sim.propagation_sionna import Sionna3GHzEngine

VAL_12_IDS = list(range(34, 40)) + list(range(142, 148))
OUT_JSON = ev.RESULTS_DIR / "val12_closed_loop_hparam_j.json"

H_CONFIGS: Dict[str, Dict] = {
    "J0_Base": {
        "max_keyframes": 8, "keyframe_spacing_m": 0.65, "likelihood_temp": 2.5, "lik_nu": 5.0,
        "eig_weight": 1.0, "local_refine_dist_m": 3.6, "always_refresh_stale": False, "wide_gimbal_span": False,
        "tau": 0.87, "k_persist": 2, "verify_frac": 0.65, "verify_speed": 0.18, "early_term_d": 0.0,
    },
    "J1_Wide52_V22_T87": {
        "max_keyframes": 8, "keyframe_spacing_m": 0.65, "likelihood_temp": 2.5, "lik_nu": 5.0,
        "eig_weight": 1.0, "local_refine_dist_m": 4.2, "always_refresh_stale": False, "wide_gimbal_span": False,
        "tau": 0.87, "k_persist": 2, "verify_frac": 0.52, "verify_speed": 0.22, "early_term_d": 0.0,
    },
    "J2_Wide52_E14_T87": {
        "max_keyframes": 8, "keyframe_spacing_m": 0.65, "likelihood_temp": 2.5, "lik_nu": 5.0,
        "eig_weight": 1.0, "local_refine_dist_m": 4.2, "always_refresh_stale": False, "wide_gimbal_span": False,
        "tau": 0.87, "k_persist": 2, "verify_frac": 0.52, "verify_speed": 0.22, "early_term_d": 1.4,
    },
    "J3_WideGimbal116_T87": {
        "max_keyframes": 8, "keyframe_spacing_m": 0.65, "likelihood_temp": 2.5, "lik_nu": 5.0,
        "eig_weight": 1.0, "local_refine_dist_m": 4.2, "always_refresh_stale": False, "wide_gimbal_span": True,
        "tau": 0.87, "k_persist": 2, "verify_frac": 0.52, "verify_speed": 0.22, "early_term_d": 1.4,
    },
    "J4_WideGimbal116_BaseStop": {
        "max_keyframes": 8, "keyframe_spacing_m": 0.65, "likelihood_temp": 2.5, "lik_nu": 5.0,
        "eig_weight": 1.0, "local_refine_dist_m": 4.2, "always_refresh_stale": False, "wide_gimbal_span": True,
        "tau": 0.87, "k_persist": 2, "verify_frac": 0.65, "verify_speed": 0.18, "early_term_d": 0.0,
    },
}


class _HCalStop(CalibratedBayesStopController):
    def __init__(self, beta, tau, k_persist, verify_frac=0.65, verify_speed=0.18, early_term_d=0.0):
        super().__init__(beta=beta, tau=tau, k_persist=k_persist, min_travel_m=1.5, min_views=2)
        self.verify_frac = float(verify_frac)
        self.verify_speed = float(verify_speed)
        self.early_term_d = float(early_term_d)

    def update_plan_tick(self, robot_x, robot_y, wheel_dist_m, xy_x, xy_y, xy_w, mode_xy):
        d = super().update_plan_tick(robot_x, robot_y, wheel_dist_m, xy_x, xy_y, xy_w, mode_xy)
        q_t = float(d["q_t"])
        d_mode = float(d["d_mode"])
        if self.state == "TRACK" and wheel_dist_m >= self.min_travel_m and (
            q_t >= self.verify_frac * self.tau or (self.early_term_d > 0.0 and d_mode <= self.early_term_d)
        ):
            self.state = "VERIFY"
            d["state"] = "VERIFY"
            d["complementary_scan"] = True
            d["speed_cap_mps"] = self.verify_speed
        elif self.state == "VERIFY":
            d["speed_cap_mps"] = self.verify_speed
        return d


def _worker_room(rid: int) -> Tuple[int, List[Dict]]:
    base_beta = tuple(
        json.loads((ev.RESULTS_DIR / "val12_stopping_calibration.json").read_text(encoding="utf-8"))["V3_Omni"]["cal_full"]["beta"]
    )
    spec = generate_procedural_room(rid)
    is_hard = rid >= 100
    eps = sample_diverse_episodes(
        spec, n_episodes=4, seed=500_000 + rid * 31,
        min_sep_m=5.5 if is_hard else 4.5,
        min_geodesic_m=8.5 if is_hard else 5.5,
        prefer_deep_nlos=True,
    )
    p0s = [float(np.random.default_rng(700_000 + rid * 19).uniform(-16.0, 16.0)) for _ in range(4)]
    eng = Sionna3GHzEngine(
        spec, ev.CACHE_DIR, tx_pose=tuple(eps[0]["tx_pose"]), tx_pattern="iso",
        frequency_hz=3.0e9, max_depth=3, samples_per_src=150_000,
    )

    out: List[Dict] = []
    for ep in eps:
        ei = int(ep["ep_idx"])
        gf, gr = ev.compute_tx_geodesic_field(spec, ep["tx_pose"][0], ep["tx_pose"][1])
        seed = int(zlib.crc32(f"R{rid:03d}::{ei}".encode("utf-8")) & 0xFFFFF)
        for cname, cfg in H_CONFIGS.items():
            orig_cls = ev.WorldModelV3OmniBelief
            orig_cal = ev.build_calibrated_stop

            class _PatchBelief(orig_cls):
                def __init__(self, wm, wx, wy, **kw):
                    kw["max_keyframes"] = cfg["max_keyframes"]
                    kw["keyframe_spacing_m"] = cfg["keyframe_spacing_m"]
                    kw["likelihood_temp"] = cfg["likelihood_temp"]
                    kw["lik_nu"] = cfg["lik_nu"]
                    kw["eig_weight"] = cfg["eig_weight"]
                    kw["local_refine_dist_m"] = cfg["local_refine_dist_m"]
                    kw["always_refresh_stale"] = cfg["always_refresh_stale"]
                    kw["wide_gimbal_span"] = cfg["wide_gimbal_span"]
                    super().__init__(wm, wx, wy, **kw)

            ev.WorldModelV3OmniBelief = _PatchBelief
            ev.build_calibrated_stop = (
                lambda m, _c=cfg: _HCalStop(
                    base_beta, _c["tau"], _c["k_persist"], _c["verify_frac"], _c["verify_speed"], _c["early_term_d"]
                )
            )
            r = ev.run_single_episode(
                "V3_Omni", eng, spec, gf, gr, tuple(ep["robot_start"]), tuple(ep["tx_pose"]),
                p0s[ei], 3.0e9,
                {"suite": "val12_h", "cluster_id": f"R{rid:03d}", "archetype": "hard" if is_hard else "std",
                 "ep_idx": ei, "difficulty": "hard" if is_hard else "std", "n_walls_los": ep["n_walls_crossed"]},
                seed=seed,
            )
            ev.WorldModelV3OmniBelief = orig_cls
            ev.build_calibrated_stop = orig_cal
            r["method"] = cname
            out.append(r)
    return rid, out


def main() -> None:
    t0 = time.perf_counter()
    print(f"[VAL-12 CLOSED-LOOP H0..H6] 12 Val rooms x 4 eps x {len(H_CONFIGS)} configs = {48*len(H_CONFIGS)} runs...")
    all_r: List[Dict] = []
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_worker_room, rid): rid for rid in VAL_12_IDS}
        for i, fut in enumerate(as_completed(futs), 1):
            rid, rs = fut.result()
            all_r.extend(rs)
            print(f"  [{i}/12] Val R{rid:03d} done (elapsed={time.perf_counter()-t0:.1f}s)", flush=True)

    ev.print_suite_summary(all_r, "VAL-12 CLOSED-LOOP ALL (48 eps)")
    ev.print_suite_summary([r for r in all_r if r["difficulty"] == "std"], "VAL-12 CLOSED-LOOP STD (24 eps)")
    ev.print_suite_summary([r for r in all_r if r["difficulty"] == "hard"], "VAL-12 CLOSED-LOOP HARD (24 eps)")
    OUT_JSON.write_text(json.dumps(all_r), encoding="utf-8")
    print(f"[SAVED] {OUT_JSON} (elapsed={time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
