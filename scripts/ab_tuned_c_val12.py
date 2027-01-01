"""Controlled Val-12 Closed-Loop A/B Test: TunedC (and TunedA/B) weights vs OLD_Scaled under identical stop controller."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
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
from control.world_model_planner_v3_omni import ONNXSpatialEMWorldModelV3Omni
import scripts.eval_ieee_cl_benchmark as ev
from sim.procedural_rooms import generate_procedural_room, sample_diverse_episodes
from sim.propagation_sionna import Sionna3GHzEngine

VAL_12_IDS = list(range(34, 40)) + list(range(142, 148))
CONFIGS: Dict[str, Tuple[str, List[float], float]] = {
    "C0_TunedC_s100_T25": (str(ROOT / "deployment" / "v3_omni_tuned_c"), [1.00, 1.00, 1.00, 1.00], 2.5),
    "C1_TunedC_s085_T25": (str(ROOT / "deployment" / "v3_omni_tuned_c"), [0.85, 0.85, 0.85, 0.85], 2.5),
    "C2_TunedC_s075_T25": (str(ROOT / "deployment" / "v3_omni_tuned_c"), [0.75, 0.75, 0.75, 0.75], 2.5),
    "C3_TunedC_s085_T20": (str(ROOT / "deployment" / "v3_omni_tuned_c"), [0.85, 0.85, 0.85, 0.85], 2.0),
}


def _worker(rid: int) -> Tuple[int, List[Dict]]:
    cal_old = json.loads((ev.RESULTS_DIR / "val12_stopping_calibration.json").read_text(encoding="utf-8"))["V3_Omni"]["cal_full"]
    beta = tuple(cal_old["beta"])
    tau = float(cal_old["best_op_fs_le_5pct"]["tau"])
    k_p = int(cal_old["best_op_fs_le_5pct"]["k_persist"])

    spec = generate_procedural_room(rid)
    is_hard = rid >= 100
    eps = sample_diverse_episodes(
        spec, n_episodes=4, seed=500_000 + rid * 31,
        min_sep_m=5.5 if is_hard else 4.5,
        min_geodesic_m=8.5 if is_hard else 5.5,
        prefer_deep_nlos=True,
    )
    p0_shifts = [float(np.random.default_rng(700_000 + rid * 19).uniform(-16.0, 16.0)) for _ in range(4)]
    eng = Sionna3GHzEngine(
        spec, ev.CACHE_DIR, tx_pose=tuple(eps[0]["tx_pose"]), tx_pattern="iso",
        frequency_hz=3.0e9, max_depth=3, samples_per_src=150_000,
    )

    out: List[Dict] = []
    for cname, (deploy_dir, sc, lik_temp) in CONFIGS.items():
        wm = ONNXSpatialEMWorldModelV3Omni(Path(deploy_dir), frequency_hz=3.0e9, mode_sigma_scales_override=sc)
        orig_get_wm, orig_belief_cls, orig_cal = ev.get_world_model, ev.WorldModelV3OmniBelief, ev.build_calibrated_stop
        ev.get_world_model = lambda method, freq_hz, _w=wm: _w

        class _PatchBelief(orig_belief_cls):
            def __init__(self, wmod, wx, wy, **kw):
                kw["likelihood_temp"] = lik_temp
                super().__init__(wmod, wx, wy, **kw)

        ev.WorldModelV3OmniBelief = _PatchBelief
        ev.build_calibrated_stop = lambda m, _b=beta, _t=tau, _k=k_p: CalibratedBayesStopController(
            beta=_b, tau=_t, k_persist=_k, min_travel_m=1.5, min_views=2
        )
        for ep in eps:
            ei = int(ep["ep_idx"])
            gf, gr = ev.compute_tx_geodesic_field(spec, ep["tx_pose"][0], ep["tx_pose"][1])
            seed = int(zlib.crc32(f"R{rid:03d}::{ei}".encode("utf-8")) & 0xFFFFF)
            r = ev.run_single_episode(
                "V3_Omni", eng, spec, gf, gr, tuple(ep["robot_start"]), tuple(ep["tx_pose"]),
                p0_shifts[ei], 3.0e9,
                {"suite": "val12_c_ab", "cluster_id": f"R{rid:03d}", "archetype": "hard" if is_hard else "std",
                 "ep_idx": ei, "difficulty": "hard" if is_hard else "std", "n_walls_los": ep["n_walls_crossed"]},
                seed=seed,
            )
            r["method"] = cname
            out.append(r)
        ev.get_world_model, ev.WorldModelV3OmniBelief, ev.build_calibrated_stop = orig_get_wm, orig_belief_cls, orig_cal
    return rid, out


def main() -> None:
    t0 = time.perf_counter()
    print(f"[VAL-12 CONTROLLED A/B] {list(CONFIGS.keys())} x 48 eps...", flush=True)
    all_r: List[Dict] = []
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_worker, rid): rid for rid in VAL_12_IDS}
        for i, fut in enumerate(as_completed(futs), 1):
            rid, rs = fut.result()
            all_r.extend(rs)
            if i % 4 == 0 or i == 12:
                print(f"  [{i:2d}/12] elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    ev.print_suite_summary(all_r, "VAL-12 CONTROLLED A/B ALL (48 eps)")
    ev.print_suite_summary([r for r in all_r if r["difficulty"] == "std"], "VAL-12 CONTROLLED A/B STD (24 eps)")
    ev.print_suite_summary([r for r in all_r if r["difficulty"] == "hard"], "VAL-12 CONTROLLED A/B HARD (24 eps)")
    out_p = ev.RESULTS_DIR / "val12_ab_tuned_c.json"
    out_p.write_text(json.dumps(all_r), encoding="utf-8")
    print(f"[SAVED] {out_p} (total={time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
