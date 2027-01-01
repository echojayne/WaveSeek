"""Val-12 Dual-Draw Closed-Loop Test: Eliminating Train/Eval VERIFY Covariate Shift in CalibratedBayesStop.

In `calibrate_stopping_val.py`, LORO stopping calibrators are fit on stop-disabled trajectories without
premature `VERIFY` speed-capping (`0.18 m/s` at `q_t >= 0.65*tau`), gimbal overrides, or `0.10 m` grid
shrink (`terminal_mode=True`). This script tests on strictly Val-12 ONLY (`val12_same` + `val12_4drw`,
96 eps total) whether aligning `CalibratedBayesStopController` to only brake/zoom on `HOLD` (`q_t >= tau`)
eliminates the `-4.2 pp` (`OLD_Scaled`) / `-20.8 pp` (`TunedA_Eq12`) closed-loop drop!
"""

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
DEPLOY_OLD = str(ROOT / "deployment" / "v3_omni_scaled")
DEPLOY_A = str(ROOT / "deployment" / "v3_omni_tuned_a")
EQ12_SCALES = [3.25, 2.10, 2.00, 2.00]
BETA_A = (2.2144, 0.47445, 0.49935, 1.02803, -0.05554, 1.91519)


class AlignedCalibratedStop(CalibratedBayesStopController):
    """CalibratedBayesStopController without premature VERIFY slowdown / covariate shift."""

    def __init__(self, *args, hold_only: bool = True, hold_speed: float = 0.14, **kwargs):
        super().__init__(*args, **kwargs)
        self.hold_only = hold_only
        self.hold_speed = hold_speed

    def update_plan_tick(self, *args, **kwargs) -> Dict[str, object]:
        out = super().update_plan_tick(*args, **kwargs)
        if self.hold_only:
            if self.state == "VERIFY":
                self.state = "TRACK"
                out["state"] = "TRACK"
                out["complementary_scan"] = False
                out["speed_cap_mps"] = None
            elif self.state == "HOLD":
                out["complementary_scan"] = True
                out["speed_cap_mps"] = self.hold_speed
        else:
            # Gentle VERIFY: only at q >= 0.85 * tau, speed cap 0.26, no gimbal override
            if self.state == "VERIFY":
                if float(out["q_t"]) < 0.85 * self.tau:
                    self.state = "TRACK"
                    out["state"] = "TRACK"
                    out["complementary_scan"] = False
                    out["speed_cap_mps"] = None
                else:
                    out["complementary_scan"] = False
                    out["speed_cap_mps"] = 0.26
        return out


def _worker(rid: int) -> Tuple[int, List[Dict]]:
    spec = generate_procedural_room(rid)
    is_hard = rid >= 100
    eps = sample_diverse_episodes(
        spec, n_episodes=4, seed=500_000 + rid * 31,
        min_sep_m=5.5 if is_hard else 4.5,
        min_geodesic_m=8.5 if is_hard else 5.5,
        prefer_deep_nlos=True,
    )
    p0_same = [float(np.random.default_rng(700_000 + rid * 19).uniform(-16.0, 16.0)) for _ in range(4)]
    rng4 = np.random.default_rng(700_000 + rid * 19)
    p0_4draw = [float(rng4.uniform(-16.0, 16.0)) for _ in range(4)]

    eng = Sionna3GHzEngine(
        spec, ev.CACHE_DIR, tx_pose=tuple(eps[0]["tx_pose"]), tx_pattern="iso",
        frequency_hz=3.0e9, max_depth=3, samples_per_src=150_000,
    )
    wm_old = ONNXSpatialEMWorldModelV3Omni(Path(DEPLOY_OLD), frequency_hz=3.0e9, mode_sigma_scales_override=[0.95] * 4)
    wm_a = ONNXSpatialEMWorldModelV3Omni(Path(DEPLOY_A), frequency_hz=3.0e9, mode_sigma_scales_override=EQ12_SCALES)

    cal_old = json.loads(ev.VAL_CALIB_PATH.read_text(encoding="utf-8"))["V3_Omni"]["cal_full"]
    b_old = tuple(cal_old["beta"])
    t_old = float(cal_old["best_op_fs_le_5pct"]["tau"])
    k_old = int(cal_old["best_op_fs_le_5pct"]["k_persist"])

    orig_get_wm = ev.get_world_model
    orig_build_stop = ev.build_calibrated_stop

    configs = [
        ("V0_OLD_Curr",  wm_old, lambda: CalibratedBayesStopController(beta=b_old, tau=t_old, k_persist=k_old)),
        ("V1_OLD_Gent",  wm_old, lambda: AlignedCalibratedStop(beta=b_old, tau=t_old, k_persist=k_old, hold_only=False)),
        ("V2_OLD_Hold",  wm_old, lambda: AlignedCalibratedStop(beta=b_old, tau=t_old, k_persist=k_old, hold_only=True)),
        ("V3_TA12_Hold", wm_a,   lambda: AlignedCalibratedStop(beta=BETA_A, tau=0.86, k_persist=3, hold_only=True)),
    ]

    out: List[Dict] = []
    for ptag, p0s in [("same", p0_same), ("4drw", p0_4draw)]:
        for cname, wm, stop_fn in configs:
            ev.get_world_model = lambda method, freq_hz, _w=wm: _w
            ev.build_calibrated_stop = lambda method, _f=stop_fn: _f()
            for ep in eps:
                ei = int(ep["ep_idx"])
                gf, gr = ev.compute_tx_geodesic_field(spec, ep["tx_pose"][0], ep["tx_pose"][1])
                seed = int(zlib.crc32(f"R{rid:03d}::{ei}".encode("utf-8")) & 0xFFFFF)
                r = ev.run_single_episode(
                    "V3_Omni", eng, spec, gf, gr, tuple(ep["robot_start"]), tuple(ep["tx_pose"]),
                    p0s[ei], 3.0e9,
                    {"suite": f"val12_{ptag}", "cluster_id": f"R{rid:03d}", "archetype": "hard" if is_hard else "std",
                     "ep_idx": ei, "difficulty": "hard" if is_hard else "std", "n_walls_los": ep["n_walls_crossed"]},
                    seed=seed,
                )
                r["method"] = cname
                out.append(r)

    ev.get_world_model = orig_get_wm
    ev.build_calibrated_stop = orig_build_stop
    return rid, out


def main() -> None:
    t0 = time.perf_counter()
    print("[VAL-12 VERIFY-ALIGNMENT TEST] V0..V3 on BOTH val12_same & val12_4drw (96 eps)...", flush=True)
    all_r: List[Dict] = []
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_worker, rid): rid for rid in VAL_12_IDS}
        for i, fut in enumerate(as_completed(futs), 1):
            rid, rs = fut.result()
            all_r.extend(rs)
            if i % 3 == 0 or i == 12:
                print(f"  [{i:2d}/12] elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    for s in ["val12_same", "val12_4drw"]:
        sub = [r for r in all_r if r["suite"] == s]
        ev.print_suite_summary(sub, f"VERIFY-ALIGN {s} ALL (48 eps)")
        ev.print_suite_summary([r for r in sub if r["difficulty"] == "hard"], f"VERIFY-ALIGN {s} HARD (24 eps)")

    ev.print_suite_summary(all_r, "COMBINED 96 VAL-12 EPISODES")
    out_p = ev.RESULTS_DIR / "val12_verify_align.json"
    out_p.write_text(json.dumps(all_r), encoding="utf-8")
    print(f"[SAVED] {out_p} (total={time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
