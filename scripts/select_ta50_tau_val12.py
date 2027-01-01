"""Closed-Loop Val-12 Stopping Operating Point Selection for V3-Omni-Tuned-A (`T=5.0, [1,1,1,1], k=2`).

Uses strictly the Val-12 LORO-fitted logistic beta from `val12_a2_championship.json` (`TA_s100_T50`) and
selects the exact closed-loop Val-12 stopping threshold tau maximizing SR_stop & SPL subject to FStop <= 3/48.
ZERO test-set or ICASSP-2025 peeking!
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
DEPLOY_A = str(ROOT / "deployment" / "v3_omni_tuned_a")
TAUS = [
    ("TA50_k2_t84", 0.84, 2),
    ("TA50_k2_t88", 0.88, 2),
    ("TA50_k2_t91", 0.91, 2),
    ("TA50_k2_t94", 0.94, 2),
]


def _worker(rid: int) -> Tuple[int, List[Dict]]:
    champ = json.loads((ev.RESULTS_DIR / "val12_a2_championship.json").read_text(encoding="utf-8"))
    beta = tuple(champ["summary"]["TA_s100_T50"]["cal_full"]["beta"])

    spec = generate_procedural_room(rid)
    is_hard = rid >= 100
    eps = sample_diverse_episodes(
        spec, n_episodes=4, seed=500_000 + rid * 31,
        min_sep_m=5.5 if is_hard else 4.5,
        min_geodesic_m=8.5 if is_hard else 5.5,
        prefer_deep_nlos=True,
    )
    p0_rng = np.random.default_rng(700_000 + rid * 19)
    p0_shifts = [float(p0_rng.uniform(-16.0, 16.0)) for _ in range(4)]
    eng = Sionna3GHzEngine(
        spec, ev.CACHE_DIR, tx_pose=tuple(eps[0]["tx_pose"]), tx_pattern="iso",
        frequency_hz=3.0e9, max_depth=3, samples_per_src=150_000,
    )
    wm = ONNXSpatialEMWorldModelV3Omni(Path(DEPLOY_A), frequency_hz=3.0e9, mode_sigma_scales_override=[1.0]*4)

    out: List[Dict] = []
    for cname, tau, kp in TAUS:
        orig_get_wm, orig_belief_cls, orig_cal = ev.get_world_model, ev.WorldModelV3OmniBelief, ev.build_calibrated_stop
        ev.get_world_model = lambda method, freq_hz, _w=wm: _w

        class _PatchBelief(orig_belief_cls):
            def __init__(self, wmod, wx, wy, **kw):
                kw["likelihood_temp"] = 5.0
                super().__init__(wmod, wx, wy, **kw)

        ev.WorldModelV3OmniBelief = _PatchBelief
        ev.build_calibrated_stop = lambda m, _b=beta, _t=tau, _k=kp: CalibratedBayesStopController(
            beta=_b, tau=_t, k_persist=_k, min_travel_m=1.5, min_views=2
        )
        for ep in eps:
            ei = int(ep["ep_idx"])
            gf, gr = ev.compute_tx_geodesic_field(spec, ep["tx_pose"][0], ep["tx_pose"][1])
            seed = int(zlib.crc32(f"R{rid:03d}::{ei}".encode("utf-8")) & 0xFFFFF)
            r = ev.run_single_episode(
                "V3_Omni", eng, spec, gf, gr, tuple(ep["robot_start"]), tuple(ep["tx_pose"]),
                p0_shifts[ei], 3.0e9,
                {"suite": "val12_ta50_tau", "cluster_id": f"R{rid:03d}", "archetype": "hard" if is_hard else "std",
                 "ep_idx": ei, "difficulty": "hard" if is_hard else "std", "n_walls_los": ep["n_walls_crossed"]},
                seed=seed,
            )
            r["method"] = cname
            out.append(r)
        ev.get_world_model, ev.WorldModelV3OmniBelief, ev.build_calibrated_stop = orig_get_wm, orig_belief_cls, orig_cal
    return rid, out


def main() -> None:
    t0 = time.perf_counter()
    print(f"[VAL-12 CLOSED-LOOP TAU SELECTION] {[t[0] for t in TAUS]} x 48 eps...", flush=True)
    all_r: List[Dict] = []
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_worker, rid): rid for rid in VAL_12_IDS}
        for i, fut in enumerate(as_completed(futs), 1):
            rid, rs = fut.result()
            all_r.extend(rs)
            if i % 4 == 0 or i == 12:
                print(f"  [{i:2d}/12] elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    ev.print_suite_summary(all_r, "VAL-12 TA50 CLOSED-LOOP TAU ALL (48 eps)")
    ev.print_suite_summary([r for r in all_r if r["difficulty"] == "std"], "VAL-12 TA50 CLOSED-LOOP TAU STD (24 eps)")
    ev.print_suite_summary([r for r in all_r if r["difficulty"] == "hard"], "VAL-12 TA50 CLOSED-LOOP TAU HARD (24 eps)")
    out_p = ev.RESULTS_DIR / "val12_ta50_tau_select.json"
    out_p.write_text(json.dumps(all_r), encoding="utf-8")
    print(f"[SAVED] {out_p} (total={time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
