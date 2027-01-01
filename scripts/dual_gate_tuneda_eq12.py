"""Strict Live Closed-Loop Dual Val-12 Gate: TunedA_Eq12 vs frozen OLD_Scaled (val12_same + val12_4drw).

Evaluates TunedA_Eq12 (`v3_omni_tuned_a` with mode-equalized `mode_sigma_scales=[3.25, 2.10, 2.00, 2.00]`,
ZERO changes to `WorldModelV3OmniBelief`, ZERO test-set access!) using its Val-12 LORO calibrator `beta`
at 3 clean operating points (`tau=0.84 K=3`, `tau=0.87 K=2`, `tau=0.90 K=2`) head-to-head against frozen
`OLD_Scaled` on BOTH `val12_same` (48 eps) AND `val12_4drw` (48 eps) = 96 Val-12 episodes per config!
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
DEPLOY_OLD = str(ROOT / "deployment" / "v3_omni_scaled")
EQ12_SCALES = [3.25, 2.10, 2.00, 2.00]
BETA_A = (2.2144, 0.47445, 0.49935, 1.02803, -0.05554, 1.91519)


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

    orig_get_wm = ev.get_world_model
    orig_build_stop = ev.build_calibrated_stop

    configs = [
        ("OLD_Scaled",   wm_old, None),
        ("TA_Eq12_84k3", wm_a,   (BETA_A, 0.84, 3)),
        ("TA_Eq12_87k2", wm_a,   (BETA_A, 0.87, 2)),
        ("TA_Eq12_90k2", wm_a,   (BETA_A, 0.90, 2)),
    ]

    out: List[Dict] = []
    for ptag, p0s in [("same", p0_same), ("4drw", p0_4draw)]:
        for cname, wm, stop_spec in configs:
            ev.get_world_model = lambda method, freq_hz, _w=wm: _w
            if stop_spec is None:
                ev.build_calibrated_stop = orig_build_stop
            else:
                b_vec, tau, kp = stop_spec
                ev.build_calibrated_stop = lambda method, _b=b_vec, _t=tau, _k=kp: CalibratedBayesStopController(
                    beta=_b, tau=_t, k_persist=_k, min_travel_m=1.5, min_views=2
                )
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
    print("[DUAL VAL-12 CLOSED-LOOP GATE] TunedA_Eq12 vs OLD_Scaled on BOTH val12_same & val12_4drw (96 eps)...", flush=True)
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
        ev.print_suite_summary(sub, f"CLOSED-LOOP {s} ALL (48 eps)")
        ev.print_suite_summary([r for r in sub if r["difficulty"] == "std"], f"CLOSED-LOOP {s} STD (24 eps)")
        ev.print_suite_summary([r for r in sub if r["difficulty"] == "hard"], f"CLOSED-LOOP {s} HARD (24 eps)")

    ev.print_suite_summary(all_r, "COMBINED 96 VAL-12 EPISODES (val12_same + val12_4drw)")
    out_p = ev.RESULTS_DIR / "val12_dual_gate_tuneda_eq12.json"
    out_p.write_text(json.dumps(all_r), encoding="utf-8")
    print(f"[SAVED] {out_p} (total={time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
