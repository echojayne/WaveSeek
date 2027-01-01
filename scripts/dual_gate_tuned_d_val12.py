"""Strict Dual Val-12 Closed-Loop Gate for V3-Omni-Tuned-D vs V3-Omni-Scaled (both same-p0 & 4-draw!)."""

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

from control.world_model_planner_v3_omni import ONNXSpatialEMWorldModelV3Omni
import scripts.eval_ieee_cl_benchmark as ev
from sim.procedural_rooms import generate_procedural_room, sample_diverse_episodes
from sim.propagation_sionna import Sionna3GHzEngine

VAL_12_IDS = list(range(34, 40)) + list(range(142, 148))
DEPLOY_D = str(ROOT / "deployment" / "v3_omni_tuned_d")
DEPLOY_OLD = str(ROOT / "deployment" / "v3_omni_scaled")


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
    wm_d = ONNXSpatialEMWorldModelV3Omni(Path(DEPLOY_D), frequency_hz=3.0e9, mode_sigma_scales_override=[0.95]*4)
    wm_d10 = ONNXSpatialEMWorldModelV3Omni(Path(DEPLOY_D), frequency_hz=3.0e9, mode_sigma_scales_override=[1.00]*4)
    wm_old = ONNXSpatialEMWorldModelV3Omni(Path(DEPLOY_OLD), frequency_hz=3.0e9, mode_sigma_scales_override=[0.95]*4)

    runs = [
        ("same", "OLD_same",    wm_old, p0_same),
        ("same", "TD_s095_same", wm_d,   p0_same),
        ("same", "TD_s100_same", wm_d10, p0_same),
        ("4drw", "OLD_4draw",   wm_old, p0_4draw),
        ("4drw", "TD_s095_4drw", wm_d,   p0_4draw),
        ("4drw", "TD_s100_4drw", wm_d10, p0_4draw),
    ]
    out: List[Dict] = []
    for ptag, cname, wm, p0s in runs:
        orig_get_wm = ev.get_world_model
        ev.get_world_model = lambda method, freq_hz, _w=wm: _w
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
    return rid, out


def main() -> None:
    t0 = time.perf_counter()
    print("[DUAL VAL-12 GATE] Tuned-D (s095/s100) vs OLD_Scaled on BOTH same-p0 & 4-draw...", flush=True)
    all_r: List[Dict] = []
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_worker, rid): rid for rid in VAL_12_IDS}
        for i, fut in enumerate(as_completed(futs), 1):
            rid, rs = fut.result()
            all_r.extend(rs)
            if i % 4 == 0 or i == 12:
                print(f"  [{i:2d}/12] elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    for s in ["val12_same", "val12_4drw"]:
        sub = [r for r in all_r if r["suite"] == s]
        ev.print_suite_summary(sub, f"DUAL GATE {s} ALL (48 eps)")
        ev.print_suite_summary([r for r in sub if r["difficulty"] == "std"], f"DUAL GATE {s} STD (24 eps)")
        ev.print_suite_summary([r for r in sub if r["difficulty"] == "hard"], f"DUAL GATE {s} HARD (24 eps)")
    out_p = ev.RESULTS_DIR / "val12_dual_gate_tuned_d.json"
    out_p.write_text(json.dumps(all_r), encoding="utf-8")
    print(f"[SAVED] {out_p} (total={time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
