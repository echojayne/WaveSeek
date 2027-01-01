"""Evaluate Existing Directional-Trained V2 Model (`Ours_V2_ActivePOMDP`) on ALL 48 Rooms (R00..R47)
with Omnidirectional TX (`tx_pattern="iso"`, `polarization="H"`) in Parallel.

Measures zero-shot domain transfer of the directional V2 model when deployed against an Omni TX,
reporting per-split (train 0..33, val 34..39, test 40..47) and overall 48-room metrics including
Codex's new terminal metrics (`MissedArrival`, `FalseStop`, `D_drift`, `Collisions`, `PlanP95`).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.world_model_planner_v2 import ONNXSpatialEMWorldModelV2
from scripts.eval_unseen_rooms import CACHE_DIR, DEPLOY_DIR, OUT_DIR, run_episode_method
from sim.procedural_rooms import generate_procedural_room, split_for_room_id
from sim.propagation_sionna import DualAntennaGeometry, Sionna3GHzEngine

SHARD_DIR = OUT_DIR / "v2_48omni_shards"


def run_shard(start_id: int, end_id: int, out_json: Path, method: str = "Ours_V2_ActivePOMDP") -> None:
    wm_v2 = ONNXSpatialEMWorldModelV2(DEPLOY_DIR, extent_m=16.0)
    rng_p0 = np.random.default_rng(202648)
    all_p0 = rng_p0.uniform(-14.0, 14.0, size=48)
    # Match exact fixed p0 shifts on test rooms 40..47 for direct apples-to-apples comparison!
    test_p0 = [-14.0, +10.0, -8.0, +12.0, -12.0, +6.0, -10.0, +14.0]
    for i, val in enumerate(test_p0):
        all_p0[40 + i] = val

    rows: List[Dict] = []
    for rid in range(start_id, end_id):
        spec = generate_procedural_room(rid)
        p0_sh = float(round(all_p0[rid], 1))
        eng = Sionna3GHzEngine(
            spec, CACHE_DIR, tx_pattern="iso", max_depth=3, samples_per_src=150_000,
            refraction=True, diffraction=False, geom=DualAntennaGeometry(),
        )
        r = run_episode_method(method, eng, spec, wm_v2, p0_shift_db=p0_sh, max_time_s=65.0, seed=100 + rid)
        r["room_id"] = rid
        r["split"] = split_for_room_id(rid)
        r["width_x"] = spec.width_x
        r["height_y"] = spec.height_y
        r["tx_xy"] = [float(spec.default_tx_pose[0]), float(spec.default_tx_pose[1])]
        r["start_xy"] = [float(spec.default_robot_start[0]), float(spec.default_robot_start[1])]
        r["explicit_stop"] = (r["reason"] != "timeout")
        r["drift_m"] = round(max(0.0, r["final_dist_m"] - r["min_dist_m"]), 3)
        # Keep lightweight subsampled trajectory for 48-room overview mosaic
        pts = r["traj_xy"]
        r["traj_xy"] = pts[::4] + ([pts[-1]] if pts else [])
        rows.append(r)
        print(
            f"[V2-on-Omni R{rid:02d} ({r['split']:5s})] {spec.name:28s} | {'OK' if r['success'] else 'FAIL':4s} | "
            f"dist={r['final_dist_m']:4.2f}m (min {r['min_dist_m']:4.2f}m) | est={r['est_err_m']:4.2f}m | "
            f"coll={r['collisions']} | p95={r['plan_p95_ms']:4.1f}ms | {r['reason']}",
            flush=True,
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def summarize_subset(rows: List[Dict]) -> Dict:
    n = len(rows)
    if n == 0:
        return {}
    succ = sum(1 for r in rows if r["success"])
    dists = [r["final_dist_m"] for r in rows]
    mins = [r["min_dist_m"] for r in rows]
    errs = [r["est_err_m"] for r in rows]
    drifts = [r["drift_m"] for r in rows]
    colls = sum(r["collisions"] for r in rows)
    coll_ev = sum(r["collision_events"] for r in rows)
    p95 = float(np.median([r["plan_p95_ms"] for r in rows]))

    near_hit = [r for r in rows if r["min_dist_m"] <= 0.50]
    missed_arr = (sum(1 for r in near_hit if r["final_dist_m"] > 1.0) / len(near_hit) * 100.0) if near_hit else 0.0
    exp_stops = [r for r in rows if r["explicit_stop"]]
    false_stop = (sum(1 for r in exp_stops if r["final_dist_m"] > 1.0) / len(exp_stops) * 100.0) if exp_stops else 0.0

    return {
        "n": n,
        "success": f"{succ}/{n} ({succ/n*100:.1f}%)",
        "median_dist_m": round(float(np.median(dists)), 2),
        "p90_dist_m": round(float(np.percentile(dists, 90)), 2),
        "worst_dist_m": round(float(np.max(dists)), 2),
        "median_min_dist_m": round(float(np.median(mins)), 2),
        "median_est_err_m": round(float(np.median(errs)), 2),
        "median_drift_m": round(float(np.median(drifts)), 2),
        "p90_drift_m": round(float(np.percentile(drifts, 90)), 2),
        "missed_arrival_pct": round(missed_arr, 1),
        "false_stop_pct": round(false_stop, 1),
        "total_collisions": colls,
        "total_collision_events": coll_ev,
        "median_plan_p95_ms": round(p95, 1),
    }


def save_48_mosaic(rows: List[Dict], out_path: Path, title: str) -> None:
    fig, axes = plt.subplots(6, 8, figsize=(22, 16), dpi=110)
    fig.patch.set_facecolor("#fbfaf7")
    for r in rows:
        rid = int(r["room_id"])
        ax = axes[rid // 8, rid % 8]
        spec = generate_procedural_room(rid)
        ax.set_facecolor("#f0fdf4" if r["success"] else "#fef2f2")
        for w in spec.walls:
            c = "#f59e0b" if w.material == "itu_metal" else ("#06b6d4" if w.material == "itu_glass" else "#374151")
            ax.plot([w.x0, w.x1], [w.y0, w.y1], color=c, lw=1.4, zorder=3)
        for b in spec.obstacles:
            ax.add_patch(Rectangle((b.cx - 0.5 * b.sx, b.cy - 0.5 * b.sy), b.sx, b.sy, fc="#9ca3af", ec="#111", lw=0.4, alpha=0.75, zorder=3))
        pts = np.asarray(r["traj_xy"])
        if len(pts) > 1:
            ax.plot(pts[:, 0], pts[:, 1], color="#16a34a" if r["success"] else "#dc2626", lw=1.6, zorder=6)
            ax.scatter([pts[-1, 0]], [pts[-1, 1]], s=18, color="#16a34a" if r["success"] else "#dc2626", ec="white", lw=0.5, zorder=8)
        ax.scatter([r["start_xy"][0]], [r["start_xy"][1]], s=20, color="#111827", zorder=7)
        ax.scatter([r["tx_xy"][0]], [r["tx_xy"][1]], s=55, marker="*", color="#ef4444", ec="white", lw=0.4, zorder=9)
        ax.set_xlim(0, spec.width_x)
        ax.set_ylim(0, spec.height_y)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        tag = "OK" if r["success"] else "FAIL"
        ax.set_title(f"R{rid:02d} [{r['split'][:2].upper()}] {tag} {r['final_dist_m']:.2f}m", fontsize=7.5, fontweight="bold", color="#15803d" if r["success"] else "#b91c1c")
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    if args.start is not None and args.end is not None and args.out is not None:
        run_shard(args.start, args.end, Path(args.out))
        return

    t0 = time.perf_counter()
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    n_w = max(1, min(4, args.workers))
    step = int(math.ceil(48 / n_w))
    procs = []
    shard_files = []
    print(f"=== Launching V2 (Directional-Trained) Evaluation Across ALL 48 Rooms with OMNI TX (iso+H) [{n_w} workers] ===", flush=True)
    for wi in range(n_w):
        s = wi * step
        e = min(48, (wi + 1) * step)
        if s >= e:
            continue
        sf = SHARD_DIR / f"shard_{s:02d}_{e:02d}.json"
        shard_files.append(sf)
        p = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--start", str(s), "--end", str(e), "--out", str(sf)],
            cwd=str(ROOT),
        )
        procs.append(p)

    for p in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"Shard worker exited with code {rc}")

    all_rows: List[Dict] = []
    for sf in shard_files:
        all_rows.extend(json.loads(sf.read_text(encoding="utf-8")))
    all_rows.sort(key=lambda r: int(r["room_id"]))

    summary = {
        "overall_48": summarize_subset(all_rows),
        "train_34": summarize_subset([r for r in all_rows if r["split"] == "train"]),
        "val_6": summarize_subset([r for r in all_rows if r["split"] == "val"]),
        "test_8": summarize_subset([r for r in all_rows if r["split"] == "test"]),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }

    print("\n=== V2 MODEL ON ALL 48 OMNI-TX ROOMS — AGGREGATE SUMMARY ===")
    for k in ["overall_48", "train_34", "val_6", "test_8"]:
        s = summary[k]
        print(
            f"  {k:10s} | Succ={s['success']:14s} | MedDist={s['median_dist_m']:.2f}m (P90 {s['p90_dist_m']:.2f}m, Max {s['worst_dist_m']:.2f}m) | "
            f"MedEst={s['median_est_err_m']:.2f}m | Drift={s['median_drift_m']:.2f}m | "
            f"MissArr={s['missed_arrival_pct']:4.1f}% | FalseStop={s['false_stop_pct']:4.1f}% | "
            f"Coll={s['total_collisions']} | PlanP95={s['median_plan_p95_ms']:.1f}ms"
        )

    out_json = OUT_DIR / "v2_on_48_omni_rooms.json"
    out_json.write_text(json.dumps({"summary": summary, "per_room": [{k: v for k, v in r.items() if k != "traj_xy"} for r in all_rows]}, indent=2), encoding="utf-8")
    out_png = OUT_DIR / "v2_on_48_omni_rooms_mosaic.png"
    save_48_mosaic(
        all_rows, out_png,
        f"Existing V2 (Directional-Trained) Tested Zero-Shot on ALL 48 Omni-TX Rooms — {summary['overall_48']['success']} | Coll={summary['overall_48']['total_collisions']}",
    )
    print(f"Saved 48-room omni results to {out_json} and mosaic to {out_png} in {summary['elapsed_s']}s!")


if __name__ == "__main__":
    main()
