"""Generate the Scaled 140-Room / 12-Archetype Dense (<0.1 m) Omni-TX Sionna RT 2.2.1 Dataset.

Scales training & evaluation data dramatically over `dataset_48rooms_dense_omni`:
  - Reuses existing 48 Omni rooms (`0..47`, 4 TX/room) via hardlink from `dataset_48rooms_dense_omni` (ZERO leakage!).
  - Generates 92 BRAND-NEW dense Omni rooms (`tx_pattern="iso"`, `rx_pattern="dual_staggered_ht5"`, `6 TX/room`):
      * `48..55`  ( 8 blind standard test rooms)
      * `56..79`  (24 extra standard train rooms across original 6 archetypes)
      * `100..141` (42 NEW hard complex train rooms across 6 brand-new hard archetypes)
      * `142..147` ( 6 NEW hard complex val rooms, 1 per hard archetype)
      * `148..159` (12 NEW hard complex unseen test rooms, 2 per hard archetype)
  - Strict room-level splits across ALL 12 archetypes:
      * Train: 100 rooms (532 TX worlds!)
      * Val:    12 rooms ( 60 TX worlds, 1 room per archetype!)
      * Test:   28 completely unseen rooms (152 TX worlds: 16 standard + 12 hard complex!)
  - Total: 140 rooms, 744 TX worlds, ~10M+ physical <0.1m RX positions, ~250M+ directional samples!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import drjit as dr
import mitsuba as mi
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if mi.variant() is None:
    mi.set_variant("cuda_ad_mono_polarized")

from sionna.rt import PathSolver, PlanarArray, Receiver, Transmitter, load_scene

from scripts.generate_dataset import (
    GRID_EXTENT_M,
    build_room_geometry_tensor,
    classify_path_modes_batch,
    eval_24_angles_vectorized,
    generate_dense_hex_reachable_points,
)
from sim.antenna_ht5 import register_ht5_pattern
from sim.procedural_rooms import (
    archetype_for_room_id,
    generate_procedural_room,
    scaled_split_for_room_id,
    scaled_suite_room_ids,
)
from sim.propagation_sionna import DualAntennaGeometry
from sim.receiver_b210 import B210PSDReceiver
from sim.scene_builder import export_mitsuba_xml

CACHE_DIR = ROOT / "data" / "scene_cache"
BASE_OMNI_DIR = ROOT / "data" / "dataset_48rooms_dense_omni"
OUT_DIR = ROOT / "data" / "dataset_140rooms_dense_omni"


def _room_filename(room_id: int) -> str:
    return f"room_{room_id:03d}.npz" if room_id >= 100 else f"room_{room_id:02d}.npz"


def _sample_spread_tx_poses(
    pts_xy: np.ndarray,
    default_tx_pose: tuple,
    n_tx: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Place `n_tx` TX poses maximally spread across compartments of the room (farthest-point + jitter)."""
    tx_poses = np.zeros((n_tx, 4), dtype=np.float32)
    tx_poses[0] = [default_tx_pose[0], default_tx_pose[1], default_tx_pose[2], 0.0]
    chosen_xy = [np.array([default_tx_pose[0], default_tx_pose[1]], dtype=np.float32)]

    # Farthest-point stratified sampling over 256 random candidate positions per TX
    n_pos = len(pts_xy)
    for t_idx in range(1, n_tx):
        cands = rng.integers(0, n_pos, size=min(256, n_pos))
        c_xy = pts_xy[cands]  # (C, 2)
        min_d = np.full(len(c_xy), 1e9, dtype=np.float32)
        for p in chosen_xy:
            d = np.hypot(c_xy[:, 0] - p[0], c_xy[:, 1] - p[1])
            min_d = np.minimum(min_d, d)
        # Pick randomly among top-16 farthest candidates to retain diversity across rooms
        top_k = np.argsort(min_d)[-min(16, len(min_d)):]
        pick = int(rng.choice(top_k))
        xy = c_xy[pick]
        tz = float(rng.uniform(0.38, 0.95))
        tx_poses[t_idx] = [float(xy[0]), float(xy[1]), tz, 0.0]
        chosen_xy.append(xy.copy())
    return tx_poses


def generate_room_dense_omni(
    room_id: int,
    n_tx: int = 6,
    spacing_m: float = 0.095,
    batch_rx: int = 4096,
    n_angles: int = 24,
    n_path_subset: int = 256,
    max_paths_save: int = 24,
    samples_per_src: int = 120_000,
    executor: ThreadPoolExecutor | None = None,
) -> Dict:
    """Simulate one room with strictly Omnidirectional TX (`tx_pattern='iso'`) + staggered H-pol HT5 RX."""
    register_ht5_pattern("ht5")
    spec = generate_procedural_room(room_id)
    split = scaled_split_for_room_id(room_id)
    rng = np.random.default_rng(70_000 + room_id * 131)

    t0 = time.perf_counter()
    pts_xy, cov_pct = generate_dense_hex_reachable_points(
        spec, spacing_m=spacing_m, clear_r=0.28, jitter_m=0.010, rng=rng,
    )
    n_pos = len(pts_xy)

    xml_path = export_mitsuba_xml(spec, CACHE_DIR / spec.name)
    scene = load_scene(str(xml_path))
    scene.frequency = 3.0e9
    scene.bandwidth = 10.0e6
    for w in spec.walls:
        for mat_name, mat_obj in scene.radio_materials.items():
            if w.material in mat_name and hasattr(mat_obj, "thickness"):
                mat_obj.thickness = w.thickness_m

    # STRICT OMNIDIRECTIONAL TX (`iso`, H-pol) aligned with `configs/physics_omni_iso_h.yaml`!
    scene.tx_array = PlanarArray(
        num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
        pattern="iso", polarization="H",
    )
    scene.rx_array = PlanarArray(
        num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
        pattern="iso", polarization="H",
    )

    solver = PathSolver()
    geom = DualAntennaGeometry()
    z_mid = 0.5 * (geom.rf_a_height_m + geom.rf_b_height_m)

    rx_b210 = B210PSDReceiver(seed=room_id)
    sig_freqs_86 = rx_b210.freqs_offset_hz[rx_b210.sig_mask]
    sig_freqs_16 = np.linspace(sig_freqs_86[0], sig_freqs_86[-1], 16)
    geo_grid = build_room_geometry_tensor(spec)
    sweep_angles_cw = np.linspace(-180.0, 180.0, n_angles, endpoint=False, dtype=np.float32)

    tx_poses = _sample_spread_tx_poses(pts_xy, spec.default_tx_pose, n_tx=n_tx, rng=rng)
    gain_a_db = np.zeros((n_tx, n_pos, n_angles), dtype=np.float16)
    gain_b_db = np.zeros((n_tx, n_pos, n_angles), dtype=np.float16)
    dom_mode = np.full((n_tx, n_pos, n_angles), 3, dtype=np.int8)
    has_los_pos = np.zeros((n_tx, n_pos), dtype=bool)

    sub_idx = np.linspace(0, n_pos - 1, min(n_path_subset, n_pos)).astype(np.int32)
    n_sub = len(sub_idx)
    sub_lookup = {int(g_i): s_i for s_i, g_i in enumerate(sub_idx)}
    path_a_re = np.zeros((n_tx, n_sub, max_paths_save), dtype=np.float32)
    path_a_im = np.zeros((n_tx, n_sub, max_paths_save), dtype=np.float32)
    path_tau = np.zeros((n_tx, n_sub, max_paths_save), dtype=np.float32)
    path_theta = np.zeros((n_tx, n_sub, max_paths_save), dtype=np.float32)
    path_phi = np.zeros((n_tx, n_sub, max_paths_save), dtype=np.float32)
    path_mode = np.full((n_tx, n_sub, max_paths_save), 3, dtype=np.int8)

    tx_obj = Transmitter(name="tx", position=[1.0, 1.0, 0.55], orientation=[0.0, 0.0, 0.0])
    scene.add(tx_obj)
    pool_size = min(batch_rx, n_pos)
    rx_objs = []
    for i in range(pool_size):
        robj = Receiver(name=f"rx_{i}", position=[1.0, 1.0, z_mid], orientation=[0.0, 0.0, 0.0])
        scene.add(robj)
        rx_objs.append(robj)

    for t_idx in range(n_tx):
        tx_x, tx_y, tx_z, _ = tx_poses[t_idx]
        tx_obj.position = mi.Point3f(float(tx_x), float(tx_y), float(tx_z))
        tx_obj.orientation = mi.Point3f(0.0, 0.0, 0.0)

        for c0 in range(0, n_pos, pool_size):
            c1 = min(n_pos, c0 + pool_size)
            m = c1 - c0
            for j in range(m):
                rx_objs[j].position = mi.Point3f(float(pts_xy[c0 + j, 0]), float(pts_xy[c0 + j, 1]), z_mid)
            for j in range(m, pool_size):
                rx_objs[j].position = mi.Point3f(float(pts_xy[c1 - 1, 0]), float(pts_xy[c1 - 1, 1]), z_mid)

            paths = solver(
                scene=scene,
                max_depth=3,
                samples_per_src=samples_per_src,
                synthetic_array=True,
                los=True,
                specular_reflection=True,
                diffuse_reflection=False,
                refraction=True,
                diffraction=False,
            )
            a_np, tau_np = paths.cir(normalize_delays=False, out_type="numpy")
            a_mat = np.asarray(a_np[:m, 0, 0, 0, :, 0], dtype=np.complex64)
            tau_mat = np.asarray(tau_np[:m, 0, :], dtype=np.float64)
            valid_mat = np.asarray(paths.valid.numpy(), dtype=bool)[:m, 0, :]
            th_mat = np.asarray(paths.theta_r.numpy(), dtype=np.float32)[:m, 0, :]
            ph_mat = np.asarray(paths.phi_r.numpy(), dtype=np.float32)[:m, 0, :]
            inter_mat = np.asarray(paths.interactions.numpy(), dtype=np.int32)[:, :m, 0, :]
            mode_mat = classify_path_modes_batch(inter_mat)

            has_los_pos[t_idx, c0:c1] = np.any(valid_mat & (mode_mat == 0) & (np.abs(a_mat) > 0.0), axis=1)

            ga_c, gb_c, dm_c = eval_24_angles_vectorized(
                a_mat, tau_mat, th_mat, ph_mat, valid_mat, mode_mat, sweep_angles_cw, sig_freqs_16, geom, executor=executor
            )
            gain_a_db[t_idx, c0:c1] = ga_c.astype(np.float16)
            gain_b_db[t_idx, c0:c1] = gb_c.astype(np.float16)
            dom_mode[t_idx, c0:c1] = dm_c

            for j in range(m):
                g_idx = c0 + j
                if g_idx in sub_lookup:
                    s_i = sub_lookup[g_idx]
                    mk = valid_mat[j] & (np.abs(a_mat[j]) > 0.0) & np.isfinite(tau_mat[j])
                    if np.any(mk):
                        a_j = a_mat[j, mk]
                        tau_j = tau_mat[j, mk]
                        th_j = th_mat[j, mk]
                        ph_j = ph_mat[j, mk]
                        md_j = mode_mat[j, mk]
                        if len(a_j) > max_paths_save:
                            ord_k = np.argsort(np.abs(a_j))[::-1][:max_paths_save]
                            a_j, tau_j, th_j, ph_j, md_j = a_j[ord_k], tau_j[ord_k], th_j[ord_k], ph_j[ord_k], md_j[ord_k]
                        kp = len(a_j)
                        path_a_re[t_idx, s_i, :kp] = a_j.real
                        path_a_im[t_idx, s_i, :kp] = a_j.imag
                        path_tau[t_idx, s_i, :kp] = tau_j.astype(np.float32)
                        path_theta[t_idx, s_i, :kp] = th_j
                        path_phi[t_idx, s_i, :kp] = ph_j
                        path_mode[t_idx, s_i, :kp] = md_j

    dr.sync_thread()
    elapsed = time.perf_counter() - t0

    save_dir = OUT_DIR / split
    save_dir.mkdir(parents=True, exist_ok=True)
    out_file = save_dir / _room_filename(room_id)
    tmp_file = save_dir / f".tmp_{_room_filename(room_id)}"
    np.savez(
        tmp_file,
        room_id=np.int32(room_id),
        room_name=np.array(spec.name),
        archetype=np.array(archetype_for_room_id(room_id)),
        tx_pattern=np.array("iso"),
        rx_pattern=np.array("dual_staggered_ht5"),
        width_x=np.float32(spec.width_x),
        height_y=np.float32(spec.height_y),
        spacing_m=np.float32(spacing_m),
        geo_grid=geo_grid.astype(np.float32),
        grid_extent_m=np.float32(GRID_EXTENT_M),
        sweep_angles_cw=sweep_angles_cw,
        tx_poses=tx_poses,
        rx_xy=pts_xy.astype(np.float32),
        gain_a_db=gain_a_db,
        gain_b_db=gain_b_db,
        dom_mode=dom_mode,
        has_los_pos=has_los_pos,
        path_sub_idx=sub_idx,
        path_a_re=path_a_re,
        path_a_im=path_a_im,
        path_tau=path_tau,
        path_theta=path_theta,
        path_phi=path_phi,
        path_mode=path_mode,
    )
    os.replace(tmp_file, out_file)

    return {
        "room_id": room_id,
        "split": split,
        "name": spec.name,
        "archetype": archetype_for_room_id(room_id),
        "n_tx": n_tx,
        "n_pos": n_pos,
        "coverage_pct": round(cov_pct, 1),
        "elapsed_s": round(elapsed, 2),
        "pos_per_s": round((n_tx * n_pos) / max(1e-3, elapsed), 1),
        "los_frac": round(float(np.mean(has_los_pos)), 3),
        "file_mb": round(out_file.stat().st_size / (1024.0 * 1024.0), 2),
    }


def link_existing_48_rooms() -> int:
    """Hardlink the already-verified 48 Omni rooms (`0..47`) into `OUT_DIR` with zero copy overhead."""
    linked = 0
    for rid in range(48):
        split = scaled_split_for_room_id(rid)
        src = BASE_OMNI_DIR / split / f"room_{rid:02d}.npz"
        if not src.exists():
            raise FileNotFoundError(f"Expected base omni room at {src}")
        dst_dir = OUT_DIR / split
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / f"room_{rid:02d}.npz"
        if not dst.exists():
            os.link(src, dst)
            linked += 1
    return linked


def write_scaled_manifest() -> Dict:
    link_existing_48_rooms()
    suite = scaled_suite_room_ids()
    all_ids = sorted(suite["train"] + suite["val"] + suite["test"])
    rooms_meta: List[Dict] = []
    tot_worlds = 0
    tot_pos_worlds = 0
    by_split: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    by_arch: Dict[str, int] = {}

    for rid in all_ids:
        split = scaled_split_for_room_id(rid)
        f = OUT_DIR / split / _room_filename(rid)
        if not f.exists():
            raise FileNotFoundError(f"Missing scaled room file: {f}")
        d = np.load(f, allow_pickle=False)
        n_tx = int(len(d["tx_poses"]))
        n_pos = int(len(d["rx_xy"]))
        arch = archetype_for_room_id(rid)
        tot_worlds += n_tx
        tot_pos_worlds += n_tx * n_pos
        by_split[split] += 1
        by_arch[arch] = by_arch.get(arch, 0) + 1
        rooms_meta.append({
            "room_id": rid,
            "split": split,
            "name": str(d["room_name"]),
            "archetype": arch,
            "n_tx": n_tx,
            "n_pos": n_pos,
            "los_frac": round(float(np.mean(d["has_los_pos"])), 3),
            "file_mb": round(f.stat().st_size / (1024.0 * 1024.0), 2),
        })

    summary = {
        "tx_pattern": "iso",
        "rx_pattern": "dual_staggered_ht5",
        "num_rooms": len(all_ids),
        "split_counts": by_split,
        "archetype_counts": by_arch,
        "spacing_m": 0.095,
        "total_worlds": tot_worlds,
        "total_physical_positions": tot_pos_worlds,
        "total_directional_observations": tot_pos_worlds * 24,
        "total_size_mb": round(sum(x["file_mb"] for x in rooms_meta), 1),
        "rooms": rooms_meta,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--n-tx", type=int, default=6)
    p.add_argument("--spacing-m", type=float, default=0.095)
    p.add_argument("--batch-rx", type=int, default=4096)
    p.add_argument("--samples", type=int, default=120_000)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--write-manifest-only", action="store_true")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.write_manifest_only:
        s = write_scaled_manifest()
        print(
            f"SCALED OMNI MANIFEST READY: {s['num_rooms']} rooms {s['split_counts']} | "
            f"{s['total_worlds']} TX worlds | {s['total_physical_positions']:,} dense positions | "
            f"{s['total_directional_observations']:,} directional obs | {s['total_size_mb']:.1f} MB",
            flush=True,
        )
        return

    if args.shard_idx == 0:
        n_link = link_existing_48_rooms()
        print(f"[S0] Hardlinked {n_link} existing Omni rooms (0..47) into {OUT_DIR}", flush=True)

    # All 92 new rooms to simulate (`48..55`, `56..79`, `100..159`)
    new_room_ids = list(range(48, 80)) + list(range(100, 160))
    my_ids = [rid for idx, rid in enumerate(new_room_ids) if (idx % args.num_shards) == args.shard_idx]

    t_all = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        for k, rid in enumerate(my_ids, start=1):
            split = scaled_split_for_room_id(rid)
            out_f = OUT_DIR / split / _room_filename(rid)
            if args.resume and out_f.exists():
                print(f"  [S{args.shard_idx}] [{k:2d}/{len(my_ids)}] R{rid:03d} ({split:5s}) RESUMED", flush=True)
                continue
            info = generate_room_dense_omni(
                rid,
                n_tx=args.n_tx,
                spacing_m=args.spacing_m,
                batch_rx=args.batch_rx,
                samples_per_src=args.samples,
                executor=pool,
            )
            print(
                f"  [S{args.shard_idx}] [{k:2d}/{len(my_ids)}] {info['split']:5s} | {info['name']:30s} | "
                f"n_pos={info['n_pos']:5d} (cov={info['coverage_pct']:5.1f}%) | "
                f"{info['elapsed_s']:5.1f}s ({info['pos_per_s']:6.0f} pos/s) | "
                f"LOS={info['los_frac']*100:4.1f}% | {info['file_mb']:.2f} MB",
                flush=True,
            )
    print(f"[S{args.shard_idx}] Shard complete ({len(my_ids)} rooms) in {time.perf_counter() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
