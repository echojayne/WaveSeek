"""Precompute Training-Only Fast Precomputed-Sionna Digital Twin (100 Train Rooms / 532 Worlds).

Strictly reads ONLY `data/dataset_140rooms_dense_omni/train/*.npz` (100 rooms, disjoint from
Val-12 {34..39, 142..147} and Test-28 {40..55, 148..159}) and saves `data/pirl_train_twin_100rooms.npz`
with:
  - 64x64 (0.25 m) room occupancy & navigable grids for fast GPU LiDAR + A* wavefront
  - 128x128 (0.125 m) Sionna RT RF gain tensors `gain_a_db`, `gain_b_db` (24 azimuths, FP16)
  - Training-only privileged PIRL physics reward targets (ICRA 2024 Eq. 2):
      * `link_state`: 0=LOS, 1=1-Refl, 2=2+/Diff, 3=Outage
      * `geod_dist`: exact 8-connected wall-aware geodesic distance to TX (meters)
      * `aoa_cw_deg`: noiseless peak-gain arrival azimuth in CW degrees
      * `snr_dir_cw_deg` + `snr_dir_valid`: optimal wall-free ray direction maximizing mean
        smoothed aggregate power S(x) along r in {0.2, 0.4, 0.6, 0.8, 1.0} m
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import heapq
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.procedural_rooms import generate_procedural_room

TRAIN_DIR = ROOT / "data" / "dataset_140rooms_dense_omni" / "train"
OUT_PATH = ROOT / "data" / "pirl_train_twin_100rooms.npz"
VAL_12_SET = set(range(34, 40)) | set(range(142, 148))
TEST_28_SET = set(range(40, 56)) | set(range(148, 160))

EXTENT_M = 16.0
G64 = 64
G128 = 128
RES64 = EXTENT_M / G64    # 0.25 m
RES128 = EXTENT_M / G128  # 0.125 m
ANGLES_CW = np.linspace(-180.0, 180.0, 24, endpoint=False, dtype=np.float32)
RAY_RADII_M = (0.2, 0.4, 0.6, 0.8, 1.0)


def _compute_geod_128(nav_128: np.ndarray, tx_x: float, tx_y: float) -> np.ndarray:
    """Exact wall-aware 8-connected Dijkstra geodesic distance field on 128x128 (0.125 m) grid."""
    sx = int(np.clip(math.floor(tx_x / RES128), 0, G128 - 1))
    sy = int(np.clip(math.floor(tx_y / RES128), 0, G128 - 1))
    free = nav_128.copy()
    if not free[sx, sy]:
        best_r = 1e9
        bsx, bsy = sx, sy
        for dx in range(-6, 7):
            for dy in range(-6, 7):
                qx, qy = sx + dx, sy + dy
                if 0 <= qx < G128 and 0 <= qy < G128 and free[qx, qy]:
                    r2 = dx * dx + dy * dy
                    if r2 < best_r:
                        best_r = r2
                        bsx, bsy = qx, qy
        sx, sy = bsx, bsy
        free[sx, sy] = True

    dist = np.full((G128, G128), np.inf, dtype=np.float32)
    dist[sx, sy] = 0.0
    pq: List[Tuple[float, int, int]] = [(0.0, sx, sy)]
    d_diag = math.sqrt(2.0) * RES128
    nbrs = (
        (-1, 0, RES128), (1, 0, RES128), (0, -1, RES128), (0, 1, RES128),
        (-1, -1, d_diag), (-1, 1, d_diag), (1, -1, d_diag), (1, 1, d_diag),
    )
    while pq:
        d, x, y = heapq.heappop(pq)
        if d > dist[x, y]:
            continue
        for dx, dy, step_d in nbrs:
            nx_i, ny_i = x + dx, y + dy
            if 0 <= nx_i < G128 and 0 <= ny_i < G128 and free[nx_i, ny_i]:
                if dx != 0 and dy != 0 and (not free[x + dx, y] or not free[x, y + dy]):
                    continue
                nd = d + step_d
                if nd < dist[nx_i, ny_i]:
                    dist[nx_i, ny_i] = nd
                    heapq.heappush(pq, (nd, nx_i, ny_i))
    return dist


def _process_one_room(npz_path_str: str) -> Dict:
    d = np.load(npz_path_str, allow_pickle=True)
    rid = int(d["room_id"])
    assert rid not in VAL_12_SET and rid not in TEST_28_SET, f"LEAKAGE DETECTED: room {rid}!"
    spec = generate_procedural_room(rid)
    wx, hy = float(spec.width_x), float(spec.height_y)

    # 1. Room 64x64 (0.25m) and 128x128 (0.125m) geometry masks
    occ_64 = np.ones((G64, G64), dtype=bool)
    nav_64 = np.zeros((G64, G64), dtype=bool)
    for ix in range(G64):
        cx = (ix + 0.5) * RES64
        if cx >= wx:
            continue
        for iy in range(G64):
            cy = (iy + 0.5) * RES64
            if cy >= hy:
                continue
            if spec.is_free(cx, cy, radius=0.04):
                occ_64[ix, iy] = False
                if spec.is_free(cx, cy, radius=0.30):
                    nav_64[ix, iy] = True

    free_128 = np.zeros((G128, G128), dtype=bool)
    nav_128 = np.zeros((G128, G128), dtype=bool)
    for ix in range(G128):
        cx = (ix + 0.5) * RES128
        if cx >= wx:
            continue
        for iy in range(G128):
            cy = (iy + 0.5) * RES128
            if cy >= hy:
                continue
            if spec.is_free(cx, cy, radius=0.04):
                free_128[ix, iy] = True
                if spec.is_free(cx, cy, radius=0.28):
                    nav_128[ix, iy] = True

    # 2. Map dense <0.10 m RX points onto 128x128 (0.125 m) grid without cross-wall bleeding
    rx_xy = d["rx_xy"].astype(np.float32)  # [N, 2]
    n_tx = int(d["tx_poses"].shape[0])
    gain_a_raw = d["gain_a_db"].astype(np.float32)  # [T, N, 24]
    gain_b_raw = d["gain_b_db"].astype(np.float32)  # [T, N, 24]
    dom_mode_raw = d["dom_mode"].astype(np.int8)    # [T, N, 24]
    has_los_raw = d["has_los_pos"].astype(bool)     # [T, N]
    tx_poses = d["tx_poses"].astype(np.float32)     # [T, 4]

    # For each cell (ix, iy), pick the RX point closest to the cell center
    ix_r = np.clip(np.floor(rx_xy[:, 0] / RES128).astype(np.int32), 0, G128 - 1)
    iy_r = np.clip(np.floor(rx_xy[:, 1] / RES128).astype(np.int32), 0, G128 - 1)
    cx_r = (ix_r + 0.5) * RES128
    cy_r = (iy_r + 0.5) * RES128
    dist2_r = (rx_xy[:, 0] - cx_r) ** 2 + (rx_xy[:, 1] - cy_r) ** 2

    cell_idx = np.full((G128, G128), -1, dtype=np.int32)
    best_d2 = np.full((G128, G128), np.inf, dtype=np.float32)
    for k in range(len(rx_xy)):
        x_i, y_i = ix_r[k], iy_r[k]
        if dist2_r[k] < best_d2[x_i, y_i]:
            best_d2[x_i, y_i] = dist2_r[k]
            cell_idx[x_i, y_i] = k

    # Fill any free_128 cells missing a direct hit by 1-2 ring free-space neighbors (never crossing walls!)
    for _ in range(3):
        missing = free_128 & (cell_idx < 0)
        if not np.any(missing):
            break
        ms = np.argwhere(missing)
        updates = []
        for ix, iy in ms:
            found = -1
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)):
                qx, qy = ix + dx, iy + dy
                if 0 <= qx < G128 and 0 <= qy < G128 and free_128[qx, qy] and cell_idx[qx, qy] >= 0:
                    found = int(cell_idx[qx, qy])
                    break
            if found >= 0:
                updates.append((ix, iy, found))
        for ix, iy, val in updates:
            cell_idx[ix, iy] = val

    valid_cell = cell_idx >= 0
    safe_idx = np.where(valid_cell, cell_idx, 0)

    # Precompute unit rays for SNR direction computation (24 CW azimuths)
    ang_ccw_rad = -np.deg2rad(ANGLES_CW)
    ux_24 = np.cos(ang_ccw_rad).astype(np.float32)
    uy_24 = np.sin(ang_ccw_rad).astype(np.float32)

    worlds = []
    for ti in range(n_tx):
        tx_x, tx_y = float(tx_poses[ti, 0]), float(tx_poses[ti, 1])

        ga = np.where(valid_cell[:, :, None], gain_a_raw[ti][safe_idx], -140.0).astype(np.float32)
        gb = np.where(valid_cell[:, :, None], gain_b_raw[ti][safe_idx], -140.0).astype(np.float32)
        dm = np.where(valid_cell[:, :, None], dom_mode_raw[ti][safe_idx], 3).astype(np.uint8)
        hl = np.where(valid_cell, has_los_raw[ti][safe_idx], False)

        # Link state l(x) in {0=LOS, 1=1-Refl, 2=2+/Diff, 3=Outage}
        has_refl = np.any(dm == 1, axis=-1)
        has_diff = np.any(dm == 2, axis=-1)
        ls = np.full((G128, G128), 3, dtype=np.uint8)
        ls[has_diff] = 2
        ls[has_refl] = 1
        ls[hl] = 0
        ls[~valid_cell] = 3

        # Geodesic distance field (exact wall-aware 8-connected Dijkstra)
        geod = _compute_geod_128(nav_128, tx_x, tx_y)

        # Noiseless AoA target (peak azimuth of directional RF-A gain)
        peak_k = np.argmax(ga, axis=-1)
        aoa_cw = ANGLES_CW[peak_k].astype(np.float32)
        aoa_cw[ls == 3] = np.nan

        # Aggregate TX-power-independent linear-mean power field S(x) smoothed over free space (sigma=0.25m=2 cells)
        lin_a = np.power(10.0, np.clip(ga, -140.0, 0.0) / 10.0)
        lin_b = np.power(10.0, np.clip(gb, -140.0, 0.0) / 10.0)
        s_lin = 0.5 * (np.mean(lin_a, axis=-1) + np.mean(lin_b, axis=-1))
        s_db = 10.0 * np.log10(np.maximum(1e-14, s_lin))
        # Normalized Gaussian smoothing strictly within free space (never bleeding across walls!)
        fm = (free_128 & valid_cell).astype(np.float32)
        num_s = gaussian_filter(s_db * fm, sigma=2.0, mode="constant", cval=0.0)
        den_s = gaussian_filter(fm, sigma=2.0, mode="constant", cval=0.0)
        s_smooth = np.where(den_s > 1e-4, num_s / np.maximum(den_s, 1e-4), -140.0).astype(np.float32)

        # SNR ascent target along 24 contiguous traversable rays r in {0.2, 0.4, 0.6, 0.8, 1.0} m
        snr_dir = np.full((G128, G128), np.nan, dtype=np.float32)
        snr_valid = np.zeros((G128, G128), dtype=bool)
        xs_nav, ys_nav = np.nonzero(nav_128 & valid_cell)
        if len(xs_nav) > 0:
            x0_m = (xs_nav.astype(np.float32) + 0.5) * RES128  # [M]
            y0_m = (ys_nav.astype(np.float32) + 0.5) * RES128
            M = len(xs_nav)
            q_sum = np.zeros((M, 24), dtype=np.float32)
            q_cnt = np.zeros((M, 24), dtype=np.int32)
            alive = np.ones((M, 24), dtype=bool)
            for r_m in RAY_RADII_M:
                rx_m = x0_m[:, None] + r_m * ux_24[None, :]
                ry_m = y0_m[:, None] + r_m * uy_24[None, :]
                qx = np.floor(rx_m / RES128).astype(np.int32)
                qy = np.floor(ry_m / RES128).astype(np.int32)
                inb = (qx >= 0) & (qx < G128) & (qy >= 0) & (qy < G128)
                qx_s = np.clip(qx, 0, G128 - 1)
                qy_s = np.clip(qy, 0, G128 - 1)
                step_ok = inb & free_128[qx_s, qy_s] & valid_cell[qx_s, qy_s]
                alive &= step_ok
                q_sum += np.where(alive, s_smooth[qx_s, qy_s], 0.0)
                q_cnt += alive.astype(np.int32)
            valid_dir = q_cnt >= 2
            q_mean = np.where(valid_dir, q_sum / np.maximum(q_cnt, 1), -1e9)
            any_v = np.any(valid_dir, axis=1)
            best_k = np.argmax(q_mean, axis=1)
            snr_dir[xs_nav[any_v], ys_nav[any_v]] = ANGLES_CW[best_k[any_v]]
            snr_valid[xs_nav[any_v], ys_nav[any_v]] = True

        worlds.append({
            "tx_xy": np.array([tx_x, tx_y], dtype=np.float32),
            "gain_a": ga.astype(np.float16),
            "gain_b": gb.astype(np.float16),
            "link_state": ls,
            "geod_dist": np.where(np.isfinite(geod), geod, 99.0).astype(np.float16),
            "aoa_cw_deg": aoa_cw.astype(np.float16),
            "snr_dir_cw_deg": snr_dir.astype(np.float16),
            "snr_dir_valid": snr_valid,
        })

    return {
        "room_id": rid,
        "wh": np.array([wx, hy], dtype=np.float32),
        "occ_64": occ_64,
        "nav_64": nav_64,
        "free_128": free_128,
        "nav_128": nav_128,
        "worlds": worlds,
    }


def main() -> None:
    t0 = time.perf_counter()
    files = sorted(TRAIN_DIR.glob("*.npz"))
    assert len(files) == 100, f"Expected 100 train rooms, got {len(files)}"
    print(f"[PRECOMPUTE PIRL TWIN] Processing {len(files)} train rooms across 8 workers...", flush=True)

    results: List[Dict] = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_process_one_room, str(f)): f.name for f in files}
        for i, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if i % 20 == 0 or i == len(files):
                print(f"  [{i:3d}/100] elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    results.sort(key=lambda r: r["room_id"])
    room_ids = np.array([r["room_id"] for r in results], dtype=np.int32)
    assert len(set(room_ids.tolist())) == 100
    assert set(room_ids.tolist()).isdisjoint(VAL_12_SET | TEST_28_SET)

    room_wh = np.stack([r["wh"] for r in results], axis=0)
    occ_64 = np.stack([r["occ_64"] for r in results], axis=0)
    nav_64 = np.stack([r["nav_64"] for r in results], axis=0)
    free_128 = np.stack([r["free_128"] for r in results], axis=0)
    nav_128 = np.stack([r["nav_128"] for r in results], axis=0)

    w_room_idx, w_tx_xy = [], []
    w_ga, w_gb, w_ls, w_gd, w_aoa, w_snr, w_snrv = [], [], [], [], [], [], []
    for r_i, r in enumerate(results):
        for w in r["worlds"]:
            w_room_idx.append(r_i)
            w_tx_xy.append(w["tx_xy"])
            w_ga.append(w["gain_a"])
            w_gb.append(w["gain_b"])
            w_ls.append(w["link_state"])
            w_gd.append(w["geod_dist"])
            w_aoa.append(w["aoa_cw_deg"])
            w_snr.append(w["snr_dir_cw_deg"])
            w_snrv.append(w["snr_dir_valid"])

    print(f"[SAVING] {len(w_room_idx)} worlds across 100 rooms -> {OUT_PATH} ...", flush=True)
    np.savez(
        OUT_PATH,
        room_ids=room_ids,
        room_wh=room_wh,
        occ_64=occ_64,
        nav_64=nav_64,
        free_128=free_128,
        nav_128=nav_128,
        world_room_idx=np.asarray(w_room_idx, dtype=np.int32),
        world_tx_xy=np.stack(w_tx_xy, axis=0),
        gain_a=np.stack(w_ga, axis=0),
        gain_b=np.stack(w_gb, axis=0),
        link_state=np.stack(w_ls, axis=0),
        geod_dist=np.stack(w_gd, axis=0),
        aoa_cw_deg=np.stack(w_aoa, axis=0),
        snr_dir_cw_deg=np.stack(w_snr, axis=0),
        snr_dir_valid=np.stack(w_snrv, axis=0),
    )
    mb = OUT_PATH.stat().st_size / (1024 * 1024)
    print(f"[DONE] Saved {OUT_PATH} ({mb:.1f} MB) in {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()
