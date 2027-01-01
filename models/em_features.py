"""Pure-NumPy feature extractors & exact 2D geometric kernels for Spatial EM World Model.

ZERO PyTorch dependency — runs identically on RTX 4090 training CPU workers and Jetson Xavier NX!
Provides:
  - `recompute_geo_clearance`: Consistent EDT clearance map (channel 2) shared by training & deployment
  - `trace_rays_dda_grid`: Exact vectorized Amanatides & Woo 2D DDA ray traversal (zero missed walls!)
  - `extract_candidate_features_numpy` / `build_rf_stamp_numpy`: Legacy V1 helpers (for E3/E4 ablations)
"""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
from scipy.ndimage import distance_transform_edt

from sim.antenna_ht5 import ht5_gain_db_numpy


def recompute_geo_clearance(geo_map: np.ndarray, extent_m: float = 16.0) -> np.ndarray:
    """Recompute channel 2 (normalized obstacle clearance EDT) strictly from visible occupancy.

    Guarantees zero leakage of hidden/unseen walls into `geo_map[2]` during both training and deployment:
      - `occ = geo_map[0] > 0.5`
      - `unknown = geo_map[3] > 0.5`
      - `geo_map[2] = clip(EDT(~occ) * res / 3.0, 0, 1)`, zeroed wherever `unknown` is True.
    """
    geo = np.asarray(geo_map, dtype=np.float32).copy()
    G = geo.shape[1]
    res = float(extent_m) / float(G)
    occ = geo[0] > 0.5
    unknown = geo[3] > 0.5
    if np.any(occ):
        clear_m = distance_transform_edt(~occ) * res
    else:
        clear_m = np.full((G, G), 3.0, dtype=np.float32)
    geo[2] = np.clip(clear_m / 3.0, 0.0, 1.0).astype(np.float32)
    geo[2, unknown] = 0.0
    return geo


def trace_rays_dda_grid(
    p0_xy: np.ndarray,       # [N, 2] ray start in meters
    p1_xy: np.ndarray,       # [N, 2] ray end in meters
    occ_grid: np.ndarray,    # [G, G] bool or float (>0.5)
    unk_grid: np.ndarray,    # [G, G] bool or float (>0.5)
    clear_grid: np.ndarray,  # [G, G] float normalized clearance [0, 1]
    extent_m: float = 16.0,
) -> Dict[str, np.ndarray]:
    """Exact vectorized 2D Amanatides & Woo DDA traversal across a [G, G] occupancy grid.

    Visits EVERY grid cell intersected by each segment p0 -> p1 (zero wall skipping at any range!).
    Computes exact analytical path lengths inside occupied and unknown cells, distinct wall-crossing
    counts, first-hit & last-exit fractional distances, and path clearance statistics.
    """
    G = occ_grid.shape[0]
    res = float(extent_m) / float(G)
    occ = np.asarray(occ_grid > 0.5, dtype=bool)
    unk = np.asarray(unk_grid > 0.5, dtype=bool)
    clr = np.asarray(clear_grid, dtype=np.float32)

    eps = 1e-4
    x0 = np.clip(np.asarray(p0_xy[:, 0], dtype=np.float64), eps, extent_m - eps)
    y0 = np.clip(np.asarray(p0_xy[:, 1], dtype=np.float64), eps, extent_m - eps)
    x1 = np.clip(np.asarray(p1_xy[:, 0], dtype=np.float64), eps, extent_m - eps)
    y1 = np.clip(np.asarray(p1_xy[:, 1], dtype=np.float64), eps, extent_m - eps)

    N = len(x0)
    dx = x1 - x0
    dy = y1 - y0
    dist = np.hypot(dx, dy)

    ix = np.clip(np.floor(x0 / res).astype(np.int32), 0, G - 1)
    iy = np.clip(np.floor(y0 / res).astype(np.int32), 0, G - 1)
    tx = np.clip(np.floor(x1 / res).astype(np.int32), 0, G - 1)
    ty = np.clip(np.floor(y1 / res).astype(np.int32), 0, G - 1)

    step_x = np.where(dx >= 0.0, 1, -1).astype(np.int32)
    step_y = np.where(dy >= 0.0, 1, -1).astype(np.int32)

    # Next grid boundary in x and y along the ray
    next_bx = np.where(dx >= 0.0, (ix + 1) * res, ix * res)
    next_by = np.where(dy >= 0.0, (iy + 1) * res, iy * res)

    abs_dx = np.abs(dx)
    abs_dy = np.abs(dy)
    t_max_x = np.where(abs_dx > 1e-12, (next_bx - x0) / np.where(abs_dx > 1e-12, dx, 1.0), np.inf)
    t_max_y = np.where(abs_dy > 1e-12, (next_by - y0) / np.where(abs_dy > 1e-12, dy, 1.0), np.inf)
    t_delta_x = np.where(abs_dx > 1e-12, res / np.where(abs_dx > 1e-12, abs_dx, 1.0), np.inf)
    t_delta_y = np.where(abs_dy > 1e-12, res / np.where(abs_dy > 1e-12, abs_dy, 1.0), np.inf)

    # Accumulators
    l_occ = np.zeros(N, dtype=np.float64)
    l_unk = np.zeros(N, dtype=np.float64)
    n_wall = np.zeros(N, dtype=np.int32)
    first_hit_t = np.ones(N, dtype=np.float64)
    last_exit_t = np.zeros(N, dtype=np.float64)
    clr_sum = np.zeros(N, dtype=np.float64)
    clr_min = np.ones(N, dtype=np.float64)
    prev_occ = np.zeros(N, dtype=bool)
    has_hit = np.zeros(N, dtype=bool)

    t_cur = np.zeros(N, dtype=np.float64)
    active = dist > 1e-6

    max_steps = int(np.max(np.abs(tx - ix) + np.abs(ty - iy))) + 2 if N > 0 else 0
    max_steps = min(max_steps, 2 * G + 2)

    for _ in range(max_steps):
        if not np.any(active):
            break
        t_next = np.minimum(np.minimum(t_max_x, t_max_y), 1.0)
        dt_seg = np.where(active, np.maximum(0.0, t_next - t_cur), 0.0)
        seg_len = dt_seg * dist

        c_occ = occ[ix, iy] & active
        c_unk = unk[ix, iy] & active
        c_clr = clr[ix, iy]

        # Ignore tiny endpoint overlap right at start/end cell (< 3% of segment) when counting distinct walls
        interior = active & (t_next > 0.03) & (t_cur < 0.97)
        c_occ_int = c_occ & interior

        l_occ += np.where(c_occ, seg_len, 0.0)
        l_unk += np.where(c_unk, seg_len, 0.0)
        enter_wall = c_occ_int & (~prev_occ)
        n_wall += enter_wall.astype(np.int32)
        first_hit_t = np.where(c_occ_int & (~has_hit), t_cur, first_hit_t)
        has_hit |= c_occ_int
        last_exit_t = np.where(c_occ_int, t_next, last_exit_t)
        prev_occ = np.where(active, c_occ_int, prev_occ)

        clr_sum += dt_seg * c_clr
        clr_min = np.where(active & (dt_seg > 1e-6), np.minimum(clr_min, c_clr), clr_min)

        # Advance to next cell
        done_now = (t_next >= 1.0 - 1e-12) | ((ix == tx) & (iy == ty))
        active = active & (~done_now)
        go_x = active & (t_max_x <= t_max_y)
        go_y = active & (~go_x)

        t_cur = t_next
        ix = np.clip(np.where(go_x, ix + step_x, ix), 0, G - 1)
        iy = np.clip(np.where(go_y, iy + step_y, iy), 0, G - 1)
        t_max_x = np.where(go_x, t_max_x + t_delta_x, t_max_x)
        t_max_y = np.where(go_y, t_max_y + t_delta_y, t_max_y)

    safe_dist = np.maximum(dist, 1e-6)
    return {
        "dist": dist.astype(np.float32),
        "n_wall": n_wall.astype(np.float32),
        "l_occ": l_occ.astype(np.float32),
        "l_unk": l_unk.astype(np.float32),
        "unk_frac": np.clip(l_unk / safe_dist, 0.0, 1.0).astype(np.float32),
        "first_hit_dist": (first_hit_t * dist).astype(np.float32),
        "last_exit_dist": (last_exit_t * dist).astype(np.float32),
        "first_hit_frac": first_hit_t.astype(np.float32),
        "last_exit_frac": last_exit_t.astype(np.float32),
        "mean_clear": np.clip(clr_sum, 0.0, 1.0).astype(np.float32),
        "min_clear": np.clip(clr_min, 0.0, 1.0).astype(np.float32),
        "has_hit": has_hit,
    }


def extract_candidate_features_numpy(
    em_map: np.ndarray,      # (16, 64, 64)
    geo_map: np.ndarray,     # (4, 64, 64)
    rx_xy: np.ndarray,       # (N, 2)
    rf_a_cw_deg: np.ndarray, # (N,)
    tx_xy: np.ndarray,       # (N, 2)
    tx_phi_cw: np.ndarray,   # (N,)
    extent_m: float = 16.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic NumPy feature extractor feeding V1 static-shape `observation_model.onnx` ([N, 64]).

    Returns:
        cand_feat: (N, 64) float32 tensor
        base_gain_a: (N,) smooth FSPL baseline [dB] (-42 - 20*log10(d))
        base_gain_b: (N,) smooth FSPL baseline [dB] (-42 - 20*log10(d))
    """
    N = len(rx_xy)
    dx = tx_xy[:, 0] - rx_xy[:, 0]
    dy = tx_xy[:, 1] - rx_xy[:, 1]
    dist = np.hypot(dx, dy)
    dist_safe = np.maximum(0.35, dist)

    bearing_rx_to_tx_cw = -np.rad2deg(np.arctan2(dy, dx))
    bearing_tx_to_rx_cw = ((bearing_rx_to_tx_cw + 360.0) % 360.0) - 180.0

    rel_rx_a = np.deg2rad(((bearing_rx_to_tx_cw - rf_a_cw_deg + 180.0) % 360.0) - 180.0)
    rel_rx_b = np.deg2rad(((bearing_rx_to_tx_cw - (rf_a_cw_deg + 180.0) + 180.0) % 360.0) - 180.0)
    rel_tx = np.deg2rad(((bearing_tx_to_rx_cw - tx_phi_cw + 180.0) % 360.0) - 180.0)

    yaw_a_ccw = -np.deg2rad(rf_a_cw_deg)
    yaw_tx_ccw = -np.deg2rad(tx_phi_cw)

    th_h = np.full(N, 0.5 * 3.141592653589793, dtype=np.float32)
    g_rx_a = ht5_gain_db_numpy(th_h, rel_rx_a).astype(np.float32)
    g_rx_b = ht5_gain_db_numpy(th_h, rel_rx_b).astype(np.float32)
    g_tx = ht5_gain_db_numpy(th_h, rel_tx).astype(np.float32)

    fspl = (-42.0 - 20.0 * np.log10(dist_safe)).astype(np.float32)
    base_gain_a = fspl
    base_gain_b = fspl

    geom_feat = np.stack([
        dx / extent_m,
        dy / extent_m,
        dist / extent_m,
        np.log10(dist_safe),
        np.cos(rel_rx_a),
        np.sin(rel_rx_a),
        np.cos(rel_tx),
        np.sin(rel_tx),
        np.cos(yaw_a_ccw),
        np.sin(yaw_a_ccw),
        np.cos(yaw_tx_ccw),
        np.sin(yaw_tx_ccw),
        g_rx_a / 10.0,
        g_rx_b / 10.0,
        g_tx / 10.0,
        (g_rx_a + g_tx) / 20.0,
    ], axis=-1).astype(np.float32)  # (N, 16)

    G = geo_map.shape[1]
    res = extent_m / G
    ts = np.linspace(0.06, 0.94, 10, dtype=np.float32)[None, :]
    sx = rx_xy[:, 0:1] + dx[:, None] * ts
    sy = rx_xy[:, 1:2] + dy[:, None] * ts
    ix_ray = np.clip(np.floor(sx / res).astype(np.int32), 0, G - 1)
    iy_ray = np.clip(np.floor(sy / res).astype(np.int32), 0, G - 1)
    occ_ray = geo_map[0, ix_ray, iy_ray]
    clear_ray = geo_map[2, ix_ray, iy_ray]

    # Exact DDA wall count replaces undersampled 10-point transition estimate!
    dda = trace_rays_dda_grid(rx_xy, tx_xy, geo_map[0], geo_map[3], geo_map[2], extent_m=extent_m)
    transitions = dda["n_wall"]

    probe_ds = np.array([0.8, 1.8, 3.0, 4.5], dtype=np.float32)[None, :]
    rx_bx = rx_xy[:, 0:1] + np.cos(yaw_a_ccw)[:, None] * probe_ds
    rx_by = rx_xy[:, 1:2] + np.sin(yaw_a_ccw)[:, None] * probe_ds
    tx_bx = tx_xy[:, 0:1] + np.cos(yaw_tx_ccw)[:, None] * probe_ds
    tx_by = tx_xy[:, 1:2] + np.sin(yaw_tx_ccw)[:, None] * probe_ds
    rx_beam_hit = np.max(geo_map[0, np.clip(np.floor(rx_bx / res).astype(np.int32), 0, G - 1), np.clip(np.floor(rx_by / res).astype(np.int32), 0, G - 1)], axis=1, keepdims=True)
    tx_beam_hit = np.max(geo_map[0, np.clip(np.floor(tx_bx / res).astype(np.int32), 0, G - 1), np.clip(np.floor(tx_by / res).astype(np.int32), 0, G - 1)], axis=1, keepdims=True)

    ray_feat = np.concatenate([
        occ_ray,
        np.mean(clear_ray, axis=1, keepdims=True),
        np.minimum(3.0, transitions[:, None]) / 3.0,
        rx_beam_hit.astype(np.float32),
        tx_beam_hit.astype(np.float32),
    ], axis=-1).astype(np.float32)  # (N, 14)

    ix_rx = np.clip(np.floor(rx_xy[:, 0] / res).astype(np.int32), 0, G - 1)
    iy_rx = np.clip(np.floor(rx_xy[:, 1] / res).astype(np.int32), 0, G - 1)
    ix_tx = np.clip(np.floor(tx_xy[:, 0] / res).astype(np.int32), 0, G - 1)
    iy_tx = np.clip(np.floor(tx_xy[:, 1] / res).astype(np.int32), 0, G - 1)

    ix_rb = np.clip(np.floor((rx_xy[:, 0] + 2.0 * np.cos(yaw_a_ccw)) / res).astype(np.int32), 0, G - 1)
    iy_rb = np.clip(np.floor((rx_xy[:, 1] + 2.0 * np.sin(yaw_a_ccw)) / res).astype(np.int32), 0, G - 1)
    ix_tb = np.clip(np.floor((tx_xy[:, 0] + 2.0 * np.cos(yaw_tx_ccw)) / res).astype(np.int32), 0, G - 1)
    iy_tb = np.clip(np.floor((tx_xy[:, 1] + 2.0 * np.sin(yaw_tx_ccw)) / res).astype(np.int32), 0, G - 1)

    em_rx = em_map[:12, ix_rx, iy_rx].T
    em_tx = em_map[:12, ix_tx, iy_tx].T
    em_rb = em_map[11:16, ix_rb, iy_rb].T
    em_tb = em_map[11:16, ix_tb, iy_tb].T

    cand_feat = np.concatenate([geom_feat, ray_feat, em_rx, em_tx, em_rb, em_tb], axis=-1).astype(np.float32)
    return cand_feat, base_gain_a, base_gain_b


def build_rf_stamp_numpy(
    obs_xy: np.ndarray,           # (M, 2)
    obs_rf_a_cw: np.ndarray,      # (M,)
    obs_c_a: np.ndarray,          # (M,)
    obs_c_b: np.ndarray,          # (M,)
    geo_map: np.ndarray,          # (4, 64, 64)
    grid_size: int = 64,
    extent_m: float = 16.0,
) -> np.ndarray:
    """Project scale-invariant RF sweep observations onto an 8-channel (8, 64, 64) spatial tensor."""
    stamp = np.zeros((8, grid_size, grid_size), dtype=np.float32)
    if len(obs_xy) == 0:
        return stamp

    res = extent_m / grid_size
    ca_max, ca_min = float(np.max(obs_c_a)), float(np.min(obs_c_a))
    cb_max, cb_min = float(np.max(obs_c_b)), float(np.min(obs_c_b))
    rel_a = np.clip((obs_c_a - ca_min) / max(8.0, ca_max - ca_min), 0.0, 1.0).astype(np.float32)
    rel_b = np.clip((obs_c_b - cb_min) / max(8.0, cb_max - cb_min), 0.0, 1.0).astype(np.float32)

    ixs = np.clip(np.floor(obs_xy[:, 0] / res).astype(np.int32), 0, grid_size - 1)
    iys = np.clip(np.floor(obs_xy[:, 1] / res).astype(np.int32), 0, grid_size - 1)
    occ = geo_map[0] > 0.5

    for k in range(len(obs_xy)):
        ix, iy = int(ixs[k]), int(iys[k])
        stamp[0, ix, iy] = 1.0
        stamp[7, ix, iy] = min(1.0, stamp[7, ix, iy] + 0.15)
        if rel_a[k] >= stamp[2, ix, iy]:
            stamp[2, ix, iy] = rel_a[k]
            ang_ccw = -np.deg2rad(obs_rf_a_cw[k])
            stamp[4, ix, iy] = float(np.cos(ang_ccw))
            stamp[5, ix, iy] = float(np.sin(ang_ccw))
        if rel_b[k] > stamp[3, ix, iy]:
            stamp[3, ix, iy] = rel_b[k]

        if rel_a[k] > 0.65:
            ang_ccw = -np.deg2rad(obs_rf_a_cw[k])
            ca, sa = float(np.cos(ang_ccw)), float(np.sin(ang_ccw))
            x0, y0 = float(obs_xy[k, 0]), float(obs_xy[k, 1])
            for step_i in range(1, 32):
                d = step_i * res
                rx_i = int(np.floor((x0 + d * ca) / res))
                ry_i = int(np.floor((y0 + d * sa) / res))
                if not (0 <= rx_i < grid_size and 0 <= ry_i < grid_size):
                    break
                stamp[6, rx_i, ry_i] = min(1.0, stamp[6, rx_i, ry_i] + 0.12 * float(rel_a[k]))
                if occ[rx_i, ry_i]:
                    break

    cur_x, cur_y = int(ixs[-1]), int(iys[-1])
    stamp[1, max(0, cur_x - 1) : min(grid_size, cur_x + 2), max(0, cur_y - 1) : min(grid_size, cur_y + 2)] = 1.0
    return stamp
