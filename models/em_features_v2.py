"""V2 Physics-Grounded Multi-Angle EM Feature Extractor (136 dims, Pure NumPy, Xavier NX Ready).

Implements Codex Section 4.2 & 6.2-6.3 exact geometry + propagation feature pipeline:
  1. Exact 2D Amanatides & Woo DDA direct-ray traversal (`N_wall`, `L_occ`, `L_unk`, hit/exit fractions)
  2. Fast C-backed `scipy.sparse.csgraph.dijkstra` propagation geodesic distances (`d_geo`, `d_opt`)
     & doorway portal bearing extraction on the uninflated 64x64 occupancy grid (< 0.8 ms/keyframe!)
  3. Straight wall-segment extraction from LiDAR occupancy + vectorized 1-bounce mirror reflection
     solver keeping the top-2 physically valid mirror paths (exact reflection point, incidence angle,
     finite-segment edge clearance, two-leg DDA occlusion check!)
  4. True 3D staggered dual-HT5 antenna geometry (`compute_dual_rx_poses`: z_A=0.40m, z_B=0.45m,
     z_TX=0.50m, radial/lateral lever arms — no flat theta=pi/2 approximation!)
  5. Outputs BOTH the static `[N, 136]` feature vector for `observation_model_v2.onnx` AND exact
     linear physics path bases `(p0_a, p0_b, p1_a, p1_b, p2_a, p2_b, n_wall, v1, v2)` for the
     differentiable physics power-sum skeleton:
         mu_phys = -41.99 + 10*log10(P_0 + P_1 + P_2),    mu = mu_phys + delta_theta
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from models.em_features import recompute_geo_clearance, trace_rays_dda_grid
from sim.antenna_ht5 import ht5_gain_db_numpy
from sim.propagation_sionna import DualAntennaGeometry, compute_dual_rx_poses

FSPL_1M_3GHZ_DB = -41.99  # 20 * log10(lambda / (4 * pi)) at 3.0 GHz
DEFAULT_TX_Z_M = 0.50
DEFAULT_GEOM = DualAntennaGeometry()


def bilinear_sample_map_numpy(feat_map: np.ndarray, xy: np.ndarray, extent_m: float = 16.0) -> np.ndarray:
    """Bilinearly sample [C, G, G] feature map at continuous world coordinates xy [N, 2].

    Matches PyTorch `F.grid_sample(..., align_corners=False)` exact cell-center convention where
    cell index `i` is centered at `(i + 0.5) * res`!
    """
    C, G, _ = feat_map.shape
    res = float(extent_m) / float(G)
    gx = np.clip(xy[:, 0].astype(np.float64) / res - 0.5, 0.0, float(G - 1) - 1e-6)
    gy = np.clip(xy[:, 1].astype(np.float64) / res - 0.5, 0.0, float(G - 1) - 1e-6)

    x0 = np.floor(gx).astype(np.int32)
    y0 = np.floor(gy).astype(np.int32)
    x1 = np.minimum(x0 + 1, G - 1)
    y1 = np.minimum(y0 + 1, G - 1)
    wx = (gx - x0).astype(np.float32)  # [N]
    wy = (gy - y0).astype(np.float32)  # [N]

    v00 = feat_map[:, x0, y0]  # [C, N]
    v10 = feat_map[:, x1, y0]
    v01 = feat_map[:, x0, y1]
    v11 = feat_map[:, x1, y1]

    out = (
        v00 * ((1.0 - wx) * (1.0 - wy))[None, :]
        + v10 * (wx * (1.0 - wy))[None, :]
        + v01 * ((1.0 - wx) * wy)[None, :]
        + v11 * (wx * wy)[None, :]
    )
    return out.T.astype(np.float32)  # [N, C]


def extract_wall_segments_from_occ(
    occ_grid: np.ndarray,  # [G, G] float/bool
    extent_m: float = 16.0,
    min_cells: int = 3,
    max_segments: int = 24,
) -> np.ndarray:
    """Extract straight planar reflector segments from a 2D occupancy grid (< 0.3 ms).

    Returns array [M, 9] with columns:
        [x0, y0, x1, y1, nx, ny, b, length_m, confidence]
    where `n = (nx, ny)` is unit normal, `b = nx*x0 + ny*y0`, and `length_m` is finite segment length.
    """
    G = occ_grid.shape[0]
    res = float(extent_m) / float(G)
    occ = np.asarray(occ_grid > 0.5, dtype=bool)
    raw_segs: List[Tuple[float, float, float, float, float, float, float, float, float]] = []

    # 1. Extract vertical runs (constant ix -> vertical wall along Y, normal along X)
    # Merge adjacent parallel 2-cell-thick bands into one clean wall plane
    used_v = np.zeros((G, G), dtype=bool)
    for ix in range(G):
        col = occ[ix, :]
        if not np.any(col):
            continue
        # Find contiguous runs of True in col
        diff = np.diff(np.concatenate(([0], col.astype(np.int8), [0])))
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        for s, e in zip(starts, ends):
            if e - s < min_cells:
                continue
            if np.mean(used_v[ix, s:e]) > 0.5:
                continue
            # Check if ix+1 also has an overlapping parallel wall thickness
            x_center = (ix + 0.5) * res
            if ix + 1 < G and np.mean(occ[ix + 1, s:e]) > 0.65:
                x_center = (ix + 1.0) * res
                used_v[ix + 1, s:e] = True
            used_v[ix, s:e] = True
            y0 = s * res
            y1 = e * res
            length = y1 - y0
            nx, ny = 1.0, 0.0
            b = x_center
            conf = min(1.0, length / 3.5)
            raw_segs.append((x_center, y0, x_center, y1, nx, ny, b, length, conf))

    # 2. Extract horizontal runs (constant iy -> horizontal wall along X, normal along Y)
    used_h = np.zeros((G, G), dtype=bool)
    for iy in range(G):
        row = occ[:, iy]
        if not np.any(row):
            continue
        diff = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        for s, e in zip(starts, ends):
            if e - s < min_cells:
                continue
            if np.mean(used_h[s:e, iy]) > 0.5:
                continue
            y_center = (iy + 0.5) * res
            if iy + 1 < G and np.mean(occ[s:e, iy + 1]) > 0.65:
                y_center = (iy + 1.0) * res
                used_h[s:e, iy + 1] = True
            used_h[s:e, iy] = True
            x0 = s * res
            x1 = e * res
            length = x1 - x0
            nx, ny = 0.0, 1.0
            b = y_center
            conf = min(1.0, length / 3.5)
            raw_segs.append((x0, y_center, x1, y_center, nx, ny, b, length, conf))

    if not raw_segs:
        return np.zeros((0, 9), dtype=np.float32)

    # Keep longest most reliable walls first
    raw_segs.sort(key=lambda s: s[7], reverse=True)
    return np.asarray(raw_segs[:max_segments], dtype=np.float32)


def build_propagation_graphs(
    geo_map: np.ndarray,  # [4, G, G]
    extent_m: float = 16.0,
    kappa_unk: float = 0.60,
) -> Tuple[csr_matrix, csr_matrix]:
    """Build two lightweight 8-connected sparse graphs on the uninflated propagation grid.

    - `graph_known`: traverses ONLY known-free cells (`geo_map[1] > 0.5`).
    - `graph_opt`: traverses all non-occupied cells (`geo_map[0] < 0.5`), charging `(1 + kappa_unk)`
      inside unknown cells (`geo_map[3] > 0.5`).
    """
    G = geo_map.shape[1]
    res = float(extent_m) / float(G)
    occ = geo_map[0] > 0.5
    free = geo_map[1] > 0.5
    unk = geo_map[3] > 0.5
    non_occ = ~occ

    # Vectorized 8-neighbor edges
    rows_k, cols_k, wts_k = [], [], []
    rows_o, cols_o, wts_o = [], [], []
    idx_grid = np.arange(G * G, dtype=np.int32).reshape(G, G)

    offsets = [
        (1, 0, res), (-1, 0, res), (0, 1, res), (0, -1, res),
        (1, 1, res * 1.41421356), (1, -1, res * 1.41421356),
        (-1, 1, res * 1.41421356), (-1, -1, res * 1.41421356),
    ]
    for dx, dy, step_m in offsets:
        sx0 = max(0, -dx)
        sx1 = min(G, G - dx)
        sy0 = max(0, -dy)
        sy1 = min(G, G - dy)
        tx0, tx1 = sx0 + dx, sx1 + dx
        ty0, ty1 = sy0 + dy, sy1 + dy

        u = idx_grid[sx0:sx1, sy0:sy1]
        v = idx_grid[tx0:tx1, ty0:ty1]

        # Known-free graph
        mk = free[sx0:sx1, sy0:sy1] & free[tx0:tx1, ty0:ty1]
        if np.any(mk):
            rows_k.append(u[mk])
            cols_k.append(v[mk])
            wts_k.append(np.full(int(np.sum(mk)), step_m, dtype=np.float32))

        # Optimistic propagation graph (non-occupied; unknown carries penalty 1 + kappa_unk)
        mo = non_occ[sx0:sx1, sy0:sy1] & non_occ[tx0:tx1, ty0:ty1]
        if np.any(mo):
            u_o = u[mo]
            v_o = v[mo]
            unk_edge = 0.5 * (unk[sx0:sx1, sy0:sy1][mo].astype(np.float32) + unk[tx0:tx1, ty0:ty1][mo].astype(np.float32))
            rows_o.append(u_o)
            cols_o.append(v_o)
            wts_o.append(step_m * (1.0 + kappa_unk * unk_edge))

    n_nodes = G * G
    if rows_k:
        gk = csr_matrix((np.concatenate(wts_k), (np.concatenate(rows_k), np.concatenate(cols_k))), shape=(n_nodes, n_nodes))
    else:
        gk = csr_matrix((n_nodes, n_nodes), dtype=np.float32)
    if rows_o:
        go = csr_matrix((np.concatenate(wts_o), (np.concatenate(rows_o), np.concatenate(cols_o))), shape=(n_nodes, n_nodes))
    else:
        go = csr_matrix((n_nodes, n_nodes), dtype=np.float32)
    return gk, go


def compute_geodesic_portal_fields(
    rx_xy: Tuple[float, float],
    tx_xy: np.ndarray,      # [N_xy, 2]
    geo_map: np.ndarray,    # [4, G, G]
    extent_m: float = 16.0,
    graphs: Optional[Tuple[csr_matrix, csr_matrix]] = None,
) -> Dict[str, np.ndarray]:
    """Compute exact geodesic distances (d_geo, d_opt), reachability masks, and first/last portal bearings."""
    G = geo_map.shape[1]
    res = float(extent_m) / float(G)
    if graphs is None:
        gk, go = build_propagation_graphs(geo_map, extent_m=extent_m)
    else:
        gk, go = graphs

    rx_ix = int(np.clip(math.floor(rx_xy[0] / res), 0, G - 1))
    rx_iy = int(np.clip(math.floor(rx_xy[1] / res), 0, G - 1))
    src_node = rx_ix * G + rx_iy

    dist_k = dijkstra(gk, directed=True, indices=src_node, return_predecessors=False)
    dist_o, pred_o = dijkstra(go, directed=True, indices=src_node, return_predecessors=True)

    tx_ix = np.clip(np.floor(tx_xy[:, 0] / res).astype(np.int32), 0, G - 1)
    tx_iy = np.clip(np.floor(tx_xy[:, 1] / res).astype(np.int32), 0, G - 1)
    tgt_nodes = tx_ix * G + tx_iy

    dk = dist_k[tgt_nodes]
    do = dist_o[tgt_nodes]
    reach_geo = np.isfinite(dk)
    reach_opt = np.isfinite(do)

    d_euclid = np.maximum(0.35, np.hypot(tx_xy[:, 0] - rx_xy[0], tx_xy[:, 1] - rx_xy[1]))
    d_geo_val = np.where(reach_geo, np.maximum(d_euclid, dk), d_euclid)
    d_opt_val = np.where(reach_opt, np.maximum(d_euclid, do), d_euclid)

    log_geo_ratio = np.where(reach_geo, np.clip(np.log(d_geo_val / d_euclid), 0.0, 2.5), 0.0).astype(np.float32)
    log_opt_ratio = np.where(reach_opt, np.clip(np.log(d_opt_val / d_euclid), 0.0, 2.5), 0.0).astype(np.float32)

    # First & last portal directions along shortest optimistic propagation path (via fast 4-step predecessor hop)
    N = len(tx_xy)
    direct_ccw = np.arctan2(tx_xy[:, 1] - rx_xy[1], tx_xy[:, 0] - rx_xy[0])
    first_portal_ccw = direct_ccw.copy()
    last_portal_ccw = ((direct_ccw + math.pi) % (2.0 * math.pi)) - math.pi  # default TX->RX

    # Fast vectorized predecessor trace: jump backwards up to 4 cells for last portal, and find cell
    # ~1.0 m (4 cells) from src_node for first portal!
    # Compute step-from-source lookup by backtracking only reachable targets (N <= 256 -> <0.15 ms)
    for i in range(N):
        if not reach_opt[i]:
            continue
        node = int(tgt_nodes[i])
        if node == src_node:
            continue
        # Step back up to 5 hops from TX for last-portal incoming direction
        cur = node
        hops = 0
        last_ref = node
        path_nodes = [cur]
        while cur != src_node and cur >= 0 and hops < 160:
            nxt = int(pred_o[cur])
            if nxt < 0 or nxt == cur:
                break
            cur = nxt
            path_nodes.append(cur)
            hops += 1
            if hops == 4:
                last_ref = cur
        if cur == src_node and len(path_nodes) >= 2:
            # First portal: node ~4 cells from RX (path_nodes[-1] == src_node)
            fp_node = path_nodes[max(0, len(path_nodes) - 5)]
            fx = (fp_node // G + 0.5) * res
            fy = (fp_node % G + 0.5) * res
            if math.hypot(fx - rx_xy[0], fy - rx_xy[1]) > 0.15:
                first_portal_ccw[i] = math.atan2(fy - rx_xy[1], fx - rx_xy[0])
            lx = (last_ref // G + 0.5) * res
            ly = (last_ref % G + 0.5) * res
            if math.hypot(lx - tx_xy[i, 0], ly - tx_xy[i, 1]) > 0.15:
                last_portal_ccw[i] = math.atan2(ly - tx_xy[i, 1], lx - tx_xy[i, 0])

    return {
        "d_geo": d_geo_val.astype(np.float32),
        "d_opt": d_opt_val.astype(np.float32),
        "reach_geo": reach_geo.astype(np.float32),
        "reach_opt": reach_opt.astype(np.float32),
        "log_geo_ratio": log_geo_ratio,
        "log_opt_ratio": log_opt_ratio,
        "first_portal_ccw": first_portal_ccw.astype(np.float32),
        "last_portal_ccw": last_portal_ccw.astype(np.float32),
    }


def compute_top2_mirror_paths_xy(
    rx_xy: Tuple[float, float],
    tx_xy: np.ndarray,      # [N_xy, 2]
    segments: np.ndarray,   # [M, 9] from extract_wall_segments_from_occ
    geo_map: np.ndarray,    # [4, G, G]
    extent_m: float = 16.0,
    dda_fn=None,
) -> Dict[str, np.ndarray]:
    """Vectorized 1-bounce specular mirror reflection kernel keeping top-2 geometrically valid paths per XY site.

    All orientations phi_s at the same candidate XY share the exact same mirror paths!
    Returns arrays of shape [N_xy, 2] (for mirror path k=0 and k=1).
    """
    N = len(tx_xy)
    out_valid = np.zeros((N, 2), dtype=np.float32)
    out_d_refl = np.full((N, 2), 20.0, dtype=np.float32)
    out_len_ratio = np.zeros((N, 2), dtype=np.float32)
    out_tx_dep_ccw = np.zeros((N, 2), dtype=np.float32)
    out_rx_arr_ccw = np.zeros((N, 2), dtype=np.float32)
    out_cos_inc = np.zeros((N, 2), dtype=np.float32)
    out_unk_frac = np.zeros((N, 2), dtype=np.float32)
    out_n_wall = np.zeros((N, 2), dtype=np.float32)
    out_seg_conf = np.zeros((N, 2), dtype=np.float32)
    out_edge_clr = np.zeros((N, 2), dtype=np.float32)

    M = len(segments)
    if N == 0 or M == 0:
        return {
            "valid": out_valid, "d_refl": out_d_refl, "len_ratio": out_len_ratio,
            "tx_dep_ccw": out_tx_dep_ccw, "rx_arr_ccw": out_rx_arr_ccw,
            "cos_inc": out_cos_inc, "unk_frac": out_unk_frac, "n_wall": out_n_wall,
            "seg_conf": out_seg_conf, "edge_clr": out_edge_clr,
        }

    rx = np.array([rx_xy[0], rx_xy[1]], dtype=np.float64)
    sx = tx_xy[:, 0].astype(np.float64)  # [N]
    sy = tx_xy[:, 1].astype(np.float64)  # [N]
    d_direct = np.maximum(0.35, np.hypot(sx - rx[0], sy - rx[1]))  # [N]

    p0x = segments[:, 0].astype(np.float64)[None, :]  # [1, M]
    p0y = segments[:, 1].astype(np.float64)[None, :]
    p1x = segments[:, 2].astype(np.float64)[None, :]
    p1y = segments[:, 3].astype(np.float64)[None, :]
    nx = segments[:, 4].astype(np.float64)[None, :]
    ny = segments[:, 5].astype(np.float64)[None, :]
    b = segments[:, 6].astype(np.float64)[None, :]
    slen = segments[:, 7].astype(np.float64)[None, :]
    sconf = segments[:, 8].astype(np.float64)[None, :]

    # Signed distances to wall plane: [1, M] for RX, [N, M] for TX
    dist_r = nx * rx[0] + ny * rx[1] - b          # [1, M]
    dist_s = nx * sx[:, None] + ny * sy[:, None] - b  # [N, M]

    # Mirror image s' = s - 2 * dist_s * n
    spx = sx[:, None] - 2.0 * dist_s * nx
    spy = sy[:, None] - 2.0 * dist_s * ny

    # Ray r -> s' intersects plane n^T q = b at t = -dist_r / (n^T (s' - r))
    denom = nx * (spx - rx[0]) + ny * (spy - rx[1])  # [N, M]
    same_side = (dist_r * dist_s > 0.03) & (np.abs(dist_r) > 0.16) & (np.abs(dist_s) > 0.16) & (np.abs(denom) > 1e-6)
    safe_denom = np.where(same_side, denom, 1.0)
    t_hit = -dist_r / safe_denom  # [N, M]
    qx = rx[0] + t_hit * (spx - rx[0])
    qy = rx[1] + t_hit * (spy - rx[1])

    # Project q onto finite segment [p0, p1]
    tx_seg = (p1x - p0x) / np.maximum(slen, 1e-6)
    ty_seg = (p1y - p0y) / np.maximum(slen, 1e-6)
    u = ((qx - p0x) * tx_seg + (qy - p0y) * ty_seg) / np.maximum(slen, 1e-6)
    on_seg = same_side & (t_hit > 0.02) & (t_hit < 0.98) & (u >= 0.0) & (u <= 1.0)

    # Geometry of both reflection legs
    leg1_dx, leg1_dy = qx - rx[0], qy - rx[1]  # RX -> Q
    leg2_dx, leg2_dy = qx - sx[:, None], qy - sy[:, None]  # TX -> Q
    d1 = np.hypot(leg1_dx, leg1_dy)
    d2 = np.hypot(leg2_dx, leg2_dy)
    d_refl = np.maximum(0.45, d1 + d2)
    cos_inc = np.abs(nx * (-leg1_dx) + ny * (-leg1_dy)) / np.maximum(d1, 1e-6)
    edge_clr = np.minimum(u, 1.0 - u) * slen

    geom_ok = on_seg & (cos_inc > 0.08) & (d1 > 0.20) & (d2 > 0.20) & (d_refl < 24.0)
    if not np.any(geom_ok):
        return {
            "valid": out_valid, "d_refl": out_d_refl, "len_ratio": out_len_ratio,
            "tx_dep_ccw": out_tx_dep_ccw, "rx_arr_ccw": out_rx_arr_ccw,
            "cos_inc": out_cos_inc, "unk_frac": out_unk_frac, "n_wall": out_n_wall,
            "seg_conf": out_seg_conf, "edge_clr": out_edge_clr,
        }

    # Pre-rank geometric candidates per site (keep up to top 4 per site before DDA occlusion check -> super fast!)
    pre_score = np.where(geom_ok, sconf * cos_inc / (d_refl * d_refl), -1.0)
    k_pre = min(4, M)
    cand_m_idx = np.argpartition(pre_score, -k_pre, axis=1)[:, -k_pre:]  # [N, k_pre]
    row_idx = np.arange(N)[:, None]
    cand_ok = geom_ok[row_idx, cand_m_idx]

    flat_valid = np.flatnonzero(cand_ok.ravel())
    if len(flat_valid) == 0:
        return {
            "valid": out_valid, "d_refl": out_d_refl, "len_ratio": out_len_ratio,
            "tx_dep_ccw": out_tx_dep_ccw, "rx_arr_ccw": out_rx_arr_ccw,
            "cos_inc": out_cos_inc, "unk_frac": out_unk_frac, "n_wall": out_n_wall,
            "seg_conf": out_seg_conf, "edge_clr": out_edge_clr,
        }

    # Run exact DDA visibility along BOTH legs for the geometrically valid subset!
    site_i = flat_valid // k_pre
    slot_j = flat_valid % k_pre
    seg_m = cand_m_idx[site_i, slot_j]

    # Pull reflection point slightly off the reflecting wall (0.20 m toward the active side) to avoid self-hit
    side = np.where(dist_r[0, seg_m] >= 0.0, 1.0, -1.0)
    q_off = np.stack([
        qx[site_i, seg_m] + 0.22 * side * nx[0, seg_m],
        qy[site_i, seg_m] + 0.22 * side * ny[0, seg_m],
    ], axis=-1)
    p_rx = np.broadcast_to(rx[None, :], (len(flat_valid), 2))
    p_tx = tx_xy[site_i].astype(np.float64)

    _dda = dda_fn if dda_fn is not None else trace_rays_dda_grid
    dda1 = _dda(p_rx, q_off, geo_map[0], geo_map[3], geo_map[2], extent_m=extent_m)
    dda2 = _dda(p_tx, q_off, geo_map[0], geo_map[3], geo_map[2], extent_m=extent_m)

    tot_wall = dda1["n_wall"] + dda2["n_wall"]
    tot_unk_frac = np.clip((dda1["l_unk"] + dda2["l_unk"]) / np.maximum(0.45, d_refl[site_i, seg_m]), 0.0, 1.0)
    final_score = (
        sconf[0, seg_m] * cos_inc[site_i, seg_m] * np.exp(-1.8 * tot_wall) / (d_refl[site_i, seg_m] ** 2)
    )

    # Scatter scores back to [N, k_pre] and pick top 2 valid mirror paths per site
    score_mat = np.full((N, k_pre), -1.0, dtype=np.float64)
    wall_mat = np.zeros((N, k_pre), dtype=np.float32)
    unk_mat = np.zeros((N, k_pre), dtype=np.float32)
    score_mat[site_i, slot_j] = final_score
    wall_mat[site_i, slot_j] = tot_wall
    unk_mat[site_i, slot_j] = tot_unk_frac

    order = np.argsort(score_mat, axis=1)[:, ::-1]
    for rank in range(min(2, k_pre)):
        sl = order[:, rank]
        sc = score_mat[np.arange(N), sl]
        ok = sc > 0.0
        if not np.any(ok):
            continue
        mi = cand_m_idx[np.arange(N), sl]
        # Arrival angle AT RX (direction from RX looking toward reflection point Q)
        rx_arr = np.arctan2(leg1_dy[np.arange(N), mi], leg1_dx[np.arange(N), mi])
        # Departure angle FROM TX (direction from TX looking toward reflection point Q)
        tx_dep = np.arctan2(leg2_dy[np.arange(N), mi], leg2_dx[np.arange(N), mi])

        out_valid[ok, rank] = 1.0
        out_d_refl[ok, rank] = d_refl[ok, mi[ok]].astype(np.float32)
        out_len_ratio[ok, rank] = np.clip(d_direct[ok] / d_refl[ok, mi[ok]], 0.0, 1.0).astype(np.float32)
        out_tx_dep_ccw[ok, rank] = tx_dep[ok].astype(np.float32)
        out_rx_arr_ccw[ok, rank] = rx_arr[ok].astype(np.float32)
        out_cos_inc[ok, rank] = cos_inc[ok, mi[ok]].astype(np.float32)
        out_unk_frac[ok, rank] = unk_mat[ok, sl[ok]]
        out_n_wall[ok, rank] = wall_mat[ok, sl[ok]]
        out_seg_conf[ok, rank] = sconf[0, mi[ok]].astype(np.float32)
        out_edge_clr[ok, rank] = np.clip(edge_clr[ok, mi[ok]] / 1.5, 0.0, 1.0).astype(np.float32)

    return {
        "valid": out_valid,
        "d_refl": out_d_refl,
        "len_ratio": out_len_ratio,
        "tx_dep_ccw": out_tx_dep_ccw,
        "rx_arr_ccw": out_rx_arr_ccw,
        "cos_inc": out_cos_inc,
        "unk_frac": out_unk_frac,
        "n_wall": out_n_wall,
        "seg_conf": out_seg_conf,
        "edge_clr": out_edge_clr,
    }


def extract_multiangle_features_v2(
    geo_feat_map: Optional[np.ndarray],  # [16, 64, 64] or None (when training samples feat_map in PyTorch!)
    geo_map: np.ndarray,                 # [4, 64, 64]
    rx_xy: Tuple[float, float],          # single keyframe (x, y)
    scan_angles_cw: np.ndarray,          # [6] real scan angles CW deg
    angle_mask: np.ndarray,              # [6] float 1.0 if valid else 0.0
    tx_xy: np.ndarray,                   # [N, 2] candidate TX positions (may repeat across phi_s)
    tx_phi_cw: np.ndarray,               # [N] candidate TX orientations CW deg
    extent_m: float = 16.0,
    segments: Optional[np.ndarray] = None,
    prop_graphs: Optional[Tuple[csr_matrix, csr_matrix]] = None,
    site_indices: Optional[np.ndarray] = None,   # Optional [N] index into unique_tx_xy for 8x speedup!
    unique_tx_xy: Optional[np.ndarray] = None,   # Optional [N_xy, 2]
    tx_z_m: float = DEFAULT_TX_Z_M,
    geom: DualAntennaGeometry = DEFAULT_GEOM,
) -> Dict[str, np.ndarray]:
    """Build exact 136-dim V2 multi-angle candidate feature tensor + physics skeleton arrays.

    Feature layout (exact 136 dims = 16 + 16 + 24 + 32 + 48):
      [  0: 16] Relative 3D geometry (with true staggered HT5 heights & elevation!)
      [ 16: 32] Direct-ray DDA (N_wall, L_occ, L_unk, hit/exit, clearance) + geodesic portals
      [ 32: 56] Top-2 explicit 1-bounce mirror reflection paths (2 x 12 dims)
      [ 56: 88] Bilinearly sampled GeometryEncoder embeddings (16 RX + 16 TX; zeros if geo_feat_map is None)
      [ 88:136] 6 scan angles directional features (6 x 8 dims, masked cleanly)

    Also returns exact precomputed physics base linear powers [N, 6] for channels A & B so
    both PyTorch training and NumPy/ONNX deployment share the exact same physics skeleton!
    """
    N = len(tx_xy)
    K = 6
    assert len(scan_angles_cw) == K and len(angle_mask) == K
    G = geo_map.shape[1]
    res = float(extent_m) / float(G)

    # Deduplicate XY sites for 8x faster DDA, Dijkstra, and mirror-path computation!
    if unique_tx_xy is None or site_indices is None:
        unique_tx_xy = tx_xy
        site_indices = np.arange(N, dtype=np.int32)
    N_xy = len(unique_tx_xy)

    if segments is None:
        segments = extract_wall_segments_from_occ(geo_map[0], extent_m=extent_m)

    # 1. Exact 2D DDA on unique XY sites
    p0_u = np.broadcast_to(np.array([[rx_xy[0], rx_xy[1]]], dtype=np.float32), (N_xy, 2))
    dda_u = trace_rays_dda_grid(p0_u, unique_tx_xy, geo_map[0], geo_map[3], geo_map[2], extent_m=extent_m)

    # 2. Propagation geodesic distances + first/last portal angles on unique XY sites
    geod_u = compute_geodesic_portal_fields(rx_xy, unique_tx_xy, geo_map, extent_m=extent_m, graphs=prop_graphs)

    # 3. Top-2 explicit 1-bounce mirror paths on unique XY sites
    mir_u = compute_top2_mirror_paths_xy(rx_xy, unique_tx_xy, segments, geo_map, extent_m=extent_m)

    # Broadcast XY results to all N candidates
    si = site_indices
    dx = tx_xy[:, 0] - rx_xy[0]
    dy = tx_xy[:, 1] - rx_xy[1]
    d_xy = np.hypot(dx, dy)
    dz_a = float(tx_z_m - geom.rf_a_height_m)
    dz_b = float(tx_z_m - geom.rf_b_height_m)
    d_3d_a = np.maximum(0.35, np.hypot(d_xy, dz_a))
    d_3d_b = np.maximum(0.35, np.hypot(d_xy, dz_b))
    # True 3D arrival zenith angles at staggered RF-A & RF-B phase centers (not flat pi/2!)
    theta_a = np.arctan2(np.maximum(0.05, d_xy), dz_a).astype(np.float32)  # zenith from +Z (pi/2 at dz=0)
    theta_b = np.arctan2(np.maximum(0.05, d_xy), dz_b).astype(np.float32)
    theta_tx = (math.pi - theta_a).astype(np.float32)

    # World CCW bearings
    bear_rx_tx_ccw = np.arctan2(dy, dx).astype(np.float32)
    bear_tx_rx_ccw = (((bear_rx_tx_ccw + math.pi) + math.pi) % (2.0 * math.pi)) - math.pi
    tx_phi_ccw = -np.deg2rad(tx_phi_cw).astype(np.float32)
    rel_tx_direct = (((bear_tx_rx_ccw - tx_phi_ccw) + math.pi) % (2.0 * math.pi)) - math.pi

    g_tx_direct_db = ht5_gain_db_numpy(theta_tx, rel_tx_direct).astype(np.float32)
    g_tx_direct_lin = np.power(10.0, g_tx_direct_db / 10.0).astype(np.float32)

    # Clearance at RX and TX
    rx_ix = int(np.clip(math.floor(rx_xy[0] / res), 0, G - 1))
    rx_iy = int(np.clip(math.floor(rx_xy[1] / res), 0, G - 1))
    rx_clear = np.full(N, float(geo_map[2, rx_ix, rx_iy]), dtype=np.float32)
    tx_ix = np.clip(np.floor(tx_xy[:, 0] / res).astype(np.int32), 0, G - 1)
    tx_iy = np.clip(np.floor(tx_xy[:, 1] / res).astype(np.int32), 0, G - 1)
    tx_clear = geo_map[2, tx_ix, tx_iy].astype(np.float32)

    # === GROUP 1: Relative 3D Geometry [N, 16] ===
    g1 = np.stack([
        dx / extent_m,
        dy / extent_m,
        d_3d_a / extent_m,
        np.log10(d_3d_a),
        np.full(N, dz_a, dtype=np.float32),
        np.full(N, dz_b, dtype=np.float32),
        np.sin(bear_rx_tx_ccw),
        np.cos(bear_rx_tx_ccw),
        np.sin(rel_tx_direct),
        np.cos(rel_tx_direct),
        np.sin(tx_phi_ccw),
        np.cos(tx_phi_ccw),
        g_tx_direct_db / 10.0,
        (theta_a - 0.5 * math.pi),
        rx_clear,
        tx_clear,
    ], axis=-1).astype(np.float32)  # [N, 16]

    # === GROUP 2: Direct DDA + Geodesic Portals [N, 16] ===
    n_wall = dda_u["n_wall"][si]
    l_occ = dda_u["l_occ"][si]
    l_unk = dda_u["l_unk"][si]
    unk_frac = dda_u["unk_frac"][si]
    fp_rel = geod_u["first_portal_ccw"][si] - bear_rx_tx_ccw
    lp_rel = geod_u["last_portal_ccw"][si] - tx_phi_ccw

    g2 = np.stack([
        np.minimum(4.0, n_wall) / 4.0,
        np.clip(l_occ / 2.0, 0.0, 1.0),
        np.clip(l_unk / extent_m, 0.0, 1.0),
        unk_frac,
        dda_u["first_hit_frac"][si],
        dda_u["last_exit_frac"][si],
        dda_u["mean_clear"][si],
        dda_u["min_clear"][si],
        dda_u["has_hit"][si].astype(np.float32),
        geod_u["log_geo_ratio"][si] / 2.5,
        geod_u["reach_geo"][si],
        geod_u["log_opt_ratio"][si] / 2.5,
        geod_u["reach_opt"][si],
        np.sin(fp_rel),
        np.cos(fp_rel),
        np.cos(lp_rel),
    ], axis=-1).astype(np.float32)  # [N, 16]

    # === GROUP 3: Top-2 Explicit 1-Bounce Mirror Paths [N, 24] ===
    m_valid = mir_u["valid"][si]          # [N, 2]
    m_drefl = mir_u["d_refl"][si]         # [N, 2]
    m_lratio = mir_u["len_ratio"][si]     # [N, 2]
    m_tx_dep = mir_u["tx_dep_ccw"][si]    # [N, 2]
    m_rx_arr = mir_u["rx_arr_ccw"][si]    # [N, 2]
    m_cosinc = mir_u["cos_inc"][si]       # [N, 2]
    m_unk = mir_u["unk_frac"][si]         # [N, 2]
    m_nwall = mir_u["n_wall"][si]         # [N, 2]
    m_sconf = mir_u["seg_conf"][si]       # [N, 2]
    m_eclr = mir_u["edge_clr"][si]        # [N, 2]

    m_tx_rel = (((m_tx_dep - tx_phi_ccw[:, None]) + math.pi) % (2.0 * math.pi)) - math.pi
    th_m = np.arctan2(np.maximum(0.2, m_drefl), abs(dz_a)).astype(np.float32)
    g_tx_m_db = ht5_gain_db_numpy(th_m, m_tx_rel).astype(np.float32) * m_valid
    g_tx_m_lin = np.power(10.0, g_tx_m_db / 10.0).astype(np.float32) * m_valid

    g3_list = []
    for r in range(2):
        vr = m_valid[:, r]
        g3_list.append(np.stack([
            vr,
            m_lratio[:, r] * vr,
            np.sin(m_tx_rel[:, r]) * vr,
            np.cos(m_tx_rel[:, r]) * vr,
            np.sin(m_rx_arr[:, r]) * vr,
            np.cos(m_rx_arr[:, r]) * vr,
            m_cosinc[:, r] * vr,
            m_unk[:, r] * vr,
            np.minimum(3.0, m_nwall[:, r]) / 3.0 * vr,
            m_sconf[:, r] * vr,
            m_eclr[:, r] * vr,
            (g_tx_m_db[:, r] / 10.0) * vr,
        ], axis=-1).astype(np.float32))
    g3 = np.concatenate(g3_list, axis=-1)  # [N, 24]

    # === GROUP 4: GeometryEncoder Bilinear Map Embeddings [N, 32] ===
    if geo_feat_map is not None:
        rx_emb_1 = bilinear_sample_map_numpy(geo_feat_map, np.array([[rx_xy[0], rx_xy[1]]], dtype=np.float32), extent_m=extent_m)
        rx_emb = np.broadcast_to(rx_emb_1, (N, 16)).astype(np.float32)
        tx_emb = bilinear_sample_map_numpy(geo_feat_map, tx_xy, extent_m=extent_m)
        g4 = np.concatenate([rx_emb, tx_emb], axis=-1)
    else:
        g4 = np.zeros((N, 32), dtype=np.float32)

    # === GROUP 5: 6 Scan Angles Directional Features [N, 48] + Physics Power Bases ===
    # Notice RX arrival angles & RX antenna gains depend ONLY on unique_tx_xy (N_xy = 192, NOT N = 1536)!
    # Computing RX gains on unique_tx_xy and broadcasting via `si` gives an instant ~6x speedup!
    p0_base_a = np.zeros((N, K), dtype=np.float32)
    p0_base_b = np.zeros((N, K), dtype=np.float32)
    p1_base_a = np.zeros((N, K), dtype=np.float32)
    p1_base_b = np.zeros((N, K), dtype=np.float32)
    p2_base_a = np.zeros((N, K), dtype=np.float32)
    p2_base_b = np.zeros((N, K), dtype=np.float32)

    g5_parts = []
    vis_m1_u = mir_u["valid"][:, 0] * np.exp(-2.0 * mir_u["n_wall"][:, 0])
    vis_m2_u = mir_u["valid"][:, 1] * np.exp(-2.0 * mir_u["n_wall"][:, 1])
    m_drefl_u = mir_u["d_refl"]
    m_rx_arr_u = mir_u["rx_arr_ccw"]
    m_valid_u = mir_u["valid"]
    th_m_u = np.arctan2(np.maximum(0.2, m_drefl_u), abs(dz_a)).astype(np.float32)
    inv_m1_d2_u = vis_m1_u / (m_drefl_u[:, 0] ** 2)
    inv_m2_d2_u = vis_m2_u / (m_drefl_u[:, 1] ** 2)

    for k in range(K):
        mk = float(angle_mask[k])
        ang_cw = float(scan_angles_cw[k])
        pos_a, yaw_a_ccw, pos_b, yaw_b_ccw = compute_dual_rx_poses(rx_xy[0], rx_xy[1], ang_cw, geom)
        dxa_u = unique_tx_xy[:, 0] - float(pos_a[0])
        dya_u = unique_tx_xy[:, 1] - float(pos_a[1])
        dxb_u = unique_tx_xy[:, 0] - float(pos_b[0])
        dyb_u = unique_tx_xy[:, 1] - float(pos_b[1])
        da_3d_u = np.maximum(0.30, np.sqrt(dxa_u * dxa_u + dya_u * dya_u + dz_a * dz_a))
        db_3d_u = np.maximum(0.30, np.sqrt(dxb_u * dxb_u + dyb_u * dyb_u + dz_b * dz_b))
        tha_u = np.arctan2(np.maximum(0.05, np.hypot(dxa_u, dya_u)), dz_a).astype(np.float32)
        thb_u = np.arctan2(np.maximum(0.05, np.hypot(dxb_u, dyb_u)), dz_b).astype(np.float32)

        rel_a_0_u = (((np.arctan2(dya_u, dxa_u) - yaw_a_ccw) + math.pi) % (2.0 * math.pi)) - math.pi
        rel_b_0_u = (((np.arctan2(dyb_u, dxb_u) - yaw_b_ccw) + math.pi) % (2.0 * math.pi)) - math.pi

        grxa_0_u = ht5_gain_db_numpy(tha_u, rel_a_0_u).astype(np.float32)
        grxb_0_u = ht5_gain_db_numpy(thb_u, rel_b_0_u).astype(np.float32)

        rel_a_m1_u = (((m_rx_arr_u[:, 0] - yaw_a_ccw) + math.pi) % (2.0 * math.pi)) - math.pi
        rel_b_m1_u = (((m_rx_arr_u[:, 0] - yaw_b_ccw) + math.pi) % (2.0 * math.pi)) - math.pi
        rel_a_m2_u = (((m_rx_arr_u[:, 1] - yaw_a_ccw) + math.pi) % (2.0 * math.pi)) - math.pi
        rel_b_m2_u = (((m_rx_arr_u[:, 1] - yaw_b_ccw) + math.pi) % (2.0 * math.pi)) - math.pi

        grxa_m1_u = ht5_gain_db_numpy(th_m_u[:, 0], rel_a_m1_u).astype(np.float32) * m_valid_u[:, 0]
        grxb_m1_u = ht5_gain_db_numpy(th_m_u[:, 0], rel_b_m1_u).astype(np.float32) * m_valid_u[:, 0]
        grxa_m2_u = ht5_gain_db_numpy(th_m_u[:, 1], rel_a_m2_u).astype(np.float32) * m_valid_u[:, 1]
        grxb_m2_u = ht5_gain_db_numpy(th_m_u[:, 1], rel_b_m2_u).astype(np.float32) * m_valid_u[:, 1]

        rx0a_fac = (np.power(10.0, grxa_0_u / 10.0) / (da_3d_u * da_3d_u))[si]
        rx0b_fac = (np.power(10.0, grxb_0_u / 10.0) / (db_3d_u * db_3d_u))[si]
        rx1a_fac = (inv_m1_d2_u * np.power(10.0, grxa_m1_u / 10.0))[si]
        rx1b_fac = (inv_m1_d2_u * np.power(10.0, grxb_m1_u / 10.0))[si]
        rx2a_fac = (inv_m2_d2_u * np.power(10.0, grxa_m2_u / 10.0))[si]
        rx2b_fac = (inv_m2_d2_u * np.power(10.0, grxb_m2_u / 10.0))[si]

        p0_base_a[:, k] = g_tx_direct_lin * rx0a_fac
        p0_base_b[:, k] = g_tx_direct_lin * rx0b_fac
        p1_base_a[:, k] = g_tx_m_lin[:, 0] * rx1a_fac
        p1_base_b[:, k] = g_tx_m_lin[:, 0] * rx1b_fac
        p2_base_a[:, k] = g_tx_m_lin[:, 1] * rx2a_fac
        p2_base_b[:, k] = g_tx_m_lin[:, 1] * rx2b_fac

        g5_u = np.stack([
            np.full(N_xy, mk, dtype=np.float32),
            np.sin(rel_a_0_u) * mk,
            np.cos(rel_a_0_u) * mk,
            (grxa_0_u / 10.0) * mk,
            (grxb_0_u / 10.0) * mk,
            (grxa_m1_u / 10.0) * mk,
            (grxa_m2_u / 10.0) * mk,
            (grxb_m1_u / 10.0) * mk,
        ], axis=-1).astype(np.float32)  # [N_xy, 8]
        g5_parts.append(g5_u[si])

    g5 = np.concatenate(g5_parts, axis=-1)  # [N, 48]
    cand_feat = np.concatenate([g1, g2, g3, g4, g5], axis=-1).astype(np.float32)
    assert cand_feat.shape == (N, 136), f"Expected (N, 136), got {cand_feat.shape}"

    return {
        "cand_feat": cand_feat,         # [N, 136]
        "p0_base_a": p0_base_a,         # [N, 6]
        "p0_base_b": p0_base_b,         # [N, 6]
        "p1_base_a": p1_base_a,         # [N, 6]
        "p1_base_b": p1_base_b,         # [N, 6]
        "p2_base_a": p2_base_a,         # [N, 6]
        "p2_base_b": p2_base_b,         # [N, 6]
        "n_wall": n_wall.astype(np.float32),  # [N]
    }


def combine_physics_skeleton_numpy(
    raw_out: np.ndarray,  # [N, 51] from observation_model_v2.onnx
    phys: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Combine static 51-dim ONNX output with explicit physics power-sum skeleton (NumPy FP32).

    Output layout of `raw_out [N, 51]`:
      [ 0:12] residual_mu (6 angles x 2 channels: [0:6]=RF-A, [6:12]=RF-B)
      [12:24] raw_log_scale -> bounded log_sigma in [0.59, 2.89] (sigma in [1.8, 18.0] dB)
      [24:48] mode_logits [N, 6, 4]
      [48:51] path_params [raw_trans, raw_refl1, raw_refl2]
    """
    res_a = raw_out[:, 0:6]
    res_b = raw_out[:, 6:12]
    # Bound sigma in [1.8, 18.0] dB identically to PyTorch
    lsig_a = 0.59 + 2.30 / (1.0 + np.exp(-np.clip(raw_out[:, 12:18], -20.0, 20.0)))
    lsig_b = 0.59 + 2.30 / (1.0 + np.exp(-np.clip(raw_out[:, 18:24], -20.0, 20.0)))
    sig_a = np.exp(lsig_a).astype(np.float32)
    sig_b = np.exp(lsig_b).astype(np.float32)

    mlog = raw_out[:, 24:48].reshape(-1, 6, 4)

    # Path parameters: softplus(raw_trans + 1.8) -> ~2.0 nepers/wall (~8.7 dB/wall) at init!
    raw_tr = np.clip(raw_out[:, 48] + 1.8, -15.0, 15.0)
    atten_per_wall = np.log1p(np.exp(raw_tr))  # softplus > 0
    atten_factor = np.exp(-np.minimum(4.0, phys["n_wall"]) * atten_per_wall)[:, None]  # [N, 1]

    rho1 = (1.0 / (1.0 + np.exp(-np.clip(raw_out[:, 49] - 1.0, -15.0, 15.0))))[:, None]  # ~0.27 at init
    rho2 = (1.0 / (1.0 + np.exp(-np.clip(raw_out[:, 50] - 1.5, -15.0, 15.0))))[:, None]  # ~0.18 at init

    tot_a = np.maximum(1e-12, phys["p0_base_a"] * atten_factor + rho1 * phys["p1_base_a"] + rho2 * phys["p2_base_a"])
    tot_b = np.maximum(1e-12, phys["p0_base_b"] * atten_factor + rho1 * phys["p1_base_b"] + rho2 * phys["p2_base_b"])

    mu_phys_a = FSPL_1M_3GHZ_DB + 10.0 * np.log10(tot_a)
    mu_phys_b = FSPL_1M_3GHZ_DB + 10.0 * np.log10(tot_b)

    mu_a = (mu_phys_a + res_a).astype(np.float32)
    mu_b = (mu_phys_b + res_b).astype(np.float32)
    return mu_a, mu_b, sig_a, sig_b, mlog.astype(np.float32)
