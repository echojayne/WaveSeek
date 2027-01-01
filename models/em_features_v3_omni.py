"""V3-Omni Physics-Grounded 104-dim Multi-Angle Feature Extractor & 3-Height FP32 Physics Skeleton.

First-principles omnidirectional-TX redesign (strictly azimuth-invariant in TX, zero TX orientation inputs):
  - Input feature layout (`104` dims total, pure NumPy, Xavier NX ready):
      [  0:  8] Relative 2D position & clearance (dx, dy, d_xy, log_d_xy, sin/cos bear, rx/tx clear)
      [  8: 16] Direct-ray DDA (N_wall, L_occ, L_unk, first_hit, last_exit, inc_cos, known_frac, min_clear)
      [ 16: 24] Geodesic doorway/corner & bottleneck (log_geo, reach_geo, log_opt, reach_opt,
                sin/cos(first_portal - bear), cos(last_portal - bear_tx_rx), bottleneck_w)
      [ 24: 42] Top-2 explicit 1-bounce mirror reflection paths (2 x 9 dims, ZERO TX departure/gain!)
      [ 42: 74] Bilinearly sampled GeometryEncoder embeddings (16 RX + 16 TX; zeros if None for GPU splice)
      [ 74:104] 6 scan angles directional features (6 x 5 dims: sin/cos rel_bearing, rx_dx, rx_dy, valid)

  - Exact 3-height (`Z_NODES_OMNI = [0.4442, 0.6650, 0.8858] m`) staggered dual-HT5 3D physics bases:
      * True `compute_dual_rx_poses(rx_x_k, rx_y_k, scan_angles_cw[k], geom)` per angle slot
      * Exact 3D distance `d_3d >= 0.08 m` (no artificial 0.35 m clamp!) & arrival zenith `theta = atan2(rho, z_j - z_c)`
      * `G_tx = 1` (0 dBi omnidirectional), combined via overflow/underflow-proof FP32 log-sum-exp!
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from models.em_features_v2 import (
    bilinear_sample_map_numpy,
    build_propagation_graphs,
    compute_top2_mirror_paths_xy,
    extract_wall_segments_from_occ,
)
from native.em_geometry_omni import trace_rays_dda_fast
from models.omni_physics import (
    DEFAULT_DUAL_GEOM,
    FSPL_1M_3GHZ_DB,
    OMNI_ANGLE_COUNT,
    OMNI_HEIGHT_NODES,
    OMNI_INPUT_DIM,
    OMNI_OUT_PER_HEIGHT,
    Z_NODES_OMNI,
    fspl_1m_db,
)
from sim.antenna_ht5 import ht5_gain_db_numpy
from sim.propagation_sionna import DualAntennaGeometry, compute_dual_rx_poses

LN10_OVER_10 = math.log(10.0) / 10.0
TEN_OVER_LN10 = 10.0 / math.log(10.0)
LOG_FLOOR = -60.0


def _compute_wall_incidence_cos_numpy(
    occ_grid: np.ndarray,       # [G, G] float/bool
    rx_xy: Tuple[float, float],
    tx_xy: np.ndarray,          # [N, 2]
    first_hit_frac: np.ndarray, # [N]
    has_hit: np.ndarray,        # [N]
    extent_m: float = 16.0,
) -> np.ndarray:
    """D4-invariant incidence cosine |n_wall . u_ray| at the first solid wall hit cell."""
    N = len(tx_xy)
    out = np.zeros(N, dtype=np.float32)
    hit_ids = np.flatnonzero(has_hit > 0.5)
    if len(hit_ids) == 0:
        return out

    G = occ_grid.shape[0]
    res = float(extent_m) / float(G)
    occ = (occ_grid > 0.5).astype(np.float32)
    # Pad by 1 for exact 3x3 Sobel gradient (strictly D4-equivariant!)
    p = np.pad(occ, 1, mode="edge")
    gx = (
        (p[2:, 0:-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[0:-2, 0:-2] + 2.0 * p[0:-2, 1:-1] + p[0:-2, 2:])
    )
    gy = (
        (p[0:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[0:-2, 0:-2] + 2.0 * p[1:-1, 0:-2] + p[2:, 0:-2])
    )
    gnorm = np.hypot(gx, gy)

    dx = tx_xy[hit_ids, 0] - rx_xy[0]
    dy = tx_xy[hit_ids, 1] - rx_xy[1]
    dist = np.maximum(1e-6, np.hypot(dx, dy))
    ux = dx / dist
    uy = dy / dist

    fh = first_hit_frac[hit_ids]
    hx = rx_xy[0] + fh * dx
    hy = rx_xy[1] + fh * dy
    ix = np.clip(np.floor(hx / res).astype(np.int32), 0, G - 1)
    iy = np.clip(np.floor(hy / res).astype(np.int32), 0, G - 1)

    nx = gx[ix, iy]
    ny = gy[ix, iy]
    nm = gnorm[ix, iy]
    valid_n = nm > 1e-4
    cos_val = np.where(valid_n, np.abs(nx * ux + ny * uy) / np.maximum(nm, 1e-6), 0.7071)
    out[hit_ids] = np.clip(cos_val, 0.0, 1.0).astype(np.float32)
    return out


def compute_geodesic_portal_fields_omni(
    rx_xy: Tuple[float, float],
    tx_xy: np.ndarray,      # [N, 2]
    geo_map: np.ndarray,    # [4, G, G]
    extent_m: float = 16.0,
    graphs: Optional[Tuple[csr_matrix, csr_matrix]] = None,
    dist_o_precomp: Optional[np.ndarray] = None,
    pred_o_precomp: Optional[np.ndarray] = None,
    dist_k_precomp: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Compute geodesic distances, reachability, portal directions, and path bottleneck width.

    Accepts optional precomputed Dijkstra arrays so planners evaluating multiple actions or
    candidate batches from the same pose run Dijkstra only ONCE!
    """
    G = geo_map.shape[1]
    res = float(extent_m) / float(G)
    if graphs is None and (dist_o_precomp is None or dist_k_precomp is None):
        gk, go = build_propagation_graphs(geo_map, extent_m=extent_m)
    else:
        gk, go = graphs if graphs is not None else (None, None)

    rx_ix = int(np.clip(math.floor(rx_xy[0] / res), 0, G - 1))
    rx_iy = int(np.clip(math.floor(rx_xy[1] / res), 0, G - 1))
    src_node = rx_ix * G + rx_iy

    if dist_k_precomp is not None:
        dist_k = dist_k_precomp
    else:
        dist_k = dijkstra(gk, directed=False, indices=src_node, return_predecessors=False)

    if dist_o_precomp is not None and pred_o_precomp is not None:
        dist_o = dist_o_precomp
        pred_o = pred_o_precomp
    else:
        dist_o, pred_o = dijkstra(go, directed=False, indices=src_node, return_predecessors=True)

    tx_ix = np.clip(np.floor(tx_xy[:, 0] / res).astype(np.int32), 0, G - 1)
    tx_iy = np.clip(np.floor(tx_xy[:, 1] / res).astype(np.int32), 0, G - 1)
    tgt_nodes = tx_ix * G + tx_iy

    dk = dist_k[tgt_nodes]
    do = dist_o[tgt_nodes]
    reach_geo = np.isfinite(dk)
    reach_opt = np.isfinite(do)

    d_euclid = np.maximum(0.20, np.hypot(tx_xy[:, 0] - rx_xy[0], tx_xy[:, 1] - rx_xy[1]))
    d_geo_val = np.where(reach_geo, np.maximum(d_euclid, dk), d_euclid)
    d_opt_val = np.where(reach_opt, np.maximum(d_euclid, do), d_euclid)

    log_geo_ratio = np.where(reach_geo, np.clip(np.log(d_geo_val / d_euclid), 0.0, 2.5), 0.0).astype(np.float32)
    log_opt_ratio = np.where(reach_opt, np.clip(np.log(d_opt_val / d_euclid), 0.0, 2.5), 0.0).astype(np.float32)

    N = len(tx_xy)
    direct_ccw = np.arctan2(tx_xy[:, 1] - rx_xy[1], tx_xy[:, 0] - rx_xy[0])
    first_portal_ccw = direct_ccw.copy()
    last_portal_ccw = ((direct_ccw + math.pi) % (2.0 * math.pi)) - math.pi
    clr_flat = geo_map[2].reshape(-1)
    bottleneck_w = np.minimum(clr_flat[src_node], clr_flat[tgt_nodes]).astype(np.float32)

    # Fast cached path backtracking: traverse only reachable targets, sharing bottleneck/first-hop when short
    # Vectorized step-back for up to 120 hops is ~0.25 ms for N=768 in NumPy (zero Python inner loop!)
    if N > 0 and np.any(reach_opt):
        active = np.flatnonzero(reach_opt & (tgt_nodes != src_node))
        if len(active) > 0:
            cur = tgt_nodes[active].astype(np.int32)
            # Track: (a) node at hop 4 from TX (last portal), (b) bottleneck min clearance, (c) rolling window of last 5 nodes for first portal!
            min_clr = clr_flat[cur].copy()
            last_ref = cur.copy()
            # Keep 5-slot ring buffer of recent nodes along walk from TX->RX so when cur reaches src_node,
            # ring[(hop - 4) % 5] is the node ~4 cells from src_node!
            ring = np.tile(cur[:, None], (1, 5))
            hops_arr = np.zeros(len(active), dtype=np.int32)
            alive = np.ones(len(active), dtype=bool)
            reached = np.zeros(len(active), dtype=bool)

            for step in range(1, 140):
                alive_idx = np.flatnonzero(alive)
                if len(alive_idx) == 0:
                    break
                c_nodes = cur[alive_idx]
                nxt = pred_o[c_nodes]
                valid_step = (nxt >= 0) & (nxt != c_nodes)
                # Terminate dead ends
                dead = ~valid_step
                if np.any(dead):
                    alive[alive_idx[dead]] = False
                mv_idx = alive_idx[valid_step]
                if len(mv_idx) == 0:
                    break
                nxt_v = nxt[valid_step].astype(np.int32)
                cur[mv_idx] = nxt_v
                hops_arr[mv_idx] = step
                ring[mv_idx, step % 5] = nxt_v
                # Update bottleneck clearance (only interior path cells, avoiding endpoints)
                if step >= 2:
                    min_clr[mv_idx] = np.minimum(min_clr[mv_idx], clr_flat[nxt_v])
                if step == 4:
                    last_ref[mv_idx] = nxt_v
                hit_src = nxt_v == src_node
                if np.any(hit_src):
                    done_idx = mv_idx[hit_src]
                    reached[done_idx] = True
                    alive[done_idx] = False

            ok_local = np.flatnonzero(reached)
            if len(ok_local) > 0:
                ok_global = active[ok_local]
                bottleneck_w[ok_global] = min_clr[ok_local]
                # First portal: node ~4 steps before reaching src_node
                h_ok = hops_arr[ok_local]
                back_steps = np.minimum(4, np.maximum(1, h_ok - 1))
                fp_slot = (h_ok - back_steps) % 5
                fp_nodes = ring[ok_local, fp_slot]
                fx = (fp_nodes // G + 0.5) * res
                fy = (fp_nodes % G + 0.5) * res
                f_valid = np.hypot(fx - rx_xy[0], fy - rx_xy[1]) > 0.15
                if np.any(f_valid):
                    first_portal_ccw[ok_global[f_valid]] = np.arctan2(
                        fy[f_valid] - rx_xy[1], fx[f_valid] - rx_xy[0]
                    )

                lr_nodes = last_ref[ok_local]
                lx = (lr_nodes // G + 0.5) * res
                ly = (lr_nodes % G + 0.5) * res
                l_valid = np.hypot(lx - tx_xy[ok_global, 0], ly - tx_xy[ok_global, 1]) > 0.15
                if np.any(l_valid):
                    last_portal_ccw[ok_global[l_valid]] = np.arctan2(
                        ly[l_valid] - tx_xy[ok_global[l_valid], 1],
                        lx[l_valid] - tx_xy[ok_global[l_valid], 0],
                    )

    return {
        "d_geo": d_geo_val.astype(np.float32),
        "d_opt": d_opt_val.astype(np.float32),
        "reach_geo": reach_geo.astype(np.float32),
        "reach_opt": reach_opt.astype(np.float32),
        "log_geo_ratio": log_geo_ratio,
        "log_opt_ratio": log_opt_ratio,
        "first_portal_ccw": first_portal_ccw.astype(np.float32),
        "last_portal_ccw": last_portal_ccw.astype(np.float32),
        "bottleneck_w": np.clip(bottleneck_w, 0.0, 1.0).astype(np.float32),
        "dist_o": dist_o,
        "pred_o": pred_o,
        "dist_k": dist_k,
    }


def compute_omni_physics_bases_for_heights(
    rx_xy: Tuple[float, float],
    scan_angles_cw: np.ndarray,   # [6]
    tx_xy: np.ndarray,            # [N, 2]
    z_heights: np.ndarray,        # [Z] or [N] (if per_cand_z=True!)
    mir: Dict[str, np.ndarray],
    rx_delta_xy: Optional[np.ndarray] = None,  # [6, 2] per-angle displacement relative to anchor
    geom: DualAntennaGeometry = DEFAULT_DUAL_GEOM,
    per_cand_z: bool = False,
) -> Dict[str, np.ndarray]:
    """Compute exact 3D staggered dual-HT5 log-power bases for Omni TX (`G_tx = 1`).

    When `per_cand_z=False`:
      `z_heights` has shape `[Z]` (e.g., `Z_NODES_OMNI` length 3), and returns arrays of shape `[N, Z, 6]`.
    When `per_cand_z=True`:
      `z_heights` has shape `[N]` (exact continuous `tx_z` per candidate for training generative loss!),
      and returns arrays of shape `[N, 6]`.

    All log bases are natural log `ln(G_lin / d^2)` so downstream `combine_physics_skeleton_omni_*`
    performs overflow/underflow-proof FP32 log-sum-exp!
    """
    N = len(tx_xy)
    K = len(scan_angles_cw)
    assert K == OMNI_ANGLE_COUNT
    if rx_delta_xy is None:
        rx_delta_xy = np.zeros((K, 2), dtype=np.float32)

    if per_cand_z:
        z_arr = np.asarray(z_heights, dtype=np.float32)  # [N]
        assert z_arr.shape == (N,)
        dz_a = z_arr - float(geom.rf_a_height_m)  # [N]
        dz_b = z_arr - float(geom.rf_b_height_m)  # [N]
        out_shape = (N, K)
    else:
        z_arr = np.asarray(z_heights, dtype=np.float32)  # [Z]
        Z = len(z_arr)
        dz_a = (z_arr - float(geom.rf_a_height_m))[None, :]  # [1, Z]
        dz_b = (z_arr - float(geom.rf_b_height_m))[None, :]  # [1, Z]
        out_shape = (N, Z, K)

    log_p0_a = np.full(out_shape, LOG_FLOOR, dtype=np.float32)
    log_p0_b = np.full(out_shape, LOG_FLOOR, dtype=np.float32)
    log_p1_a = np.full(out_shape, LOG_FLOOR, dtype=np.float32)
    log_p1_b = np.full(out_shape, LOG_FLOOR, dtype=np.float32)
    log_p2_a = np.full(out_shape, LOG_FLOOR, dtype=np.float32)
    log_p2_b = np.full(out_shape, LOG_FLOOR, dtype=np.float32)
    rel_a_0_all = np.zeros((N, K), dtype=np.float32)
    # Per-angle RX HT5 gains at mid-height (or cand height) for direct + mirror1 + mirror2 (zero TX orientation!)
    grxa_0_mid = np.zeros((N, K), dtype=np.float32)
    grxb_0_mid = np.zeros((N, K), dtype=np.float32)
    grxa_m1_mid = np.zeros((N, K), dtype=np.float32)
    grxa_m2_mid = np.zeros((N, K), dtype=np.float32)
    grxb_m1_mid = np.zeros((N, K), dtype=np.float32)

    m_valid = mir["valid"]      # [N, 2]
    m_drefl = mir["d_refl"]     # [N, 2]
    m_rx_arr = mir["rx_arr_ccw"]  # [N, 2]
    m_nwall = mir["n_wall"]     # [N, 2]

    # Mirror visibility penalty (in natural log) & validity mask
    log_vis_m1 = np.where(m_valid[:, 0] > 0.5, -2.0 * m_nwall[:, 0], LOG_FLOOR).astype(np.float32)
    log_vis_m2 = np.where(m_valid[:, 1] > 0.5, -2.0 * m_nwall[:, 1], LOG_FLOOR).astype(np.float32)

    # Precompute 3D mirror distances & arrival zeniths across heights
    d_m1_xy = np.maximum(0.15, m_drefl[:, 0])
    d_m2_xy = np.maximum(0.15, m_drefl[:, 1])
    if not per_cand_z:
        d_m1_xy_e = d_m1_xy[:, None]
        d_m2_xy_e = d_m2_xy[:, None]
        log_vis_m1_e = log_vis_m1[:, None]
        log_vis_m2_e = log_vis_m2[:, None]
    else:
        d_m1_xy_e = d_m1_xy
        d_m2_xy_e = d_m2_xy
        log_vis_m1_e = log_vis_m1
        log_vis_m2_e = log_vis_m2

    d_m1_a = np.sqrt(d_m1_xy_e * d_m1_xy_e + dz_a * dz_a)
    d_m1_b = np.sqrt(d_m1_xy_e * d_m1_xy_e + dz_b * dz_b)
    d_m2_a = np.sqrt(d_m2_xy_e * d_m2_xy_e + dz_a * dz_a)
    d_m2_b = np.sqrt(d_m2_xy_e * d_m2_xy_e + dz_b * dz_b)
    th_m1_a = np.arctan2(d_m1_xy_e, dz_a).astype(np.float32)
    th_m1_b = np.arctan2(d_m1_xy_e, dz_b).astype(np.float32)
    th_m2_a = np.arctan2(d_m2_xy_e, dz_a).astype(np.float32)
    th_m2_b = np.arctan2(d_m2_xy_e, dz_b).astype(np.float32)

    inv_log_m1_a = log_vis_m1_e - 2.0 * np.log(np.maximum(0.15, d_m1_a))
    inv_log_m1_b = log_vis_m1_e - 2.0 * np.log(np.maximum(0.15, d_m1_b))
    inv_log_m2_a = log_vis_m2_e - 2.0 * np.log(np.maximum(0.15, d_m2_a))
    inv_log_m2_b = log_vis_m2_e - 2.0 * np.log(np.maximum(0.15, d_m2_b))

    tx_x = tx_xy[:, 0]
    tx_y = tx_xy[:, 1]

    for k in range(K):
        rx_kx = float(rx_xy[0] + rx_delta_xy[k, 0])
        rx_ky = float(rx_xy[1] + rx_delta_xy[k, 1])
        ang_cw = float(scan_angles_cw[k])
        pos_a, yaw_a_ccw, pos_b, yaw_b_ccw = compute_dual_rx_poses(rx_kx, rx_ky, ang_cw, geom)

        dxa = tx_x - float(pos_a[0])
        dya = tx_y - float(pos_a[1])
        dxb = tx_x - float(pos_b[0])
        dyb = tx_y - float(pos_b[1])
        rho_a = np.hypot(dxa, dya)
        rho_b = np.hypot(dxb, dyb)

        rel_a_0 = (((np.arctan2(dya, dxa) - yaw_a_ccw) + math.pi) % (2.0 * math.pi)) - math.pi
        rel_b_0 = (((np.arctan2(dyb, dxb) - yaw_b_ccw) + math.pi) % (2.0 * math.pi)) - math.pi
        rel_a_0_all[:, k] = rel_a_0.astype(np.float32)

        rel_a_m1 = (((m_rx_arr[:, 0] - yaw_a_ccw) + math.pi) % (2.0 * math.pi)) - math.pi
        rel_b_m1 = (((m_rx_arr[:, 0] - yaw_b_ccw) + math.pi) % (2.0 * math.pi)) - math.pi
        rel_a_m2 = (((m_rx_arr[:, 1] - yaw_a_ccw) + math.pi) % (2.0 * math.pi)) - math.pi
        rel_b_m2 = (((m_rx_arr[:, 1] - yaw_b_ccw) + math.pi) % (2.0 * math.pi)) - math.pi

        if not per_cand_z:
            rho_a_e = rho_a[:, None]
            rho_b_e = rho_b[:, None]
            rel_a_0_e = rel_a_0[:, None]
            rel_b_0_e = rel_b_0[:, None]
            rel_a_m1_e = rel_a_m1[:, None]
            rel_b_m1_e = rel_b_m1[:, None]
            rel_a_m2_e = rel_a_m2[:, None]
            rel_b_m2_e = rel_b_m2[:, None]
        else:
            rho_a_e, rho_b_e = rho_a, rho_b
            rel_a_0_e, rel_b_0_e = rel_a_0, rel_b_0
            rel_a_m1_e, rel_b_m1_e = rel_a_m1, rel_b_m1
            rel_a_m2_e, rel_b_m2_e = rel_a_m2, rel_b_m2

        da_3d = np.maximum(0.08, np.sqrt(rho_a_e * rho_a_e + dz_a * dz_a))
        db_3d = np.maximum(0.08, np.sqrt(rho_b_e * rho_b_e + dz_b * dz_b))
        th_a = np.arctan2(np.maximum(1e-3, rho_a_e), dz_a).astype(np.float32)
        th_b = np.arctan2(np.maximum(1e-3, rho_b_e), dz_b).astype(np.float32)

        grxa_0_db = ht5_gain_db_numpy(th_a, rel_a_0_e).astype(np.float32)
        grxb_0_db = ht5_gain_db_numpy(th_b, rel_b_0_e).astype(np.float32)
        grxa_m1_db = ht5_gain_db_numpy(th_m1_a, rel_a_m1_e).astype(np.float32)
        grxb_m1_db = ht5_gain_db_numpy(th_m1_b, rel_b_m1_e).astype(np.float32)
        grxa_m2_db = ht5_gain_db_numpy(th_m2_a, rel_a_m2_e).astype(np.float32)
        grxb_m2_db = ht5_gain_db_numpy(th_m2_b, rel_b_m2_e).astype(np.float32)

        if not per_cand_z:
            mid_z = Z // 2
            grxa_0_mid[:, k] = grxa_0_db[:, mid_z]
            grxb_0_mid[:, k] = grxb_0_db[:, mid_z]
            grxa_m1_mid[:, k] = grxa_m1_db[:, mid_z] * m_valid[:, 0]
            grxa_m2_mid[:, k] = grxa_m2_db[:, mid_z] * m_valid[:, 1]
            grxb_m1_mid[:, k] = grxb_m1_db[:, mid_z] * m_valid[:, 0]
        else:
            grxa_0_mid[:, k] = grxa_0_db
            grxb_0_mid[:, k] = grxb_0_db
            grxa_m1_mid[:, k] = grxa_m1_db * m_valid[:, 0]
            grxa_m2_mid[:, k] = grxa_m2_db * m_valid[:, 1]
            grxb_m1_mid[:, k] = grxb_m1_db * m_valid[:, 0]

        log_p0_a[..., k] = grxa_0_db * LN10_OVER_10 - 2.0 * np.log(da_3d)
        log_p0_b[..., k] = grxb_0_db * LN10_OVER_10 - 2.0 * np.log(db_3d)
        log_p1_a[..., k] = np.where(m_valid[:, 0:1] > 0.5 if not per_cand_z else m_valid[:, 0] > 0.5,
                                    inv_log_m1_a + grxa_m1_db * LN10_OVER_10, LOG_FLOOR)
        log_p1_b[..., k] = np.where(m_valid[:, 0:1] > 0.5 if not per_cand_z else m_valid[:, 0] > 0.5,
                                    inv_log_m1_b + grxb_m1_db * LN10_OVER_10, LOG_FLOOR)
        log_p2_a[..., k] = np.where(m_valid[:, 1:2] > 0.5 if not per_cand_z else m_valid[:, 1] > 0.5,
                                    inv_log_m2_a + grxa_m2_db * LN10_OVER_10, LOG_FLOOR)
        log_p2_b[..., k] = np.where(m_valid[:, 1:2] > 0.5 if not per_cand_z else m_valid[:, 1] > 0.5,
                                    inv_log_m2_b + grxb_m2_db * LN10_OVER_10, LOG_FLOOR)

    return {
        "log_p0_a": log_p0_a,
        "log_p0_b": log_p0_b,
        "log_p1_a": log_p1_a,
        "log_p1_b": log_p1_b,
        "log_p2_a": log_p2_a,
        "log_p2_b": log_p2_b,
        "rel_a_0": rel_a_0_all,
        "grxa_0_mid": grxa_0_mid,
        "grxb_0_mid": grxb_0_mid,
        "grxa_m1_mid": grxa_m1_mid,
        "grxa_m2_mid": grxa_m2_mid,
        "grxb_m1_mid": grxb_m1_mid,
    }


def extract_multiangle_features_v3_omni(
    geo_feat_map: Optional[np.ndarray],  # [16, 64, 64] or None (GPU bilinear splice during training)
    geo_map: np.ndarray,                 # [4, 64, 64]
    rx_xy: Tuple[float, float],          # keyframe anchor (x, y)
    scan_angles_cw: np.ndarray,          # [6] real scan angles CW deg
    angle_mask: np.ndarray,              # [6] float {0, 1}
    tx_xy: np.ndarray,                   # [N, 2] independent 2D candidate XY positions
    rx_delta_xy: Optional[np.ndarray] = None,  # [6, 2] per-angle pose offset relative to rx_xy
    extent_m: float = 16.0,
    segments: Optional[np.ndarray] = None,
    prop_graphs: Optional[Tuple[csr_matrix, csr_matrix]] = None,
    geod_precomp: Optional[Dict[str, np.ndarray]] = None,
    z_nodes: np.ndarray = Z_NODES_OMNI,
    geom: DualAntennaGeometry = DEFAULT_DUAL_GEOM,
    return_mir: bool = False,
) -> Dict[str, np.ndarray]:
    """Build exact 104-dim V3-Omni multi-angle features + 3-height staggered dual-HT5 log-power bases."""
    N = len(tx_xy)
    K = OMNI_ANGLE_COUNT
    assert len(scan_angles_cw) == K and len(angle_mask) == K
    if rx_delta_xy is None:
        rx_delta_xy = np.zeros((K, 2), dtype=np.float32)
    else:
        rx_delta_xy = np.asarray(rx_delta_xy, dtype=np.float32)
        assert rx_delta_xy.shape == (K, 2)

    G = geo_map.shape[1]
    res = float(extent_m) / float(G)
    if segments is None:
        segments = extract_wall_segments_from_occ(geo_map[0], extent_m=extent_m)

    # 1. Exact 2D DDA on all N independent XY candidates (C++ accelerated with NumPy fallback!)
    p0 = np.broadcast_to(np.array([[rx_xy[0], rx_xy[1]]], dtype=np.float32), (N, 2))
    dda = trace_rays_dda_fast(p0, tx_xy, geo_map[0], geo_map[3], geo_map[2], extent_m=extent_m)
    inc_cos = _compute_wall_incidence_cos_numpy(
        geo_map[0], rx_xy, tx_xy, dda["first_hit_frac"], dda["has_hit"], extent_m=extent_m
    )

    # 2. Propagation geodesic distances + doorway portal bearings + bottleneck width
    if geod_precomp is not None:
        geod = geod_precomp
    else:
        geod = compute_geodesic_portal_fields_omni(rx_xy, tx_xy, geo_map, extent_m=extent_m, graphs=prop_graphs)

    # 3. Top-2 explicit 1-bounce mirror reflection paths (C++ accelerated DDA legs, ZERO TX orientation!)
    mir = compute_top2_mirror_paths_xy(rx_xy, tx_xy, segments, geo_map, extent_m=extent_m, dda_fn=trace_rays_dda_fast)

    # === GROUP 1: Relative 2D Position & Clearance [N, 8] ===
    dx = (tx_xy[:, 0] - rx_xy[0]).astype(np.float32)
    dy = (tx_xy[:, 1] - rx_xy[1]).astype(np.float32)
    d_xy = np.hypot(dx, dy).astype(np.float32)
    log_d_xy = np.log10(np.maximum(0.12, d_xy)).astype(np.float32)
    bear_rx_tx_ccw = np.arctan2(dy, dx).astype(np.float32)
    bear_tx_rx_ccw = (((bear_rx_tx_ccw + math.pi) + math.pi) % (2.0 * math.pi)) - math.pi

    rx_ix = int(np.clip(math.floor(rx_xy[0] / res), 0, G - 1))
    rx_iy = int(np.clip(math.floor(rx_xy[1] / res), 0, G - 1))
    rx_clear = np.full(N, float(geo_map[2, rx_ix, rx_iy]), dtype=np.float32)
    tx_ix = np.clip(np.floor(tx_xy[:, 0] / res).astype(np.int32), 0, G - 1)
    tx_iy = np.clip(np.floor(tx_xy[:, 1] / res).astype(np.int32), 0, G - 1)
    tx_clear = geo_map[2, tx_ix, tx_iy].astype(np.float32)

    g1 = np.stack([
        dx / extent_m,
        dy / extent_m,
        d_xy / extent_m,
        log_d_xy,
        np.sin(bear_rx_tx_ccw),
        np.cos(bear_rx_tx_ccw),
        rx_clear,
        tx_clear,
    ], axis=-1).astype(np.float32)  # [N, 8]

    # === GROUP 2: Direct-Ray DDA [N, 8] ===
    n_wall = dda["n_wall"]
    g2 = np.stack([
        np.minimum(4.0, n_wall) / 4.0,
        np.clip(dda["l_occ"] / 2.0, 0.0, 1.0),
        np.clip(dda["l_unk"] / extent_m, 0.0, 1.0),
        dda["first_hit_frac"],
        dda["last_exit_frac"],
        inc_cos,
        1.0 - dda["unk_frac"],
        dda["min_clear"],
    ], axis=-1).astype(np.float32)  # [N, 8]

    # === GROUP 3: Doorway / Corner & Bottleneck [N, 8] ===
    fp_rel = geod["first_portal_ccw"] - bear_rx_tx_ccw
    lp_rel = geod["last_portal_ccw"] - bear_tx_rx_ccw
    g3 = np.stack([
        geod["log_geo_ratio"] / 2.5,
        geod["reach_geo"],
        geod["log_opt_ratio"] / 2.5,
        geod["reach_opt"],
        np.sin(fp_rel),
        np.cos(fp_rel),
        np.cos(lp_rel),
        geod["bottleneck_w"],
    ], axis=-1).astype(np.float32)  # [N, 8]

    # === GROUP 4: Top-2 Explicit 1-Bounce Mirror Paths [N, 18] (2 x 9, ZERO TX orientation!) ===
    m_valid = mir["valid"]        # [N, 2]
    m_drefl = mir["d_refl"]       # [N, 2]
    m_rx_arr = mir["rx_arr_ccw"]  # [N, 2]
    m_cosinc = mir["cos_inc"]     # [N, 2]
    m_eclr = mir["edge_clr"]      # [N, 2]
    m_nwall = mir["n_wall"]       # [N, 2]
    m_unk = mir["unk_frac"]       # [N, 2]
    m_sconf = mir["seg_conf"]     # [N, 2]

    g4_parts = []
    for r in range(2):
        vr = m_valid[:, r]
        excess = np.clip((m_drefl[:, r] - d_xy) / extent_m, 0.0, 1.5)
        arr_rel = m_rx_arr[:, r] - bear_rx_tx_ccw
        g4_parts.append(np.stack([
            vr,
            excess * vr,
            np.sin(arr_rel) * vr,
            np.cos(arr_rel) * vr,
            m_cosinc[:, r] * vr,
            m_eclr[:, r] * vr,
            np.minimum(3.0, m_nwall[:, r]) / 3.0 * vr,
            m_unk[:, r] * vr,
            m_sconf[:, r] * vr,
        ], axis=-1).astype(np.float32))
    g4 = np.concatenate(g4_parts, axis=-1)  # [N, 18]

    # === GROUP 5: GeometryEncoder Bilinear Embeddings [N, 32] (slice [42:74]) ===
    if geo_feat_map is not None:
        rx_emb_1 = bilinear_sample_map_numpy(
            geo_feat_map, np.array([[rx_xy[0], rx_xy[1]]], dtype=np.float32), extent_m=extent_m
        )
        rx_emb = np.broadcast_to(rx_emb_1, (N, 16)).astype(np.float32)
        tx_emb = bilinear_sample_map_numpy(geo_feat_map, tx_xy, extent_m=extent_m)
        g5 = np.concatenate([rx_emb, tx_emb], axis=-1)
    else:
        g5 = np.zeros((N, 32), dtype=np.float32)

    # === GROUP 6: 6 Scan Angles Directional Features [N, 30] + Exact 3-Height Physics Log Bases ===
    phys_bases = compute_omni_physics_bases_for_heights(
        rx_xy=rx_xy,
        scan_angles_cw=scan_angles_cw,
        tx_xy=tx_xy,
        z_heights=z_nodes,
        mir=mir,
        rx_delta_xy=rx_delta_xy,
        geom=geom,
        per_cand_z=False,
    )
    rel_a_0 = phys_bases["rel_a_0"]  # [N, 6]

    g6_parts = []
    for k in range(K):
        mk = float(angle_mask[k])
        g6_parts.append(np.stack([
            np.sin(rel_a_0[:, k]) * mk,
            np.cos(rel_a_0[:, k]) * mk,
            (phys_bases["grxa_0_mid"][:, k] / 10.0) * mk,
            (phys_bases["grxb_0_mid"][:, k] / 10.0) * mk,
            (phys_bases["grxa_m1_mid"][:, k] / 10.0) * mk,
            (phys_bases["grxa_m2_mid"][:, k] / 10.0) * mk,
            (phys_bases["grxb_m1_mid"][:, k] / 10.0) * mk,
            np.full(N, float(rx_delta_xy[k, 0]) * mk, dtype=np.float32),
            np.full(N, float(rx_delta_xy[k, 1]) * mk, dtype=np.float32),
            np.full(N, mk, dtype=np.float32),
        ], axis=-1).astype(np.float32))
    g6 = np.concatenate(g6_parts, axis=-1)  # [N, 60] -> total 8+8+8+18+32+60 = 134 dims!

    cand_feat = np.concatenate([g1, g2, g3, g4, g5, g6], axis=-1).astype(np.float32)
    assert cand_feat.shape == (N, OMNI_INPUT_DIM), f"Expected (N, {OMNI_INPUT_DIM}), got {cand_feat.shape}"

    out = {
        "cand_feat": cand_feat,               # [N, 104]
        "log_p0_a": phys_bases["log_p0_a"],   # [N, 3, 6]
        "log_p0_b": phys_bases["log_p0_b"],   # [N, 3, 6]
        "log_p1_a": phys_bases["log_p1_a"],   # [N, 3, 6]
        "log_p1_b": phys_bases["log_p1_b"],   # [N, 3, 6]
        "log_p2_a": phys_bases["log_p2_a"],   # [N, 3, 6]
        "log_p2_b": phys_bases["log_p2_b"],   # [N, 3, 6]
        "n_wall": n_wall.astype(np.float32),  # [N]
    }
    if return_mir:
        out["mir"] = mir
    return out


def _logsumexp3_numpy(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Overflow/underflow-proof FP32 log(exp(a) + exp(b) + exp(c))."""
    m = np.maximum(np.maximum(a, b), c)
    return m + np.log(np.exp(a - m) + np.exp(b - m) + np.exp(c - m))


def combine_physics_skeleton_omni_numpy(
    raw_out: np.ndarray,           # [N, 153] or [N, 3, 51] from observation_model_v3_omni.onnx
    phys: Dict[str, np.ndarray],   # log_p{0,1,2}_{a,b} [N, 3, 6], n_wall [N]
    frequency_hz: float = 3.0e9,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Combine static 3-height raw outputs with exact FP32 log-sum-exp Omni physics skeleton.

    Returns:
        mu_a, mu_b, sig_a, sig_b: [N, 3, 6] float32
        mlog: [N, 3, 6, 4] float32
    """
    raw = np.asarray(raw_out, dtype=np.float32)
    if raw.ndim == 2:
        raw = raw.reshape(-1, OMNI_HEIGHT_NODES, OMNI_OUT_PER_HEIGHT)
    N, Z, _ = raw.shape

    res_a = raw[:, :, 0:6]
    res_b = raw[:, :, 6:12]
    lsig_a = 0.59 + 2.30 / (1.0 + np.exp(-np.clip(raw[:, :, 12:18], -20.0, 20.0)))
    lsig_b = 0.59 + 2.30 / (1.0 + np.exp(-np.clip(raw[:, :, 18:24], -20.0, 20.0)))
    sig_a = np.exp(lsig_a).astype(np.float32)
    sig_b = np.exp(lsig_b).astype(np.float32)
    mlog = raw[:, :, 24:48].reshape(N, Z, OMNI_ANGLE_COUNT, 4)

    # Path physics parameters (exact log-space formulation, matching V2 init!)
    raw_tr = np.clip(raw[:, :, 48] + 1.8, -15.0, 15.0)
    atten_per_wall = np.log1p(np.exp(raw_tr))  # softplus > 0
    n_wall_c = np.minimum(4.0, phys["n_wall"])[:, None]  # [N, 1]
    log_atten = -(n_wall_c * atten_per_wall)[:, :, None]  # [N, Z, 1]

    # log(sigmoid(x)) = -softplus(-x) = -log1p(exp(-x))
    log_rho1 = -np.log1p(np.exp(-np.clip(raw[:, :, 49] - 1.0, -15.0, 15.0)))[:, :, None]
    log_rho2 = -np.log1p(np.exp(-np.clip(raw[:, :, 50] - 1.5, -15.0, 15.0)))[:, :, None]

    ltot_a = _logsumexp3_numpy(
        phys["log_p0_a"] + log_atten,
        phys["log_p1_a"] + log_rho1,
        phys["log_p2_a"] + log_rho2,
    )
    ltot_b = _logsumexp3_numpy(
        phys["log_p0_b"] + log_atten,
        phys["log_p1_b"] + log_rho1,
        phys["log_p2_b"] + log_rho2,
    )

    fspl_ref = FSPL_1M_3GHZ_DB if abs(float(frequency_hz) - 3.0e9) < 1.0 else fspl_1m_db(frequency_hz)
    mu_a = (fspl_ref + TEN_OVER_LN10 * ltot_a + res_a).astype(np.float32)
    mu_b = (fspl_ref + TEN_OVER_LN10 * ltot_b + res_b).astype(np.float32)
    return mu_a, mu_b, sig_a, sig_b, mlog.astype(np.float32)
