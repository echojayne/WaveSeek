"""Mandatory Unit Test #1: Exact D4 Isometric Geometry & Ray-Traversal Invariance.

Verifies that `_apply_d4_transform` preserves:
  1. Exact cell alignment between `geo_grid[ch, ix, iy]` and continuous `(x, y)` coordinates
  2. Exact Euclidean RX-TX distance across all 8 D4 transforms (4 rotations x 2 reflections)
  3. Exact HT5 directional antenna gains `G_rx_a`, `G_rx_b`, `G_tx` across all 8 D4 transforms
  4. Exact 2D DDA wall-crossing counts (`N_wall`) and wall lengths (`L_occ`) across all 8 D4 transforms
  5. Exact `recompute_geo_clearance` zero-leakage guarantee on masked unseen regions
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.em_features import recompute_geo_clearance, trace_rays_dda_grid
from scripts.train_world_model import _apply_d4_transform
from sim.antenna_ht5 import ht5_gain_db_numpy


def _compute_direct_gains(rx_xy: np.ndarray, tx_xy: np.ndarray, ang_cw: np.ndarray, tx_phi_cw: float):
    dx = tx_xy[:, 0] - rx_xy[:, 0]
    dy = tx_xy[:, 1] - rx_xy[:, 1]
    dist = np.hypot(dx, dy)
    bear_rx_tx = -np.rad2deg(np.arctan2(dy, dx))
    bear_tx_rx = ((bear_rx_tx + 360.0) % 360.0) - 180.0
    rel_a = np.deg2rad(((bear_rx_tx - ang_cw + 180.0) % 360.0) - 180.0)
    rel_b = np.deg2rad(((bear_rx_tx - (ang_cw + 180.0) + 180.0) % 360.0) - 180.0)
    rel_t = np.deg2rad(((bear_tx_rx - tx_phi_cw + 180.0) % 360.0) - 180.0)
    th = np.full(len(rx_xy), 0.5 * math.pi, dtype=np.float64)
    return dist, ht5_gain_db_numpy(th, rel_a), ht5_gain_db_numpy(th, rel_b), ht5_gain_db_numpy(th, rel_t)


def test_d4_cell_alignment() -> None:
    E, G = 16.0, 64
    res = E / G
    for i, j in [(9, 27), (41, 12), (3, 55), (0, 63), (31, 32)]:
        geo = np.zeros((4, G, G), dtype=np.float32)
        geo[0, i, j] = 1.0
        xy = np.array([[(i + 0.5) * res, (j + 0.5) * res]], dtype=np.float32)
        for k in range(4):
            for flip in (False, True):
                g, p, tx_x, tx_y, _, _ = _apply_d4_transform(
                    geo, xy, float(xy[0, 0]), float(xy[0, 1]),
                    np.array([37.0], dtype=np.float32), 23.0, E, k, flip,
                )
                u, v = np.floor(p[0] / res).astype(int)
                tu, tv = int(math.floor(tx_x / res)), int(math.floor(tx_y / res))
                assert g[0, u, v] == 1.0, f"Cell mismatch at ({i},{j}) k={k} flip={flip}: got ({u},{v})"
                assert (tu, tv) == (u, v), f"TX cell mismatch: ({tu},{tv}) vs ({u},{v})"


def test_d4_distance_gain_and_dda_invariance() -> None:
    E, G = 16.0, 64
    res = E / G
    geo = np.zeros((4, G, G), dtype=np.float32)
    # Place asymmetric L-shaped walls + pillar
    geo[0, 20, 8:50] = 1.0
    geo[0, 20:48, 34] = 1.0
    geo[0, 42:45, 14:18] = 1.0
    geo[1] = 1.0 - geo[0]
    geo = recompute_geo_clearance(geo, extent_m=E)

    # Use cell-centered coordinates for exact boundary-free DDA comparison
    rx_cells = np.array([[6, 12], [14, 44], [30, 18], [52, 50], [10, 52]], dtype=np.float32)
    rx_xy = (rx_cells + 0.5) * res
    tx_x, tx_y = (46 + 0.5) * res, (22 + 0.5) * res
    ang_cw = np.array([-135.0, -42.5, 17.0, 88.0, 163.0], dtype=np.float32)
    tx_phi_cw = -61.5

    tx_xy0 = np.broadcast_to(np.array([[tx_x, tx_y]], dtype=np.float32), rx_xy.shape)
    d0, ga0, gb0, gt0 = _compute_direct_gains(rx_xy, tx_xy0, ang_cw, tx_phi_cw)
    dda0 = trace_rays_dda_grid(rx_xy, tx_xy0, geo[0], geo[3], geo[2], extent_m=E)

    for k in range(4):
        for flip in (False, True):
            g, p, tx_x1, tx_y1, ang1, tphi1 = _apply_d4_transform(
                geo, rx_xy, tx_x, tx_y, ang_cw, tx_phi_cw, E, k, flip
            )
            tx_xy1 = np.broadcast_to(np.array([[tx_x1, tx_y1]], dtype=np.float32), p.shape)
            d1, ga1, gb1, gt1 = _compute_direct_gains(p, tx_xy1, ang1, tphi1)
            dda1 = trace_rays_dda_grid(p, tx_xy1, g[0], g[3], g[2], extent_m=E)

            np.testing.assert_allclose(d1, d0, atol=1e-5, err_msg=f"Distance mismatch k={k}, flip={flip}")
            np.testing.assert_allclose(ga1, ga0, atol=1e-4, err_msg=f"G_rx_a mismatch k={k}, flip={flip}")
            np.testing.assert_allclose(gb1, gb0, atol=1e-4, err_msg=f"G_rx_b mismatch k={k}, flip={flip}")
            np.testing.assert_allclose(gt1, gt0, atol=1e-4, err_msg=f"G_tx mismatch k={k}, flip={flip}")
            np.testing.assert_allclose(dda1["n_wall"], dda0["n_wall"], atol=1e-5, err_msg=f"DDA N_wall mismatch k={k}, flip={flip}")
            np.testing.assert_allclose(dda1["l_occ"], dda0["l_occ"], atol=1e-3, err_msg=f"DDA L_occ mismatch k={k}, flip={flip}")


def test_clearance_recompute_zero_leakage() -> None:
    E, G = 16.0, 64
    geo_full = np.zeros((4, G, G), dtype=np.float32)
    geo_full[0, 40, 10:50] = 1.0  # Hidden wall in right half
    geo_full[0, 12, 10:50] = 1.0  # Visible wall in left half
    geo_full[1] = 1.0 - geo_full[0]
    geo_full = recompute_geo_clearance(geo_full, extent_m=E)

    # Mask right half (ix >= 30) as unknown
    geo_masked = geo_full.copy()
    geo_masked[0, 30:, :] = 0.0
    geo_masked[1, 30:, :] = 0.0
    geo_masked[3, 30:, :] = 1.0
    geo_masked = recompute_geo_clearance(geo_masked, extent_m=E)

    # Compare against a world that literally NEVER had the hidden wall at ix=40
    geo_no_wall = np.zeros((4, G, G), dtype=np.float32)
    geo_no_wall[0, 12, 10:50] = 1.0
    geo_no_wall[1, :30, :] = 1.0 - geo_no_wall[0, :30, :]
    geo_no_wall[3, 30:, :] = 1.0
    geo_no_wall = recompute_geo_clearance(geo_no_wall, extent_m=E)

    np.testing.assert_allclose(geo_masked, geo_no_wall, atol=1e-6)
    assert float(np.max(np.abs(geo_masked[2, 30:, :]))) == 0.0


if __name__ == "__main__":
    test_d4_cell_alignment()
    test_d4_distance_gain_and_dda_invariance()
    test_clearance_recompute_zero_leakage()
    print("[PASS] All D4 geometry, DDA wall-crossing, and clearance leakage unit tests passed!")
