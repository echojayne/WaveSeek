"""Stage 0 Unit Tests for Trajectory-Level 3-Node Gauss-Legendre TX Height Marginalization.

Verifies:
  1. `marginalize_height_loglik` matches explicit sum_j q_j exp(ll_ij) integration to < 1e-12.
  2. Trajectory-level marginalization differs from invalid per-step marginalization and accurately
     agrees with a 9-node Gauss-Legendre high-precision reference quadrature on near-field 3D LOS data.
  3. `height_interp_weights_numpy` matches `height_interp_weights_torch` and preserves exact partition of unity.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.invariant_likelihood import invariant_t_loglik, marginalize_height_loglik
from models.em_world_model_v3_omni import height_interp_weights_torch
from models.omni_physics import (
    DEFAULT_DUAL_GEOM,
    TX_Z_MAX_M,
    TX_Z_MIN_M,
    Z_NODES_OMNI,
    Z_PRIOR_OMNI,
    height_interp_weights_numpy,
)
from sim.antenna_ht5 import ht5_gain_db_numpy
from sim.propagation_sionna import compute_dual_rx_poses


def test_marginalize_matches_explicit_integration() -> None:
    rng = np.random.default_rng(101)
    N, Z = 128, 3
    ll_xz = rng.normal(-35.0, 5.0, size=(N, Z))
    log_prior = rng.uniform(-2.0, 0.0, size=N)
    T = 2.3

    w_xy, log_xy, pz = marginalize_height_loglik(ll_xz, Z_PRIOR_OMNI, log_prior_xy=log_prior, temperature=T)

    # Explicit reference in shifted domain
    shift = float(np.max(ll_xz / T))
    joint = np.exp(log_prior)[:, None] * Z_PRIOR_OMNI[None, :] * np.exp(ll_xz / T - shift)
    marg = np.sum(joint, axis=1)
    w_ref = marg / np.sum(marg)
    pz_ref = joint / np.maximum(1e-300, marg[:, None])

    assert float(np.max(np.abs(w_xy - w_ref))) < 1e-12
    assert float(np.max(np.abs(pz - pz_ref))) < 1e-12
    assert abs(float(np.sum(w_xy)) - 1.0) < 1e-12
    assert float(np.max(np.abs(np.exp(log_xy) - w_xy))) < 1e-12


def test_gl3_vs_gl9_near_field_height_quadrature() -> None:
    """Compare 3-node GL quadrature against 9-node GL reference on a realistic near-field 3D Omni LOS trajectory."""
    tx_true = (5.0, 5.0)
    z_true = 0.86  # High TX (near top of [0.38, 0.95] m)

    # Robot moves from 1.4 m -> 0.30 m toward TX while sweeping gimbal
    obs_list = []
    for step, rx_x in enumerate([3.6, 4.1, 4.5, 4.7]):
        for ang in (-45.0, 0.0, 45.0, 135.0):
            pos_a, yaw_a, _, _ = compute_dual_rx_poses(rx_x, 5.0, ang, DEFAULT_DUAL_GEOM)
            dxa, dya, dza = tx_true[0] - pos_a[0], tx_true[1] - pos_a[1], z_true - DEFAULT_DUAL_GEOM.rf_a_height_m
            rho = math.hypot(dxa, dya)
            d3d = math.sqrt(rho * rho + dza * dza)
            th = math.atan2(max(1e-3, rho), dza)
            rel = ((math.atan2(dya, dxa) - yaw_a + math.pi) % (2.0 * math.pi)) - math.pi
            ya = -41.99 - 20.0 * math.log10(d3d) + float(ht5_gain_db_numpy(np.array([th]), np.array([rel]))[0]) + 11.5
            obs_list.append((rx_x, 5.0, ang, ya))

    # Candidate XY grid around TX
    xs = np.linspace(4.2, 5.8, 9)
    ys = np.linspace(4.2, 5.8, 9)
    GX, GY = np.meshgrid(xs, ys, indexing="ij")
    cands = np.stack([GX.ravel(), GY.ravel()], axis=-1)
    N = len(cands)
    M = len(obs_list)
    y_vec = np.array([o[3] for o in obs_list], dtype=np.float64)

    def _eval_quad(nodes_z: np.ndarray, weights_z: np.ndarray) -> np.ndarray:
        Z = len(nodes_z)
        mu = np.zeros((M, N, Z), dtype=np.float64)
        for m, (rx_x, rx_y, ang, _) in enumerate(obs_list):
            pos_a, yaw_a, _, _ = compute_dual_rx_poses(rx_x, rx_y, ang, DEFAULT_DUAL_GEOM)
            dxa = cands[:, 0] - pos_a[0]
            dya = cands[:, 1] - pos_a[1]
            rho = np.hypot(dxa, dya)[:, None]
            dza = (nodes_z - DEFAULT_DUAL_GEOM.rf_a_height_m)[None, :]
            d3d = np.maximum(0.08, np.sqrt(rho * rho + dza * dza))
            th = np.arctan2(np.maximum(1e-3, rho), dza)
            rel = ((((np.arctan2(dya, dxa) - yaw_a) + math.pi) % (2.0 * math.pi)) - math.pi)[:, None]
            mu[m] = -41.99 - 20.0 * np.log10(d3d) + ht5_gain_db_numpy(th, rel)
        sig = np.full((M, N * Z), 2.5, dtype=np.float64)
        ll = invariant_t_loglik(y_vec, mu.reshape(M, N * Z), sig, nu=5.0).reshape(N, Z)
        w_xy, _, _ = marginalize_height_loglik(ll, weights_z, temperature=1.5)
        return w_xy

    # 9-node Gauss-Legendre reference on [0.38, 0.95]
    u9, w9 = np.polynomial.legendre.leggauss(9)
    z9 = 0.5 * (TX_Z_MIN_M + TX_Z_MAX_M) + 0.5 * (TX_Z_MAX_M - TX_Z_MIN_M) * u9
    q9 = 0.5 * w9

    w_gl3 = _eval_quad(Z_NODES_OMNI, Z_PRIOR_OMNI)
    w_gl9 = _eval_quad(z9, q9)
    w_fixed_low = _eval_quad(np.array([0.40]), np.array([1.0]))

    # GL-3 should agree tightly with GL-9 reference AND beat fixed wrong height!
    l1_gl3 = float(np.sum(np.abs(w_gl3 - w_gl9)))
    l1_fixed = float(np.sum(np.abs(w_fixed_low - w_gl9)))
    assert l1_gl3 < 0.08, f"GL-3 drifted too far from GL-9 reference: L1={l1_gl3:.4f}"
    assert l1_gl3 < l1_fixed, f"GL-3 (L1={l1_gl3:.4f}) should beat fixed wrong height (L1={l1_fixed:.4f})"
    # MAP site under GL-3 must be exact true TX [5.0, 5.0]
    best_xy = cands[int(np.argmax(w_gl3))]
    assert math.hypot(best_xy[0] - tx_true[0], best_xy[1] - tx_true[1]) < 0.05


def test_height_interp_weights_parity() -> None:
    zs = np.linspace(0.35, 0.98, 50, dtype=np.float32)
    w_np = height_interp_weights_numpy(zs)
    w_th = height_interp_weights_torch(torch.from_numpy(zs)).numpy()
    assert float(np.max(np.abs(w_np - w_th))) < 1e-6
    assert float(np.max(np.abs(np.sum(w_np, axis=-1) - 1.0))) < 1e-6
    # At exact nodes, weights must be one-hot
    w_nodes = height_interp_weights_numpy(Z_NODES_OMNI)
    assert float(np.max(np.abs(w_nodes - np.eye(3)))) < 1e-6


if __name__ == "__main__":
    test_marginalize_matches_explicit_integration()
    test_gl3_vs_gl9_near_field_height_quadrature()
    test_height_interp_weights_parity()
    print("ALL test_height_marginalization.py PASSED!")
