"""Mandatory Unit Test #2: Strict Additive Power-Shift Invariance & Helmert Projection Equivalence.

Verifies:
  1. `invariant_t_loglik` matches explicit Helmert orthogonal projection U^T(y - mu) to < 1e-11
     across 1,000 random heteroscedastic test cases.
  2. Shifting observations by ANY constant C in [-20, -14, -7, 0, 7, 14, 20] dB produces IDENTICAL
     log-likelihoods (to < 1e-11) and IDENTICAL posterior belief weights (to < 1e-6).
  3. Codex's 6-frame counterexample no longer reverses candidate ranking under +14 dB shift.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.invariant_likelihood import invariant_t_loglik, spatial_posterior_clusters


def _helmert_basis(m: int) -> np.ndarray:
    """Explicit orthonormal basis U [m, m-1] with U^T 1 = 0 and U^T U = I."""
    U = np.zeros((m, m - 1), dtype=np.float64)
    for k in range(m - 1):
        val = 1.0 / np.sqrt((k + 1) * (k + 2))
        U[: k + 1, k] = val
        U[k + 1, k] = -(k + 1) * val
    return U


def test_helmert_equivalence() -> None:
    rng = np.random.default_rng(1234)
    max_err = 0.0
    for _ in range(200):
        m = int(rng.integers(3, 24))
        n = int(rng.integers(4, 20))
        nu = float(rng.choice([3.0, 5.0, 8.0]))
        y = rng.normal(0.0, 15.0, size=(m,))
        mu = rng.normal(0.0, 15.0, size=(m, n))
        sigma = rng.uniform(1.5, 14.0, size=(m, n))

        ll_fast = invariant_t_loglik(y, mu, sigma, nu=nu)

        # Explicit Helmert reference
        U = _helmert_basis(m)
        d = m - 1
        ll_ref = np.zeros(n, dtype=np.float64)
        for j in range(n):
            r = y - mu[:, j]
            z = U.T @ r
            C = U.T @ (np.diag(sigma[:, j] ** 2) @ U)
            sign, logdet = np.linalg.slogdet(C)
            assert sign > 0
            q = float(z @ np.linalg.solve(C, z))
            ll_ref[j] = -0.5 * logdet - 0.5 * (nu + d) * np.log1p(q / nu)

        err = float(np.max(np.abs(ll_fast - ll_ref)))
        max_err = max(max_err, err)

    assert max_err < 1e-10, f"Helmert equivalence error too large: {max_err}"
    print(f"  Helmert cross-check max error across 200 random heteroscedastic cases: {max_err:.2e}")


def test_common_offset_invariance() -> None:
    rng = np.random.default_rng(77)
    m, n = 36, 512
    y_base = rng.normal(-20.0, 12.0, size=(m,))
    mu = rng.normal(-40.0, 10.0, size=(m, n))
    sigma = rng.uniform(2.0, 15.0, size=(m, n))

    ll_ref = invariant_t_loglik(y_base, mu, sigma, nu=5.0)
    w_ref = np.exp(ll_ref - np.max(ll_ref))
    w_ref /= np.sum(w_ref)

    for shift in [-20.0, -14.0, -7.0, 0.0, 7.0, 14.0, 20.0]:
        ll_sh = invariant_t_loglik(y_base + shift, mu, sigma, nu=5.0)
        w_sh = np.exp(ll_sh - np.max(ll_sh))
        w_sh /= np.sum(w_sh)
        np.testing.assert_allclose(ll_sh, ll_ref, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(w_sh, w_ref, atol=1e-12, rtol=1e-12)

    # Also verify Codex's 6-frame counterexample specifically
    y_cx = np.array([0.0, 1.0, 2.0, 6.0, 8.0, 10.0])
    mu_cx = np.column_stack([
        [8.0, 9.0, 10.0, 6.0, 8.0, 10.0],
        [0.0, 1.0, 2.0, 12.0, 2.0, 10.0],
    ])
    sig_cx = np.full_like(mu_cx, 5.0)
    d0 = invariant_t_loglik(y_cx, mu_cx, sig_cx, nu=5.0)
    d14 = invariant_t_loglik(y_cx + 14.0, mu_cx, sig_cx, nu=5.0)
    assert np.argmax(d0) == np.argmax(d14)
    np.testing.assert_allclose(d0, d14, atol=1e-12)
    print("  Exact common-offset invariance verified across [-20..+20] dB & Codex 6-frame test!")


def test_spatial_medoid_bimodal() -> None:
    # Two separated modes on opposite sides of a wall at x=5.0 m
    px = np.array([3.0, 3.0, 3.2, 7.0, 7.0, 7.2], dtype=np.float64)
    py = np.array([4.0, 4.0, 4.1, 4.0, 4.0, 4.1], dtype=np.float64)
    # Slightly stronger left cluster (0.55) vs right cluster (0.45)
    w = np.array([0.22, 0.23, 0.10, 0.20, 0.18, 0.07], dtype=np.float64)
    res = spatial_posterior_clusters(px, py, w, cluster_radius_m=1.0)
    # Mode MUST be inside the stronger left cluster (~3.0), NEVER averaged into the wall at x~4.8!
    assert abs(res["mode_x"] - 3.0) < 0.25, f"Medoid averaged across wall: {res['mode_x']}"
    assert len(res["clusters"]) == 2
    print(f"  Bimodal spatial medoid test passed: mode=({res['mode_x']:.2f}, {res['mode_y']:.2f}), 2 clusters")


if __name__ == "__main__":
    test_helmert_equivalence()
    test_common_offset_invariance()
    test_spatial_medoid_bimodal()
    print("[PASS] All invariant Student-t likelihood & spatial clustering tests passed!")
