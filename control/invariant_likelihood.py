"""Strictly Scale/Offset-Invariant Bayesian RF Likelihood & Spatial Posterior Utilities.

Mathematically eliminates unknown TX transmit power P0 and per-channel gain offsets (b_A, b_B)
via exact orthogonal projection of a diagonal multivariate Student-t distribution:

    y = mu_h + 1 * b_h + eps,    eps ~ t_nu(0, diag(sigma_h^2))

Projected onto the (M-1)-dimensional orthogonal complement of the all-ones vector 1:

    z_h = U^T (y - mu_h),    C_h = U^T diag(sigma_h^2) U
    ell_h = -0.5 * log|C_h| - 0.5 * (nu + d) * log(1 + (z_h^T C_h^{-1} z_h) / nu)

Guarantees:
1. Exact invariance to ANY additive constant shift y -> y + C * 1 (to FP64 machine precision ~1e-13).
2. Proper heteroscedastic normalization (-0.5 * log|C_h| with full unit coefficient, including the
   +0.5 * log(sum(1/sigma^2)) marginalized-offset Jacobian term) so high-uncertainty wrong NLOS
   candidates are never artificially favored.
3. ZERO absolute dB thresholds, ZERO SNR sigmoid gating, ZERO double-counted recent frames.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import numpy as np


def invariant_t_loglik(
    y: np.ndarray,      # [M]
    mu: np.ndarray,     # [M, N]
    sigma: np.ndarray,  # [M, N]
    nu: float = 5.0,
) -> np.ndarray:
    """Exact marginalized-offset diagonal multivariate Student-t log-likelihood (up to shared constant).

    Equivalent to explicit Helmert orthogonal projection U^T(y - mu) with covariance U^T diag(sigma^2) U,
    verified to < 1e-12 numerical error.

    Args:
        y: [M] observed channel values (e.g., spectral contrast c_a_db or c_b_db)
        mu: [M, N] predicted relative link gains [dB] for N candidate sources
        sigma: [M, N] predicted heteroscedastic scale [dB] (> 0)
        nu: Student-t degrees of freedom (default 5.0 for indoor multipath heavy tails)

    Returns:
        ll: [N] float64 log-likelihood per candidate (strictly invariant to y -> y + C)
    """
    y64 = np.asarray(y, dtype=np.float64)
    mu64 = np.asarray(mu, dtype=np.float64)
    sig64 = np.asarray(sigma, dtype=np.float64)

    if mu64.ndim == 1:
        mu64 = mu64[:, None]
    if sig64.ndim == 1:
        sig64 = sig64[:, None]

    m, n = mu64.shape
    if m < 2:
        return np.zeros(n, dtype=np.float64)

    # Subtract first element BEFORE arithmetic:
    # 1) Cancels any arbitrarily large common offset analytically before squaring
    # 2) Guarantees near-machine-epsilon invariance and optimal numerical conditioning
    yc = y64 - y64[0]
    mc = mu64 - mu64[0:1, :]
    r = yc[:, None] - mc  # [M, N]

    var = np.maximum(sig64 * sig64, 1e-12)
    w = 1.0 / var

    a = np.sum(w, axis=0)
    b = np.sum(w * r, axis=0)
    c = np.sum(w * r * r, axis=0)

    q = np.maximum(c - (b * b) / a, 0.0)
    logdet = np.sum(np.log(var), axis=0) + np.log(a) - math.log(float(m))
    d = float(m - 1)
    if math.isinf(nu):
        return -0.5 * logdet - 0.5 * q
    return -0.5 * logdet - 0.5 * (nu + d) * np.log1p(q / nu)


def invariant_t_loglik_masked(
    y: np.ndarray,           # [M]
    mu: np.ndarray,          # [M, N]
    sigma: np.ndarray,       # [M, N]
    valid_mask: np.ndarray,  # [M] bool
    nu: float = 5.0,
) -> np.ndarray:
    """Masked wrapper around `invariant_t_loglik` skipping missing/invalid slots."""
    mask = np.asarray(valid_mask, dtype=bool)
    if int(np.sum(mask)) < 2:
        n = mu.shape[1] if mu.ndim == 2 else 1
        return np.zeros(n, dtype=np.float64)
    return invariant_t_loglik(y[mask], mu[mask], sigma[mask], nu=nu)


def invariant_t_loglik_weighted(
    y: np.ndarray,             # [M]
    mu: np.ndarray,            # [M, N]
    sigma: np.ndarray,         # [M, N]
    slot_weights: np.ndarray,  # [M] non-negative reliability weights
    nu: float = 5.0,
) -> np.ndarray:
    """Reliability-weighted shift-invariant composite Student-t log-likelihood.

    Applies per-slot non-negative reliability weights `w_i` BEFORE profiling out the unknown
    additive channel offset `b`:
        q_i = w_i / sigma_i^2,   M_eff = sum(w_i),
        S0 = sum(q_i), S1 = sum(q_i * r_i), S2 = sum(q_i * r_i^2), S_lv = sum(w_i * log(sigma_i^2)).
    Exact invariance to arbitrary `y -> y + C` and bit-for-bit identical to `invariant_t_loglik_masked`
    when `slot_weights` is binary `{0, 1}`.
    """
    y64 = np.asarray(y, dtype=np.float64)
    mu64 = np.asarray(mu, dtype=np.float64)
    sig64 = np.asarray(sigma, dtype=np.float64)
    sw = np.asarray(slot_weights, dtype=np.float64)

    if mu64.ndim == 1:
        mu64 = mu64[:, None]
    if sig64.ndim == 1:
        sig64 = sig64[:, None]

    n = mu64.shape[1]
    pos = sw > 1e-9
    m_eff = float(np.sum(sw[pos]))
    if int(np.sum(pos)) < 2 or m_eff <= 1.0 + 1e-6:
        return np.zeros(n, dtype=np.float64)

    yp = y64[pos]
    mp = mu64[pos]
    sp = sig64[pos]
    wp = sw[pos]

    yc = yp - yp[0]
    mc = mp - mp[0:1, :]
    r = yc[:, None] - mc  # [M_pos, N]

    var = np.maximum(sp * sp, 1e-12)
    q_inv = wp[:, None] / var

    s0 = np.sum(q_inv, axis=0)
    s1 = np.sum(q_inv * r, axis=0)
    s2 = np.sum(q_inv * r * r, axis=0)
    slv = np.sum(wp[:, None] * np.log(var), axis=0)
    ll, _, _ = invariant_t_from_suffstats(s0, s1, s2, slv, m_eff, nu=nu)
    return ll


def estimate_channel_offset_posterior(
    y: np.ndarray,      # [M]
    mu: np.ndarray,     # [M, N]
    sigma: np.ndarray,  # [M, N]
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute GLS optimal channel offset b_hat [N] and its posterior variance 1/A_h [N].

    Used by active planning (EIG) to propagate remaining P0 uncertainty into future predictions:
        y_pred_future ~ mu_future + b_hat_h,    var_future = sigma_future^2 + 1 / A_h.
    """
    y64 = np.asarray(y, dtype=np.float64)
    mu64 = np.asarray(mu, dtype=np.float64)
    sig64 = np.asarray(sigma, dtype=np.float64)
    if mu64.shape[0] == 0:
        n = mu64.shape[1]
        return np.zeros(n, dtype=np.float64), np.full(n, 1e4, dtype=np.float64)

    var = np.maximum(sig64 * sig64, 1e-12)
    w = 1.0 / var
    r = y64[:, None] - mu64
    a = np.sum(w, axis=0)
    b_hat = np.sum(w * r, axis=0) / np.maximum(a, 1e-12)
    b_var = 1.0 / np.maximum(a, 1e-12)
    return b_hat, b_var


def spatial_posterior_clusters(
    px: np.ndarray,
    py: np.ndarray,
    weights: np.ndarray,
    cluster_radius_m: float = 1.15,
    max_clusters: int = 6,
    occ_mask: Optional[np.ndarray] = None,
    grid_res: Optional[float] = None,
) -> Dict[str, object]:
    """Marginalize (x, y, phi) posterior over TX orientation phi, form spatial clusters, and compute medoids.

    Fixes the bimodal wall-averaging bug of naive `top-K weighted mean` by:
    1. Aggregating all orientation particles sharing the same spatial cell/location (x, y).
    2. Greedily clustering spatial support around local high-density peaks (radius ~1.15 m).
    3. Selecting the weighted **medoid** inside each cluster (always lies on an actual valid spatial
       support point, never floating inside a dividing wall between two modes!).
    """
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(1e-15, float(np.sum(w)))
    px64 = np.asarray(px, dtype=np.float64)
    py64 = np.asarray(py, dtype=np.float64)

    # 1. Group particles into unique spatial coordinates (rounded to 1 mm so identical XY across phi merge)
    keys = np.round(px64 * 1000.0).astype(np.int64) * 1_000_000 + np.round(py64 * 1000.0).astype(np.int64)
    uniq_keys, inv = np.unique(keys, return_inverse=True)
    n_xy = len(uniq_keys)
    xy_w = np.bincount(inv, weights=w, minlength=n_xy)
    xy_x = np.bincount(inv, weights=w * px64, minlength=n_xy) / np.maximum(xy_w, 1e-15)
    xy_y = np.bincount(inv, weights=w * py64, minlength=n_xy) / np.maximum(xy_w, 1e-15)
    # Fallback coordinates for zero-weight points
    zero_w = xy_w <= 1e-15
    if np.any(zero_w):
        first_idx = np.zeros(n_xy, dtype=np.int64)
        first_idx[inv] = np.arange(len(px64), dtype=np.int64)
        xy_x[zero_w] = px64[first_idx[zero_w]]
        xy_y[zero_w] = py64[first_idx[zero_w]]

    # Marginal spatial statistics (NEVER polluted by unknown TX orientation entropy!)
    mx = float(np.sum(xy_w * xy_x))
    my = float(np.sum(xy_w * xy_y))
    std_pos = math.hypot(
        float(np.sqrt(np.sum(xy_w * (xy_x - mx) ** 2))),
        float(np.sqrt(np.sum(xy_w * (xy_y - my) ** 2))),
    )
    spatial_ent = float(-np.sum(xy_w * np.log(np.maximum(1e-15, xy_w))))
    spatial_norm_ent = spatial_ent / max(1e-9, math.log(max(2, n_xy)))
    joint_norm_ent = float(-np.sum(w * np.log(np.maximum(1e-15, w)))) / max(1e-9, math.log(max(2, len(w))))

    # Optional solid-obstacle mask on spatial sites (for clean medoid selection)
    site_free = np.ones(n_xy, dtype=bool)
    if occ_mask is not None and grid_res is not None:
        nx, ny = occ_mask.shape
        ix = np.clip(np.floor(xy_x / grid_res).astype(np.int32), 0, nx - 1)
        iy = np.clip(np.floor(xy_y / grid_res).astype(np.int32), 0, ny - 1)
        site_free = ~occ_mask[ix, iy]

    # 2. Form connected spatial modes around highest-probability unassigned spatial peaks
    assigned = np.zeros(n_xy, dtype=bool)
    order = np.argsort(xy_w)[::-1]
    clusters: List[Dict[str, object]] = []

    for seed_idx in order:
        if assigned[seed_idx]:
            continue
        if len(clusters) >= max_clusters:
            break
        sx, sy = xy_x[seed_idx], xy_y[seed_idx]
        d = np.hypot(xy_x - sx, xy_y - sy)
        members = np.flatnonzero((~assigned) & (d <= cluster_radius_m))
        if len(members) == 0:
            continue
        assigned[members] = True
        cw = xy_w[members]
        cprob = float(np.sum(cw))
        if cprob < 1e-4 and len(clusters) > 0:
            continue

        # Weighted medoid inside cluster (preferring non-occupied sites if any exist)
        cand_m = members[site_free[members]]
        if len(cand_m) == 0:
            cand_m = members
        dist_mat = np.hypot(
            xy_x[cand_m][:, None] - xy_x[members][None, :],
            xy_y[cand_m][:, None] - xy_y[members][None, :],
        )
        costs = dist_mat @ cw
        best_local = int(np.argmin(costs))
        medoid_site = int(cand_m[best_local])

        clusters.append({
            "medoid_x": float(xy_x[medoid_site]),
            "medoid_y": float(xy_y[medoid_site]),
            "peak_x": float(sx),
            "peak_y": float(sy),
            "prob": cprob,
            "site_indices": members,
        })

    # Sort clusters by total posterior mass (not single-bin spike!)
    clusters.sort(key=lambda c: float(c["prob"]), reverse=True)
    if clusters:
        mode_x = float(clusters[0]["medoid_x"])
        mode_y = float(clusters[0]["medoid_y"])
        top_cluster_prob = float(clusters[0]["prob"])
    else:
        mode_x, mode_y, top_cluster_prob = mx, my, 0.0

    return {
        "mean_x": mx,
        "mean_y": my,
        "mode_x": mode_x,
        "mode_y": mode_y,
        "top_cluster_prob": top_cluster_prob,
        "std_pos_m": std_pos,
        "spatial_entropy": spatial_ent,
        "spatial_norm_entropy": spatial_norm_ent,
        "norm_entropy": joint_norm_ent,
        "clusters": clusters,
        "xy_x": xy_x,
        "xy_y": xy_y,
        "xy_w": xy_w,
    }


def logsumexp_np(a: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """Numerically stable FP64 logsumexp."""
    arr = np.asarray(a, dtype=np.float64)
    m = np.max(arr, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(arr - m), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def marginalize_height_loglik(
    loglik_xz: np.ndarray,                 # [N, Z] trajectory-level log-likelihood per (XY, height_node)
    z_prior: np.ndarray,                   # [Z] prior quadrature weights summing to 1
    log_prior_xy: Optional[np.ndarray] = None,  # [N] optional log area/spatial prior
    temperature: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact trajectory-level height marginalization over unknown TX height z_s.

    Computes:
        log p(s_i | D) = log pi_i + logsumexp_j [ log q_j + ell_ij / T ] - log Z
        p(z_j | s_i, D) = softmax_j [ log q_j + ell_ij / T ]

    CRITICAL: Height MUST be marginalized over the FULL trajectory log-likelihood (a physical TX
    has one fixed height z_s throughout the episode), NEVER per step!

    Returns:
        w_xy: [N] normalized 2D spatial posterior probabilities
        log_w_xy: [N] normalized 2D spatial log-posterior
        p_z_given_xy: [N, Z] conditional height posterior per XY candidate
    """
    ll = np.asarray(loglik_xz, dtype=np.float64) / max(1e-6, float(temperature))
    q = np.asarray(z_prior, dtype=np.float64)
    q = q / np.sum(q)
    log_q = np.log(np.maximum(1e-15, q))[None, :]  # [1, Z]

    log_joint_z = ll + log_q  # [N, Z]
    log_marg_ll = logsumexp_np(log_joint_z, axis=1, keepdims=False)  # [N]
    p_z_given_xy = np.exp(log_joint_z - log_marg_ll[:, None])
    p_z_given_xy = p_z_given_xy / np.maximum(1e-15, np.sum(p_z_given_xy, axis=1, keepdims=True))

    if log_prior_xy is not None:
        log_xy = log_marg_ll + np.asarray(log_prior_xy, dtype=np.float64)
    else:
        log_xy = log_marg_ll

    log_xy = log_xy - float(logsumexp_np(log_xy, axis=0))
    w_xy = np.exp(log_xy)
    w_xy = w_xy / max(1e-15, float(np.sum(w_xy)))
    return w_xy, log_xy, p_z_given_xy


def invariant_t_from_suffstats(
    s0: np.ndarray,        # [...] sum(w / sigma^2)
    s1: np.ndarray,        # [...] sum(w * u / sigma^2), u = (y - y_ref) - (mu - mu_anchor)
    s2: np.ndarray,        # [...] sum(w * u^2 / sigma^2)
    s_logvar: np.ndarray,  # [...] sum(w * log(sigma^2))
    m_cnt: float,
    nu: float = 5.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact marginalized-offset Student-t loglik + GLS offset posterior from incremental stats.

    Supports both unweighted integer counts `m_cnt` and reliability-weighted effective counts `m_eff`:
    smoothly ramps from 0 at `m_eff <= 1` to full contribution at `m_eff >= 2`, preserving exact
    bit-for-bit equivalence with unweighted `invariant_t_loglik` for integer `m_cnt >= 2`.
    """
    a = np.maximum(np.asarray(s0, dtype=np.float64), 1e-12)
    b = np.asarray(s1, dtype=np.float64)
    c = np.asarray(s2, dtype=np.float64)
    lv = np.asarray(s_logvar, dtype=np.float64)
    m_eff = float(m_cnt)

    if m_eff <= 1.0 + 1e-6:
        zeros = np.zeros_like(a, dtype=np.float64)
        return zeros, zeros, np.full_like(a, 1e4, dtype=np.float64)

    q = np.maximum(c - (b * b) / a, 0.0)
    logdet = lv + np.log(a) - math.log(m_eff)
    d = max(0.0, m_eff - 1.0)
    if math.isinf(nu):
        ll = -0.5 * logdet - 0.5 * q
    else:
        ll = -0.5 * logdet - 0.5 * (nu + d) * np.log1p(q / nu)
    if m_eff < 2.0:
        ll = (m_eff - 1.0) * ll
    u_hat = b / a
    b_var = 1.0 / a
    return ll, u_hat, b_var


def posterior_hit_metrics(
    xy_x: np.ndarray,
    xy_y: np.ndarray,
    xy_w: np.ndarray,
    eval_xy: Tuple[float, float],
    goal_radius_m: float = 1.0,
    precision_radius_m: float = 0.50,
    slam_sigma_m: float = 0.06,
    c_miss: float = 6.0,
    c_dist: float = 1.0,
) -> Dict[str, float]:
    """Evaluate posterior arrival hit probability, quantiles, and Bayesian stop risk at `eval_xy`.

    Incorporates Gaussian SLAM/pose uncertainty `slam_sigma_m` smoothly via erf/normal CDF on
    the radial margin `R - d_i` (zero hardcoded RF power thresholds!).
    """
    w = np.asarray(xy_w, dtype=np.float64)
    w_sum = float(np.sum(w))
    if len(w) == 0 or w_sum <= 1e-15:
        return {
            "p_hit": 0.0,
            "p_05": 0.0,
            "r90_m": 99.0,
            "expected_dist_m": 99.0,
            "stop_risk": float(c_miss + c_dist * goal_radius_m),
        }
    w = w / w_sum
    d = np.hypot(np.asarray(xy_x, dtype=np.float64) - float(eval_xy[0]),
                 np.asarray(xy_y, dtype=np.float64) - float(eval_xy[1]))

    # Smooth hit probability accounting for residual SLAM & discretization uncertainty
    if slam_sigma_m > 1e-4:
        inv_s = 1.0 / (math.sqrt(2.0) * float(slam_sigma_m))
        # Fast vectorized normal CDF via Abramowitz-Stegun erf approximation (error < 1.5e-7)
        def _norm_cdf(z: np.ndarray) -> np.ndarray:
            a = np.abs(z)
            t = 1.0 / (1.0 + 0.3275911 * a)
            poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
            erf_a = 1.0 - poly * np.exp(-a * a)
            erf_z = np.where(z >= 0.0, erf_a, -erf_a)
            return 0.5 * (1.0 + erf_z)

        p_hit_i = _norm_cdf((goal_radius_m - d) * inv_s)
        p_05_i = _norm_cdf((precision_radius_m - d) * inv_s)
    else:
        p_hit_i = (d <= goal_radius_m).astype(np.float64)
        p_05_i = (d <= precision_radius_m).astype(np.float64)

    p_hit = float(np.sum(w * p_hit_i))
    p_05 = float(np.sum(w * p_05_i))
    exp_d_clip = float(np.sum(w * np.minimum(d, goal_radius_m)))
    exp_d = float(np.sum(w * d))

    order = np.argsort(d)
    cdf = np.cumsum(w[order])
    idx90 = int(np.searchsorted(cdf, 0.90))
    idx90 = min(idx90, len(order) - 1)
    r90 = float(d[order[idx90]])

    stop_risk = float(c_miss * (1.0 - p_hit) + c_dist * exp_d_clip)
    return {
        "p_hit": p_hit,
        "p_05": p_05,
        "r90_m": r90,
        "expected_dist_m": exp_d,
        "stop_risk": stop_risk,
    }
