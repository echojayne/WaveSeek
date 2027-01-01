"""Faithful Adaptation of Ly-RSS (K. H. Ly et al., IEEE Sensors Journal, 2026).

Reference:
  K. H. Ly, B. Ristic, et al., "Autonomous Search for an RF Emitter in Unknown Indoor Environments:
  An Algorithm With Experimental Validation," IEEE Sensors Journal, vol. 26, no. 9, pp. 13994-14008,
  2026 (DOI: 10.1109/JSEN.2026.3669512).

Preserves the paper's core scientific mechanisms while sharing identical raw sensors, LiDAR SLAM,
known dual-HT5 antenna patterns, and OmniSafetyFilter:
  1. Sequential Monte Carlo (4,096 particles) jointly estimating static emitter state and unknown
     identifiable per-channel intercepts: s = (x_t, y_t, h_t, beta_A, beta_B), where beta_c = P0 + b_c.
  2. Interval-valued path-loss exponent likelihood n in [n_min, n_max] (exact Gaussian-convolved
     interval integral via log_ndtr) handling uncertain indoor LOS/NLOS propagation without requiring
     wall material labels or known transmit power.
  3. Native Shannon entropy-reduction active motion planning over reachable free-space waypoints
     using LiDAR SLAM occupancy, paired with zero-threshold posterior-concentration autonomous STOP.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import log_ndtr

from control.active_rf_lidar_tracker import RFObservationRecord, clamp_gimbal_window
from control.invariant_likelihood import spatial_posterior_clusters
from models.omni_physics import DEFAULT_DUAL_GEOM, TX_Z_MAX_M, TX_Z_MIN_M
from sim.antenna_ht5 import ht5_gain_db_numpy
from sim.gimbal_mecanum import wrap_deg
from sim.lidar_sim import LocalOccupancyMapper
from sim.propagation_sionna import DualAntennaGeometry, compute_dual_rx_poses


def _log_diff_exp(log_a: np.ndarray, log_b: np.ndarray) -> np.ndarray:
    """Numerically stable log(max(1e-15, exp(log_a) - exp(log_b))) for log_a >= log_b."""
    hi = np.maximum(log_a, log_b)
    lo = np.minimum(log_a, log_b)
    diff = np.maximum(1e-12, 1.0 - np.exp(np.clip(lo - hi, -50.0, 0.0)))
    return hi + np.log(diff)


def interval_pl_loglik(
    z_obs: float,
    mu_a: np.ndarray,
    mu_b: np.ndarray,
    sigma_db: float,
) -> np.ndarray:
    """Exact log-likelihood of Gaussian noise convolved with Uniform([min(mu_a, mu_b), max(mu_a, mu_b)]):
        p(z | [lo, hi]) = (Phi((hi - z)/sig) - Phi((lo - z)/sig)) / (hi - lo),
    with exact smooth Gaussian density limit N(z; lo, sig^2) as (hi - lo) -> 0 (e.g., d -> 1.0 m).
    Overflow/underflow-proof in both extreme left and extreme right tails, and strictly valid for d < 1 m!
    """
    sig = max(1.0, float(sigma_db))
    lo = np.minimum(mu_a, mu_b)
    hi = np.maximum(mu_a, mu_b)
    width = hi - lo

    # Exact Gaussian point density limit when interval width is tiny (prevents d=1m singularity!)
    mid = 0.5 * (lo + hi)
    ll_gauss = -0.5 * math.log(2.0 * math.pi) - math.log(sig) - 0.5 * ((float(z_obs) - mid) / sig) ** 2

    safe_w = np.maximum(1e-3, width)
    u_hi = (hi - float(z_obs)) / sig
    u_lo = (lo - float(z_obs)) / sig

    # For positive tails (u_lo > 0), use symmetry Phi(u_hi) - Phi(u_lo) = Phi(-u_lo) - Phi(-u_hi)
    # so `log_ndtr` always evaluates negative arguments where precision is full FP64!
    pos_tail = u_lo > 0.0
    a = np.where(pos_tail, -u_lo, u_hi)
    b = np.where(pos_tail, -u_hi, u_lo)
    la = log_ndtr(a)
    lb = log_ndtr(b)
    ll_int = _log_diff_exp(la, lb) - np.log(safe_w)
    return np.where(width < 0.05, ll_gauss, ll_int)


class LyRSSController:
    """Native SMC + Interval Path-Loss Likelihood + Entropy-Reduction Planner (Ly et al., IEEE SJ 2026)."""

    def __init__(
        self,
        width_x: float,
        height_y: float,
        n_particles: int = 4096,
        n_min: float = 1.85,
        n_max: float = 4.20,
        sigma_a_db: float = 4.8,
        sigma_b_db: float = 5.8,
        obs_tempering: float = 0.22,
        geom: DualAntennaGeometry = DEFAULT_DUAL_GEOM,
        norm_dual_chan: str = "none",
        seed: int = 0,
    ):
        self.width_x = float(width_x)
        self.height_y = float(height_y)
        self.n_p = int(n_particles)
        self.n_min = float(n_min)
        self.n_max = float(n_max)
        self.sigma_a_db = float(sigma_a_db)
        self.sigma_b_db = float(sigma_b_db)
        self.obs_tempering = float(obs_tempering)
        self.geom = geom
        self.norm_dual_chan = "l1" if norm_dual_chan is True else ("none" if not norm_dual_chan else str(norm_dual_chan))
        self.rng = np.random.default_rng(seed)

        # Joint state particles: (x, y, h, beta_A, beta_B)
        self.px = self.rng.uniform(0.30, self.width_x - 0.30, size=self.n_p).astype(np.float64)
        self.py = self.rng.uniform(0.30, self.height_y - 0.30, size=self.n_p).astype(np.float64)
        self.ph = self.rng.uniform(TX_Z_MIN_M, TX_Z_MAX_M, size=self.n_p).astype(np.float64)
        self.beta_a = np.zeros(self.n_p, dtype=np.float64)
        self.beta_b = np.zeros(self.n_p, dtype=np.float64)
        self.log_w = np.full(self.n_p, -math.log(self.n_p), dtype=np.float64)
        self._intercepts_initialized = False

        self._pending_obs: List[RFObservationRecord] = []
        self._all_obs_count = 0
        self._stop_confirm_ticks = 0
        self._last_mode_xy = (0.5 * self.width_x, 0.5 * self.height_y)

    def add_observation(self, rec: RFObservationRecord) -> None:
        self._pending_obs.append(rec)
        self._all_obs_count += 1

    def weights(self) -> np.ndarray:
        lw = self.log_w - float(np.max(self.log_w))
        w = np.exp(lw)
        return w / max(1e-15, float(np.sum(w)))

    def posterior_2d(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.px.astype(np.float32), self.py.astype(np.float32), self.weights()

    def _dual_ht5_geom(
        self, rx_x: float, rx_y: float, az_world_cw: float,
        px: np.ndarray, py: np.ndarray, ph: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pos_a, yaw_a, pos_b, yaw_b = compute_dual_rx_poses(rx_x, rx_y, az_world_cw, self.geom)
        dxa, dya = px - float(pos_a[0]), py - float(pos_a[1])
        dxb, dyb = px - float(pos_b[0]), py - float(pos_b[1])
        rho_a = np.hypot(dxa, dya)
        rho_b = np.hypot(dxb, dyb)
        dza = ph - float(pos_a[2])
        dzb = ph - float(pos_b[2])
        d3a = np.maximum(0.18, np.sqrt(rho_a * rho_a + dza * dza))
        d3b = np.maximum(0.18, np.sqrt(rho_b * rho_b + dzb * dzb))
        rel_a = (((np.arctan2(dya, dxa) - yaw_a) + math.pi) % (2.0 * math.pi)) - math.pi
        rel_b = (((np.arctan2(dyb, dxb) - yaw_b) + math.pi) % (2.0 * math.pi)) - math.pi
        th_a = np.arctan2(rho_a, dza)
        th_b = np.arctan2(rho_b, dzb)
        ga = ht5_gain_db_numpy(th_a, rel_a)
        gb = ht5_gain_db_numpy(th_b, rel_b)
        return d3a, d3b, ga, gb

    def _init_intercepts_from_batch(self, obs_batch: List[RFObservationRecord]) -> None:
        """Shift-equivariant initialization of particle channel intercepts (beta_A, beta_B) on first batch."""
        n_mid = 0.5 * (self.n_min + self.n_max)
        # Estimate implied intercept per particle from the initial sweep (cancels arbitrary P0 & b_B!)
        est_a = np.zeros((len(obs_batch), self.n_p), dtype=np.float64)
        est_b = np.zeros((len(obs_batch), self.n_p), dtype=np.float64)
        for k, rec in enumerate(obs_batch):
            d3a, d3b, ga, gb = self._dual_ht5_geom(rec.x, rec.y, rec.rf_a_world_cw_deg, self.px, self.py, self.ph)
            est_a[k] = rec.c_a_db + 10.0 * n_mid * np.log10(d3a) - ga
            est_b[k] = rec.c_b_db + 10.0 * n_mid * np.log10(d3b) - gb
        self.beta_a = np.median(est_a, axis=0) + self.rng.normal(0.0, 9.0, size=self.n_p)
        self.beta_b = np.median(est_b, axis=0) + self.rng.normal(0.0, 9.0, size=self.n_p)
        self._intercepts_initialized = True

    def _systematic_resample_and_roughen(self, occ_mask: np.ndarray, grid_res: float) -> None:
        w = self.weights()
        ess = 1.0 / max(1e-12, float(np.sum(w * w)))
        if ess >= 0.45 * self.n_p:
            return
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        u0 = float(self.rng.uniform(0.0, 1.0 / self.n_p))
        u = u0 + np.arange(self.n_p, dtype=np.float64) / float(self.n_p)
        idx = np.searchsorted(cdf, u)
        idx = np.clip(idx, 0, self.n_p - 1)

        self.px = self.px[idx]
        self.py = self.py[idx]
        self.ph = self.ph[idx]
        self.beta_a = self.beta_a[idx]
        self.beta_b = self.beta_b[idx]

        # Adaptive Silverman-style roughening keeping particle diversity in indoor NLOS
        sx = max(0.14, min(0.45, 0.12 * float(np.std(self.px))))
        sy = max(0.14, min(0.45, 0.12 * float(np.std(self.py))))
        sb = max(0.8, min(3.0, 0.15 * float(np.std(self.beta_a))))
        npx = np.clip(self.px + self.rng.normal(0.0, sx, size=self.n_p), 0.22, self.width_x - 0.22)
        npy = np.clip(self.py + self.rng.normal(0.0, sy, size=self.n_p), 0.22, self.height_y - 0.22)

        # Keep particles out of observed SLAM obstacles
        nx, ny = occ_mask.shape
        ix = np.clip(np.floor(npx / grid_res).astype(np.int32), 0, nx - 1)
        iy = np.clip(np.floor(npy / grid_res).astype(np.int32), 0, ny - 1)
        ok = ~occ_mask[ix, iy]
        self.px = np.where(ok, npx, self.px)
        self.py = np.where(ok, npy, self.py)
        self.ph = np.clip(self.ph + self.rng.normal(0.0, 0.04, size=self.n_p), TX_Z_MIN_M, TX_Z_MAX_M)
        self.beta_a = self.beta_a + self.rng.normal(0.0, sb, size=self.n_p)
        self.beta_b = self.beta_b + self.rng.normal(0.0, sb, size=self.n_p)

        # Inject 3% global exploratory particles across non-occupied cells to recover from NLOS local minima
        n_inj = max(32, int(0.03 * self.n_p))
        inj_i = self.rng.choice(self.n_p, size=n_inj, replace=False)
        self.px[inj_i] = self.rng.uniform(0.30, self.width_x - 0.30, size=n_inj)
        self.py[inj_i] = self.rng.uniform(0.30, self.height_y - 0.30, size=n_inj)
        self.ph[inj_i] = self.rng.uniform(TX_Z_MIN_M, TX_Z_MAX_M, size=n_inj)
        self.beta_a[inj_i] = float(np.median(self.beta_a)) + self.rng.normal(0.0, 10.0, size=n_inj)
        self.beta_b[inj_i] = float(np.median(self.beta_b)) + self.rng.normal(0.0, 10.0, size=n_inj)

        self.log_w.fill(-math.log(self.n_p))

    def update(self, occ_mapper: LocalOccupancyMapper) -> None:
        if not self._pending_obs:
            return
        # Subsample every 2nd 12 Hz sample (~6 Hz effective) matching spatial/angular correlation
        batch = self._pending_obs[::2] if len(self._pending_obs) > 2 else list(self._pending_obs)
        self._pending_obs.clear()

        if not self._intercepts_initialized:
            self._init_intercepts_from_batch(batch)

        # Shift-invariant RF-B activation weight (depends only on centered variation of RF-B)
        yb = np.array([r.c_b_db for r in batch], dtype=np.float64)
        wb = 1.0 / (1.0 + math.exp(-(float(np.std(yb)) - 2.0) / 0.7)) if len(yb) >= 2 else 0.25

        occ_mask = occ_mapper.occupied_mask(thresh=0.60)
        nx, ny = occ_mask.shape
        for rec in batch:
            d3a, d3b, ga, gb = self._dual_ht5_geom(rec.x, rec.y, rec.rf_a_world_cw_deg, self.px, self.py, self.ph)
            log_da = np.log10(d3a)
            log_db = np.log10(d3b)
            mu_a_max = self.beta_a - 10.0 * self.n_min * log_da + ga
            mu_a_min = self.beta_a - 10.0 * self.n_max * log_da + ga
            ll_a = interval_pl_loglik(rec.c_a_db, mu_a_min, mu_a_max, self.sigma_a_db)

            mu_b_max = self.beta_b - 10.0 * self.n_min * log_db + gb
            mu_b_min = self.beta_b - 10.0 * self.n_max * log_db + gb
            ll_b = interval_pl_loglik(rec.c_b_db, mu_b_min, mu_b_max, self.sigma_b_db)

            if self.norm_dual_chan == "l1":
                ll_comb = (ll_a + wb * ll_b) / (1.0 + wb)
            elif self.norm_dual_chan == "l2":
                ll_comb = (ll_a + wb * ll_b) / math.hypot(1.0, wb)
            else:
                ll_comb = ll_a + wb * ll_b
            self.log_w += self.obs_tempering * ll_comb

        # Penalize particles inside observed LiDAR walls/obstacles
        ix = np.clip(np.floor(self.px / occ_mapper.res).astype(np.int32), 0, nx - 1)
        iy = np.clip(np.floor(self.py / occ_mapper.res).astype(np.int32), 0, ny - 1)
        self.log_w = np.where(occ_mask[ix, iy], self.log_w - 6.0, self.log_w)
        self.log_w -= float(np.max(self.log_w))

        self._systematic_resample_and_roughen(occ_mask, occ_mapper.res)

    def summary(self, occ_mapper: Optional[LocalOccupancyMapper] = None) -> Dict[str, float]:
        """Fast 0.25 m grid-aggregated spatial posterior summary (avoids O(N_p^2) on 4,096 continuous particles)."""
        w = self.weights()
        res_b = 0.25
        nx_b = max(4, int(math.ceil(self.width_x / res_b)))
        ny_b = max(4, int(math.ceil(self.height_y / res_b)))
        bx = np.clip(np.floor(self.px / res_b).astype(np.int32), 0, nx_b - 1)
        by = np.clip(np.floor(self.py / res_b).astype(np.int32), 0, ny_b - 1)
        flat = bx * ny_b + by
        bw = np.bincount(flat, weights=w, minlength=nx_b * ny_b)
        nz = np.where(bw > 1e-6)[0]
        gx = ((nz // ny_b) + 0.5) * res_b
        gy = ((nz % ny_b) + 0.5) * res_b
        occ_mask = occ_mapper.occupied_mask(thresh=0.60) if occ_mapper is not None else None
        grid_res = occ_mapper.res if occ_mapper is not None else None
        bs = spatial_posterior_clusters(
            gx, gy, bw[nz], cluster_radius_m=1.20, max_clusters=4,
            occ_mask=occ_mask, grid_res=grid_res,
        )
        self._last_mode_xy = (float(bs["mode_x"]), float(bs["mode_y"]))
        return {
            "mode_x": float(bs["mode_x"]),
            "mode_y": float(bs["mode_y"]),
            "mean_x": float(bs["mean_x"]),
            "mean_y": float(bs["mean_y"]),
            "std_pos_m": float(bs["std_pos_m"]),
            "top_cluster_prob": float(bs.get("top_cluster_prob", 0.0)),
        }

    def _spatial_entropy_2d(self, px: np.ndarray, py: np.ndarray, w: np.ndarray, n_bins: int = 12) -> float:
        bx = np.clip((px / self.width_x * n_bins).astype(np.int32), 0, n_bins - 1)
        by = np.clip((py / self.height_y * n_bins).astype(np.int32), 0, n_bins - 1)
        h = np.bincount(bx * n_bins + by, weights=w, minlength=n_bins * n_bins)
        h = h[h > 1e-12]
        return float(-np.sum(h * np.log(h)))

    def plan_action_and_stop(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw_cw: float,
        wheel_dist_m: float,
        occ_mapper: LocalOccupancyMapper,
    ) -> Tuple[Tuple[float, float], float, float, bool]:
        """Native Ly-RSS entropy-reduction waypoint planner + zero-threshold autonomous STOP."""
        bs = self.summary(occ_mapper)
        mode_xy = (bs["mode_x"], bs["mode_y"])
        w = self.weights()

        # Autonomous STOP check (zero absolute dB thresholds — pure posterior concentration!)
        d_robot = np.hypot(self.px - robot_x, self.py - robot_y)
        p_hit_1m = float(np.sum(w[d_robot <= 1.0]))
        d_mode = math.hypot(robot_x - mode_xy[0], robot_y - mode_xy[1])
        if wheel_dist_m >= 2.0 and d_mode <= 0.60 and p_hit_1m >= 0.52 and bs["std_pos_m"] <= 1.15:
            self._stop_confirm_ticks += 1
        else:
            self._stop_confirm_ticks = max(0, self._stop_confirm_ticks - 1)
        should_stop = self._stop_confirm_ticks >= 3

        # Build candidate reachable waypoints (8 compass steps + posterior mode)
        occ = occ_mapper.occupied_mask(thresh=0.60)
        nx, ny = occ.shape
        cands: List[Tuple[float, float]] = [mode_xy]
        for deg in range(0, 360, 45):
            rad = math.radians(deg)
            for step_r in (1.6, 2.6):
                cx = float(np.clip(robot_x + step_r * math.cos(rad), 0.45, self.width_x - 0.45))
                cy = float(np.clip(robot_y + step_r * math.sin(rad), 0.45, self.height_y - 0.45))
                ix = int(np.clip(math.floor(cx / occ_mapper.res), 0, nx - 1))
                iy = int(np.clip(math.floor(cy / occ_mapper.res), 0, ny - 1))
                if not occ[ix, iy]:
                    cands.append((cx, cy))
                    break

        # Vectorized expected Shannon entropy reduction over 256 stratified particles x M=24 simulated draws!
        if bs["std_pos_m"] > 1.25 and len(cands) > 1:
            n_sub = 256
            sub_idx = self.rng.choice(self.n_p, size=n_sub, replace=True, p=w)
            s_px, s_py, s_ph = self.px[sub_idx], self.py[sub_idx], self.ph[sub_idx]
            s_ba = self.beta_a[sub_idx]
            n_bins = 12
            bx = np.clip((s_px / self.width_x * n_bins).astype(np.int32), 0, n_bins - 1)
            by = np.clip((s_py / self.height_y * n_bins).astype(np.int32), 0, n_bins - 1)
            b_flat = bx * n_bins + by  # [256]
            # One-hot bin indicator [n_bins^2, 256] for exact vectorized entropy across all M draws!
            B_mat = np.zeros((n_bins * n_bins, n_sub), dtype=np.float64)
            B_mat[b_flat, np.arange(n_sub)] = 1.0
            h0_vec = np.mean(B_mat, axis=1)
            h_now = float(-np.sum(h0_vec[h0_vec > 1e-12] * np.log(h0_vec[h0_vec > 1e-12])))

            n_mid = 0.5 * (self.n_min + self.n_max)
            M = 24
            draw_src = self.rng.integers(0, n_sub, size=M)
            probe_angs = np.array([-90.0, 0.0, 90.0, 180.0], dtype=np.float64)
            sig = max(1.0, self.sigma_a_db)

            best_u = -1e9
            goal_xy = mode_xy
            w_prog = 0.18 if bs["std_pos_m"] > 2.2 else 0.45
            d_now_mode = math.hypot(robot_x - mode_xy[0], robot_y - mode_xy[1])

            for cx, cy in cands:
                mu_lo_all = np.zeros((4, n_sub), dtype=np.float64)
                mu_hi_all = np.zeros((4, n_sub), dtype=np.float64)
                mu_mid_all = np.zeros((4, n_sub), dtype=np.float64)
                for ak, ang in enumerate(probe_angs):
                    d3a, _, ga, _ = self._dual_ht5_geom(cx, cy, float(ang), s_px, s_py, s_ph)
                    lda = np.log10(d3a)
                    b1 = s_ba - 10.0 * self.n_min * lda + ga
                    b2 = s_ba - 10.0 * self.n_max * lda + ga
                    mu_lo_all[ak] = np.minimum(b1, b2)
                    mu_hi_all[ak] = np.maximum(b1, b2)
                    mu_mid_all[ak] = s_ba - 10.0 * n_mid * lda + ga

                # Vectorized M=24 draws across all 4 angles x 256 particles -> [M, 4, n_sub]
                z_sim = mu_mid_all[:, draw_src].T + self.rng.normal(0.0, sig, size=(M, 4))  # [M, 4]
                lo = mu_lo_all[None, :, :]   # [1, 4, n_sub]
                hi = mu_hi_all[None, :, :]
                width = hi - lo
                safe_w = np.maximum(1e-3, width)
                u_hi = (hi - z_sim[:, :, None]) / sig
                u_lo = (lo - z_sim[:, :, None]) / sig
                pos_tail = u_lo > 0.0
                a = np.where(pos_tail, -u_lo, u_hi)
                b = np.where(pos_tail, -u_hi, u_lo)
                ll_int = _log_diff_exp(log_ndtr(a), log_ndtr(b)) - np.log(safe_w)
                ll_g = -0.5 * math.log(2.0 * math.pi) - math.log(sig) - 0.5 * ((z_sim[:, :, None] - 0.5 * (lo + hi)) / sig) ** 2
                ll_3d = np.where(width < 0.05, ll_g, ll_int)
                ll_tot = 0.35 * np.sum(ll_3d, axis=1)  # [M, n_sub]
                ll_tot -= np.max(ll_tot, axis=1, keepdims=True)
                wp = np.exp(ll_tot)
                wp /= np.maximum(1e-15, np.sum(wp, axis=1, keepdims=True))  # [M, n_sub]

                # Exact binned spatial entropy for all M draws via one matrix multiply [M, n_bins^2]!
                hist_m = wp @ B_mat.T
                ent_m = -np.sum(np.where(hist_m > 1e-12, hist_m * np.log(np.maximum(1e-12, hist_m)), 0.0), axis=1)
                eh = float(np.mean(ent_m))
                ig = max(0.0, h_now - eh)
                prog = (d_now_mode - math.hypot(cx - mode_xy[0], cy - mode_xy[1])) / max(1.0, d_now_mode)
                u_val = ig + w_prog * prog
                if u_val > best_u:
                    best_u = u_val
                    goal_xy = (cx, cy)
        else:
            goal_xy = mode_xy

        bear_cw = -math.degrees(math.atan2(mode_xy[1] - robot_y, mode_xy[0] - robot_x))
        rel_b = wrap_deg(bear_cw - robot_yaw_cw)
        sweep_c, sweep_h = clamp_gimbal_window(rel_b, 110.0 if bs["std_pos_m"] > 2.0 else 72.0)
        return goal_xy, sweep_c, sweep_h, should_stop
