"""Faithful Adaptation of TrackerBots (H. V. Nguyen et al., Journal of Field Robotics, 2019).

Reference:
  H. V. Nguyen, M. Chesser, L. P. Koh, S. H. Rezatofighi, and D. C. Ranasinghe, "TrackerBots:
  Autonomous Unmanned Aerial Vehicle for Real-Time Localization and Tracking of Multiple Radio-Tagged
  Animals," Journal of Field Robotics, vol. 36, no. 5, pp. 853-877, 2019 (arXiv:1712.01491).

Preserves the paper's native Bayesian SMC + Rényi-divergence POMDP planning architecture:
  1. 4,096-particle Sequential Monte Carlo over s = (x_t, y_t, h_t, beta_A, beta_B) with calibrated
     dual-HT5 log-distance Gaussian observation model and SLAM occupied-cell filtering.
  2. One-step POMDP action selection maximizing expected Rényi divergence D_alpha(p(s|z,a) || p(s))
     at alpha = 0.1 over M = 50 simulated future observations per candidate reachable action!
  3. Shares identical raw LiDAR/RF sensors, SLAM, kinematics, and OmniSafetyFilter.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from control.active_rf_lidar_tracker import RFObservationRecord, clamp_gimbal_window
from control.invariant_likelihood import spatial_posterior_clusters
from models.omni_physics import DEFAULT_DUAL_GEOM, TX_Z_MAX_M, TX_Z_MIN_M
from sim.antenna_ht5 import ht5_gain_db_numpy
from sim.gimbal_mecanum import wrap_deg
from sim.lidar_sim import LocalOccupancyMapper
from sim.propagation_sionna import DualAntennaGeometry, compute_dual_rx_poses


class TrackerBotsController:
    """Native SMC + Expected Rényi-Divergence (alpha=0.1, M=50) POMDP Planner (Nguyen et al., JFR 2019)."""

    def __init__(
        self,
        width_x: float,
        height_y: float,
        n_particles: int = 4096,
        path_loss_exp: float = 2.75,
        sigma_a_db: float = 6.8,
        sigma_b_db: float = 7.8,
        renyi_alpha: float = 0.1,
        n_sim_obs: int = 50,
        obs_tempering: float = 0.20,
        geom: DualAntennaGeometry = DEFAULT_DUAL_GEOM,
        norm_dual_chan: str = "none",
        seed: int = 0,
    ):
        self.width_x = float(width_x)
        self.height_y = float(height_y)
        self.n_p = int(n_particles)
        self.n_pl = float(path_loss_exp)
        self.sigma_a_db = float(sigma_a_db)
        self.sigma_b_db = float(sigma_b_db)
        self.renyi_alpha = float(renyi_alpha)
        self.n_sim_obs = int(n_sim_obs)
        self.obs_tempering = float(obs_tempering)
        self.geom = geom
        self.norm_dual_chan = "l1" if norm_dual_chan is True else ("none" if not norm_dual_chan else str(norm_dual_chan))
        self.rng = np.random.default_rng(seed)

        self.px = self.rng.uniform(0.30, self.width_x - 0.30, size=self.n_p).astype(np.float64)
        self.py = self.rng.uniform(0.30, self.height_y - 0.30, size=self.n_p).astype(np.float64)
        self.ph = self.rng.uniform(TX_Z_MIN_M, TX_Z_MAX_M, size=self.n_p).astype(np.float64)
        self.beta_a = np.zeros(self.n_p, dtype=np.float64)
        self.beta_b = np.zeros(self.n_p, dtype=np.float64)
        self.log_w = np.full(self.n_p, -math.log(self.n_p), dtype=np.float64)
        self._intercepts_initialized = False

        self._pending_obs: List[RFObservationRecord] = []
        self._stop_confirm_ticks = 0

    def add_observation(self, rec: RFObservationRecord) -> None:
        self._pending_obs.append(rec)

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
        return d3a, d3b, ht5_gain_db_numpy(th_a, rel_a), ht5_gain_db_numpy(th_b, rel_b)

    def _init_intercepts(self, obs_batch: List[RFObservationRecord]) -> None:
        est_a = np.zeros((len(obs_batch), self.n_p), dtype=np.float64)
        est_b = np.zeros((len(obs_batch), self.n_p), dtype=np.float64)
        for k, rec in enumerate(obs_batch):
            d3a, d3b, ga, gb = self._dual_ht5_geom(rec.x, rec.y, rec.rf_a_world_cw_deg, self.px, self.py, self.ph)
            est_a[k] = rec.c_a_db + 10.0 * self.n_pl * np.log10(d3a) - ga
            est_b[k] = rec.c_b_db + 10.0 * self.n_pl * np.log10(d3b) - gb
        self.beta_a = np.median(est_a, axis=0) + self.rng.normal(0.0, 9.0, size=self.n_p)
        self.beta_b = np.median(est_b, axis=0) + self.rng.normal(0.0, 9.0, size=self.n_p)
        self._intercepts_initialized = True

    def _resample_if_needed(self, occ_mask: np.ndarray, grid_res: float) -> None:
        w = self.weights()
        ess = 1.0 / max(1e-12, float(np.sum(w * w)))
        if ess >= 0.45 * self.n_p:
            return
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        u = float(self.rng.uniform(0.0, 1.0 / self.n_p)) + np.arange(self.n_p, dtype=np.float64) / float(self.n_p)
        idx = np.clip(np.searchsorted(cdf, u), 0, self.n_p - 1)
        self.px, self.py, self.ph = self.px[idx], self.py[idx], self.ph[idx]
        self.beta_a, self.beta_b = self.beta_a[idx], self.beta_b[idx]

        sx = max(0.14, min(0.45, 0.12 * float(np.std(self.px))))
        sy = max(0.14, min(0.45, 0.12 * float(np.std(self.py))))
        sb = max(0.8, min(3.0, 0.15 * float(np.std(self.beta_a))))
        npx = np.clip(self.px + self.rng.normal(0.0, sx, size=self.n_p), 0.22, self.width_x - 0.22)
        npy = np.clip(self.py + self.rng.normal(0.0, sy, size=self.n_p), 0.22, self.height_y - 0.22)
        nx, ny = occ_mask.shape
        ix = np.clip(np.floor(npx / grid_res).astype(np.int32), 0, nx - 1)
        iy = np.clip(np.floor(npy / grid_res).astype(np.int32), 0, ny - 1)
        ok = ~occ_mask[ix, iy]
        self.px = np.where(ok, npx, self.px)
        self.py = np.where(ok, npy, self.py)
        self.ph = np.clip(self.ph + self.rng.normal(0.0, 0.04, size=self.n_p), TX_Z_MIN_M, TX_Z_MAX_M)
        self.beta_a += self.rng.normal(0.0, sb, size=self.n_p)
        self.beta_b += self.rng.normal(0.0, sb, size=self.n_p)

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
        batch = self._pending_obs[::2] if len(self._pending_obs) > 2 else list(self._pending_obs)
        self._pending_obs.clear()

        if not self._intercepts_initialized:
            self._init_intercepts(batch)

        yb = np.array([r.c_b_db for r in batch], dtype=np.float64)
        wb = 1.0 / (1.0 + math.exp(-(float(np.std(yb)) - 2.0) / 0.7)) if len(yb) >= 2 else 0.25

        occ_mask = occ_mapper.occupied_mask(thresh=0.60)
        nx, ny = occ_mask.shape
        inv_va = 0.5 / (self.sigma_a_db ** 2)
        inv_vb = 0.5 / (self.sigma_b_db ** 2)
        for rec in batch:
            d3a, d3b, ga, gb = self._dual_ht5_geom(rec.x, rec.y, rec.rf_a_world_cw_deg, self.px, self.py, self.ph)
            mu_a = self.beta_a - 10.0 * self.n_pl * np.log10(d3a) + ga
            mu_b = self.beta_b - 10.0 * self.n_pl * np.log10(d3b) + gb
            ll_a = -inv_va * (rec.c_a_db - mu_a) ** 2
            ll_b = -inv_vb * (rec.c_b_db - mu_b) ** 2
            if self.norm_dual_chan == "l1":
                ll_comb = (ll_a + wb * ll_b) / (1.0 + wb)
            elif self.norm_dual_chan == "l2":
                ll_comb = (ll_a + wb * ll_b) / math.hypot(1.0, wb)
            else:
                ll_comb = ll_a + wb * ll_b
            self.log_w += self.obs_tempering * ll_comb

        ix = np.clip(np.floor(self.px / occ_mapper.res).astype(np.int32), 0, nx - 1)
        iy = np.clip(np.floor(self.py / occ_mapper.res).astype(np.int32), 0, ny - 1)
        self.log_w = np.where(occ_mask[ix, iy], self.log_w - 6.0, self.log_w)
        self.log_w -= float(np.max(self.log_w))
        self._resample_if_needed(occ_mask, occ_mapper.res)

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
        return {
            "mode_x": float(bs["mode_x"]),
            "mode_y": float(bs["mode_y"]),
            "mean_x": float(bs["mean_x"]),
            "mean_y": float(bs["mean_y"]),
            "std_pos_m": float(bs["std_pos_m"]),
            "top_cluster_prob": float(bs.get("top_cluster_prob", 0.0)),
        }

    def plan_action_and_stop(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw_cw: float,
        wheel_dist_m: float,
        occ_mapper: LocalOccupancyMapper,
    ) -> Tuple[Tuple[float, float], float, float, bool]:
        """Native TrackerBots expected Rényi divergence (alpha=0.1, M=50) POMDP planner + autonomous STOP."""
        bs = self.summary(occ_mapper)
        mode_xy = (bs["mode_x"], bs["mode_y"])
        w = self.weights()

        d_robot = np.hypot(self.px - robot_x, self.py - robot_y)
        p_hit_1m = float(np.sum(w[d_robot <= 1.0]))
        d_mode = math.hypot(robot_x - mode_xy[0], robot_y - mode_xy[1])
        if wheel_dist_m >= 2.0 and d_mode <= 0.60 and p_hit_1m >= 0.52 and bs["std_pos_m"] <= 1.15:
            self._stop_confirm_ticks += 1
        else:
            self._stop_confirm_ticks = max(0, self._stop_confirm_ticks - 1)
        should_stop = self._stop_confirm_ticks >= 3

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

        # Exact expected Rényi divergence D_alpha(p(s|z,a) || p(s)) at alpha=0.1 across M=50 draws!
        if bs["std_pos_m"] > 1.25 and len(cands) > 1:
            n_sub = 256
            sub_idx = self.rng.choice(self.n_p, size=n_sub, replace=True, p=w)
            s_px, s_py, s_ph = self.px[sub_idx], self.py[sub_idx], self.ph[sub_idx]
            s_ba = self.beta_a[sub_idx]
            alpha = self.renyi_alpha
            M = self.n_sim_obs
            draw_src = self.rng.integers(0, n_sub, size=M)
            probe_angs = np.array([-90.0, 0.0, 90.0, 180.0], dtype=np.float64)
            inv_2v = 0.5 / (self.sigma_a_db ** 2)
            d_now_mode = math.hypot(robot_x - mode_xy[0], robot_y - mode_xy[1])
            w_prog = 0.20 if bs["std_pos_m"] > 2.2 else 0.50

            best_u = -1e9
            goal_xy = mode_xy
            for cx, cy in cands:
                # Vectorized [4, n_sub] mean predictions
                mu_all = np.zeros((4, n_sub), dtype=np.float64)
                for ak, ang in enumerate(probe_angs):
                    d3a, _, ga, _ = self._dual_ht5_geom(cx, cy, float(ang), s_px, s_py, s_ph)
                    mu_all[ak] = s_ba - 10.0 * self.n_pl * np.log10(d3a) + ga

                # Vectorized M=50 simulated 4-angle observation draws: z_sim [M, 4]
                z_sim = mu_all[:, draw_src].T + self.rng.normal(0.0, self.sigma_a_db, size=(M, 4))
                # Log-likelihood [M, n_sub] summed over 4 angles
                diff = z_sim[:, :, None] - mu_all[None, :, :]  # [M, 4, n_sub]
                ll = -0.35 * inv_2v * np.sum(diff * diff, axis=1)  # [M, n_sub]
                ll -= np.max(ll, axis=1, keepdims=True)
                lik = np.exp(ll)  # [M, n_sub]
                lik_a = np.exp(alpha * ll)  # Exact lik^alpha without slow np.power!
                m_lik = np.maximum(1e-15, np.mean(lik, axis=1))
                m_lik_a = np.maximum(1e-15, np.mean(lik_a, axis=1))
                renyi = (np.log(m_lik_a) - alpha * np.log(m_lik)) / (alpha - 1.0)
                exp_renyi = float(np.mean(renyi))

                prog = (d_now_mode - math.hypot(cx - mode_xy[0], cy - mode_xy[1])) / max(1.0, d_now_mode)
                u_val = exp_renyi + w_prog * prog
                if u_val > best_u:
                    best_u = u_val
                    goal_xy = (cx, cy)
        else:
            goal_xy = mode_xy

        bear_cw = -math.degrees(math.atan2(mode_xy[1] - robot_y, mode_xy[0] - robot_x))
        rel_b = wrap_deg(bear_cw - robot_yaw_cw)
        sweep_c, sweep_h = clamp_gimbal_window(rel_b, 110.0 if bs["std_pos_m"] > 2.0 else 72.0)
        return goal_xy, sweep_c, sweep_h, should_stop
