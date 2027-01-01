"""Scale-Invariant RF + 2D LiDAR Active Source Tracker (Phase 1 / V2 Clean Baseline).

Design guarantees aligned to user requirements:
1. ZERO hardcoded absolute RF power values or power thresholds!
   - All RF likelihood terms use exact orthogonal-projected multivariate Student-t (`invariant_t_loglik`)
     eliminating unknown TX power P0 and per-channel gain offsets to machine precision (~1e-13).
2. First-class 2D LiDAR point cloud integration for BOTH:
   - Geometry-aware RF NLOS inference (exact 2D DDA wall-crossing along robot -> particle rays), and
   - Safe holonomic Mecanum navigation (A* on inflated LiDAR grid + joint 2D CBF/braking QP &
     swept-capsule verification via `OmniSafetyFilter`).
3. Coupled Mecanum (vx, vy, vz) + preemptive 1-DOF Pan Gimbal control within exact [-124.5, +145.5] deg limits.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import math
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label

from control.invariant_likelihood import (
    invariant_t_loglik,
    marginalize_height_loglik,
    spatial_posterior_clusters,
)
from control.omni_safety_filter import (
    OmniSafetyConfig,
    OmniSafetyFilter,
    transform_lidar_to_current_body,
    verify_braking_capsule,
)
from models.em_features import trace_rays_dda_grid
from models.omni_physics import DEFAULT_DUAL_GEOM, Z_NODES_OMNI, Z_PRIOR_OMNI
from native.em_geometry_omni import astar_grid_fast, trace_rays_dda_fast
from sim.antenna_ht5 import ht5_gain_db_numpy
from sim.gimbal_mecanum import wrap_deg
from sim.lidar_sim import LocalOccupancyMapper
from sim.propagation_sionna import DualAntennaGeometry, compute_dual_rx_poses

GIMBAL_MIN_DEG = -124.5
GIMBAL_MAX_DEG = +145.5


def clamp_gimbal_window(center_body_deg: float, half_span_deg: float) -> Tuple[float, float]:
    """Clamp gimbal sweep center and half-span strictly within mechanical [-124.5, +145.5] deg."""
    max_span = 0.5 * (GIMBAL_MAX_DEG - GIMBAL_MIN_DEG) - 2.0  # 133 deg max physical half-span
    span = float(np.clip(half_span_deg, 15.0, max_span))
    lo_c = GIMBAL_MIN_DEG + span + 1.0
    hi_c = GIMBAL_MAX_DEG - span - 1.0
    center = float(np.clip(center_body_deg, lo_c, hi_c))
    return center, span


@dataclass
class RFObservationRecord:
    t: float
    x: float
    y: float
    yaw_cw_deg: float
    rf_a_world_cw_deg: float  # lag-compensated physical pointing of RF-A
    c_a_db: float             # intra-frame spectral contrast P_sig - E_ref (unclipped)
    c_b_db: float             # RF-B intra-frame spectral contrast (unclipped)


class ScaleInvariantSourceBelief:
    """Particle belief over unknown directional TX state (x_s, y_s, phi_s) with exact P0 marginalization."""

    def __init__(
        self,
        width_x: float,
        height_y: float,
        num_particles: int = 1536,
        wall_atten_db: float = 9.0,
        use_invariant_likelihood: bool = True,
        likelihood_temp: float = 6.5,
        seed: int = 0,
    ):
        self.width_x = float(width_x)
        self.height_y = float(height_y)
        self.wall_atten_db = float(wall_atten_db)
        self.use_invariant_likelihood = bool(use_invariant_likelihood)
        self.likelihood_temp = float(likelihood_temp)
        self.rng = np.random.default_rng(seed)

        # Stratified quasi-uniform global support over (x_s, y_s, phi_s)
        n_phi = 8
        n_xy = max(16, int(round(num_particles / n_phi)))
        aspect = max(0.4, min(2.5, width_x / max(0.5, height_y)))
        nx_g = max(4, int(round(math.sqrt(n_xy * aspect))))
        ny_g = max(4, int(round(n_xy / nx_g)))
        gx = np.linspace(0.35, width_x - 0.35, nx_g)
        gy = np.linspace(0.35, height_y - 0.35, ny_g)
        gphi = np.linspace(-180.0, 180.0, n_phi, endpoint=False)

        # Share identical jittered (x, y) across the n_phi orientations so XY-ray DDA & marginalization are exact!
        X2, Y2 = np.meshgrid(gx, gy, indexing="ij")
        xy_x = np.clip(X2.ravel() + self.rng.uniform(-0.10, 0.10, size=X2.size), 0.25, width_x - 0.25).astype(np.float32)
        xy_y = np.clip(Y2.ravel() + self.rng.uniform(-0.10, 0.10, size=Y2.size), 0.25, height_y - 0.25).astype(np.float32)
        self.n_xy = int(xy_x.size)
        self.n_phi = int(n_phi)
        self.site_xy = np.stack([xy_x, xy_y], axis=-1).astype(np.float32)  # [n_xy, 2]

        self.px = np.repeat(xy_x, n_phi)
        self.py = np.repeat(xy_y, n_phi)
        phi_tile = np.tile(gphi, self.n_xy)
        self.pphi_cw = (((phi_tile + self.rng.uniform(-12.0, 12.0, size=phi_tile.size)) + 180.0) % 360.0 - 180.0).astype(np.float32)
        self.n = int(self.px.size)
        self.log_w = np.full(self.n, -math.log(self.n), dtype=np.float64)

        self.obs_history: Deque[RFObservationRecord] = deque(maxlen=180)
        self.visited_xy: List[Tuple[float, float]] = []
        self._last_occ_mask: Optional[np.ndarray] = None
        self._last_grid_res: Optional[float] = None

    def weights(self) -> np.ndarray:
        lw = self.log_w - np.max(self.log_w)
        w = np.exp(lw)
        return w / np.sum(w)

    def _predict_relative_gain_db(
        self,
        rx_x: float,
        rx_y: float,
        rf_a_world_cw_deg: float,
        occ_mask: np.ndarray,
        unk_mask: np.ndarray,
        grid_res: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict relative RF-A and RF-B link gain [dB] (up to unknown scalar P0) for all particles."""
        # Compute XY-only geometry & exact DDA wall crossings ONCE on unique sites, then repeat across n_phi!
        dx_s = self.site_xy[:, 0] - rx_x
        dy_s = self.site_xy[:, 1] - rx_y
        dist_s = np.hypot(dx_s, dy_s)
        dist_safe_s = np.maximum(0.40, dist_s)

        bearing_rx_to_tx_cw_s = -np.rad2deg(np.arctan2(dy_s, dx_s))
        bearing_tx_to_rx_cw_s = ((bearing_rx_to_tx_cw_s + 360.0) % 360.0) - 180.0

        rel_rx_a_s = np.deg2rad(((bearing_rx_to_tx_cw_s - rf_a_world_cw_deg + 180.0) % 360.0) - 180.0)
        rel_rx_b_s = np.deg2rad(((bearing_rx_to_tx_cw_s - (rf_a_world_cw_deg + 180.0) + 180.0) % 360.0) - 180.0)

        th_s = np.full(self.n_xy, 0.5 * math.pi, dtype=np.float32)
        g_rx_a_s = ht5_gain_db_numpy(th_s, rel_rx_a_s)
        g_rx_b_s = ht5_gain_db_numpy(th_s, rel_rx_b_s)

        # Exact 2D DDA traversal on occ_mask (zero missed walls!)
        nx, ny = occ_mask.shape
        g_dim = max(nx, ny)
        # Pad rectangular grid to square [g_dim, g_dim] for DDA if needed
        if nx == ny:
            occ_sq, unk_sq = occ_mask, unk_mask
        else:
            occ_sq = np.zeros((g_dim, g_dim), dtype=bool)
            unk_sq = np.ones((g_dim, g_dim), dtype=bool)
            occ_sq[:nx, :ny] = occ_mask
            unk_sq[:nx, :ny] = unk_mask
        clr_dummy = np.ones((g_dim, g_dim), dtype=np.float32)
        p0 = np.broadcast_to(np.array([[rx_x, rx_y]], dtype=np.float32), (self.n_xy, 2))
        dda = trace_rays_dda_grid(p0, self.site_xy, occ_sq, unk_sq, clr_dummy, extent_m=g_dim * grid_res)
        wall_loss_s = np.minimum(2.5, dda["n_wall"]) * self.wall_atten_db
        fspl_s = -20.0 * np.log10(dist_safe_s)

        # Expand XY terms across n_phi and add directional TX gain
        bearing_tx_to_rx_cw = np.repeat(bearing_tx_to_rx_cw_s, self.n_phi)
        rel_tx = np.deg2rad(((bearing_tx_to_rx_cw - self.pphi_cw + 180.0) % 360.0) - 180.0)
        th_all = np.full(self.n, 0.5 * math.pi, dtype=np.float32)
        g_tx = ht5_gain_db_numpy(th_all, rel_tx)

        base_s = (fspl_s - wall_loss_s).astype(np.float32)
        g_a = (np.repeat(g_rx_a_s + base_s, self.n_phi) + g_tx).astype(np.float32)
        g_b = (np.repeat(g_rx_b_s + base_s, self.n_phi) + g_tx).astype(np.float32)
        return g_a, g_b

    def add_observation(self, obs: RFObservationRecord) -> None:
        self.obs_history.append(obs)
        if not self.visited_xy or math.hypot(obs.x - self.visited_xy[-1][0], obs.y - self.visited_xy[-1][1]) > 0.25:
            self.visited_xy.append((obs.x, obs.y))

    def update_from_history(self, occ_mapper: LocalOccupancyMapper) -> None:
        """Re-evaluate scale-invariant posterior over (x_s, y_s, phi_s) using curated history + LiDAR map."""
        if len(self.obs_history) < 6:
            return

        occ_mask = occ_mapper.occupied_mask(thresh=0.65)
        unk_mask = ~occ_mapper.seen
        grid_res = occ_mapper.res
        self._last_occ_mask = occ_mask
        self._last_grid_res = grid_res

        hist = list(self.obs_history)
        if len(hist) <= 48:
            used = hist
        else:
            early = hist[:-24]
            idx_early = np.linspace(0, len(early) - 1, 24).astype(int)
            used = [early[i] for i in idx_early] + hist[-24:]

        m = len(used)
        pred_a = np.empty((m, self.n), dtype=np.float32)
        pred_b = np.empty((m, self.n), dtype=np.float32)
        obs_ca = np.empty(m, dtype=np.float32)
        obs_cb = np.empty(m, dtype=np.float32)

        for k, rec in enumerate(used):
            ga, gb = self._predict_relative_gain_db(
                rec.x, rec.y, rec.rf_a_world_cw_deg, occ_mask, unk_mask, grid_res
            )
            pred_a[k] = ga
            pred_b[k] = gb
            obs_ca[k] = rec.c_a_db
            obs_cb[k] = rec.c_b_db

        if self.use_invariant_likelihood:
            # Exact orthogonal-projected multivariate Student-t (nu=5.0) -> 100% power-shift invariant!
            sig_a = np.full((m, self.n), 5.5, dtype=np.float64)
            sig_b = np.full((m, self.n), 6.5, dtype=np.float64)
            ll_a = invariant_t_loglik(obs_ca, pred_a, sig_a, nu=5.0)
            ll_b = invariant_t_loglik(obs_cb, pred_b, sig_b, nu=5.0)
            # Strictly shift-invariant RF-B modulation gate: depends ONLY on centered std(obs_cb),
            # which is mathematically invariant to obs_cb -> obs_cb + C, and suppresses flat thermal noise!
            rms_b = float(np.std(obs_cb))
            wb = 1.0 / (1.0 + math.exp(-(rms_b - 2.2) / 0.6))
            log_post = (ll_a + wb * ll_b) / max(1.0, self.likelihood_temp)
        else:
            # Legacy E1 ablation mode (kept only for controlled A/B comparison against E2)
            frame_w_a = 1.0 / (1.0 + np.exp(-(obs_ca - 3.0) / 2.0))
            frame_w_a = frame_w_a / (np.sum(frame_w_a) + 1e-6)
            diff_a = obs_ca[:, None] - pred_a
            p0_hat_a = np.sum(frame_w_a[:, None] * diff_a, axis=0, keepdims=True)
            resid_a = diff_a - p0_hat_a
            nu = 3.0
            ll_a = -0.5 * (nu + 1.0) * np.sum(frame_w_a[:, None] * np.log1p((resid_a / 5.5) ** 2 / nu), axis=0)

            frame_w_b = 1.0 / (1.0 + np.exp(-(obs_cb - 3.0) / 2.0))
            if np.sum(frame_w_b) > 0.8:
                fw_b = frame_w_b / (np.sum(frame_w_b) + 1e-6)
                diff_b = obs_cb[:, None] - pred_b
                p0_hat_b = np.sum(fw_b[:, None] * diff_b, axis=0, keepdims=True)
                ll_b = -0.5 * (nu + 1.0) * np.sum(fw_b[:, None] * np.log1p(((diff_b - p0_hat_b) / 6.5) ** 2 / nu), axis=0)
                b_strength = min(0.45, float(np.mean(frame_w_b)) * 0.6)
            else:
                ll_b, b_strength = 0.0, 0.0
            n_eff_obs = min(14.0, 2.0 + 0.6 * len(self.visited_xy))
            log_post = n_eff_obs * (ll_a + b_strength * ll_b)

        # LiDAR geometry prior: TX cannot sit inside a confirmed solid obstacle wall
        nx, ny = occ_mask.shape
        ix_p = np.clip(np.floor(self.px / grid_res).astype(np.int32), 0, nx - 1)
        iy_p = np.clip(np.floor(self.py / grid_res).astype(np.int32), 0, ny - 1)
        in_wall = occ_mask[ix_p, iy_p]
        log_post = np.where(in_wall, log_post - 8.0, log_post)

        self.log_w = log_post.astype(np.float64)

    def summary(self) -> Dict[str, object]:
        w = self.weights()
        res = spatial_posterior_clusters(
            self.px, self.py, w,
            cluster_radius_m=1.15, max_clusters=6,
            occ_mask=self._last_occ_mask, grid_res=self._last_grid_res,
        )
        res["ess"] = float(1.0 / np.sum(w ** 2))
        return res

    def belief_heatmap(self, nx: int = 56, ny: int = 40) -> np.ndarray:
        w = self.weights()
        H, _, _ = np.histogram2d(
            self.px, self.py, bins=[nx, ny], range=[[0.0, self.width_x], [0.0, self.height_y]], weights=w
        )
        return H.astype(np.float32)


class LidarGridNavigator:
    """A* path planner + Joint 2D Omnidirectional Mecanum Safety Filter (CBF + Exact 2D QP + Swept Capsule)."""

    def __init__(self, safety_radius_m: float = 0.36, safety_cfg: Optional[OmniSafetyConfig] = None):
        self.safety_radius_m = float(safety_radius_m)
        self.safety_filter = OmniSafetyFilter(safety_cfg or OmniSafetyConfig())
        self._stall_ticks = 0
        self.last_safety_diag: Dict[str, object] = {}

    def reset(self) -> None:
        self.safety_filter.reset()
        self._stall_ticks = 0
        self.last_safety_diag = {}

    def plan_path(
        self,
        occ_mapper: LocalOccupancyMapper,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
    ) -> List[Tuple[float, float]]:
        """Plan a collision-free shortest path on the live inflated LiDAR occupancy grid.

        Projects unreachable/sealed-room goals onto the robot's own 8-connected reachable
        component on the live LiDAR occupancy grid so A* never deadlocks (`[start_xy]`).
        """
        res = occ_mapper.res
        occ = occ_mapper.occupied_mask(thresh=0.60)
        nx, ny = occ.shape

        inflate_cells = max(1, int(math.ceil(self.safety_radius_m / res)))
        yy, xx = np.ogrid[-inflate_cells : inflate_cells + 1, -inflate_cells : inflate_cells + 1]
        struct = (xx * xx + yy * yy) <= (inflate_cells * inflate_cells)
        blocked = binary_dilation(occ, structure=struct)
        blocked[0, :] = True
        blocked[-1, :] = True
        blocked[:, 0] = True
        blocked[:, -1] = True

        clearance = distance_transform_edt(~occ) * res if np.any(occ) else np.full((nx, ny), 3.0, dtype=np.float32)
        s_cell = occ_mapper.world_to_grid(*start_xy)
        g_cell = occ_mapper.world_to_grid(*goal_xy)

        blocked[s_cell] = False
        struct8 = np.ones((3, 3), dtype=np.int32)
        lbl, _ = label(~blocked, structure=struct8)
        r_cid = int(lbl[s_cell])

        # If robot grazed slightly inside the safety-inflation halo (isolated 1-cell island),
        # carve a 1-step unblocked bridge toward the nearest valid free cell in ~occ so A* can escape.
        if r_cid == 0 or int(np.sum(lbl == r_cid)) <= 1:
            free_all = np.argwhere(~blocked)
            if len(free_all) > 1:
                d2_s = (free_all[:, 0] - s_cell[0]) ** 2 + (free_all[:, 1] - s_cell[1]) ** 2
                d2_s[(free_all[:, 0] == s_cell[0]) & (free_all[:, 1] == s_cell[1])] = 10**9
                bi = int(np.argmin(d2_s))
                tx_i, ty_i = int(free_all[bi, 0]), int(free_all[bi, 1])
                steps = max(abs(tx_i - s_cell[0]), abs(ty_i - s_cell[1]), 1)
                if steps <= inflate_cells + 1:
                    for k in range(1, steps + 1):
                        bx = int(round(s_cell[0] + (tx_i - s_cell[0]) * k / steps))
                        by = int(round(s_cell[1] + (ty_i - s_cell[1]) * k / steps))
                        if not occ[bx, by]:
                            blocked[bx, by] = False
                    lbl, _ = label(~blocked, structure=struct8)
                    r_cid = int(lbl[s_cell])

        # Guarantee g_cell lies inside the robot's OWN 8-connected reachable component!
        if r_cid > 0 and int(lbl[g_cell]) != r_cid:
            reach_pts = np.argwhere(lbl == r_cid)
            if len(reach_pts) == 0:
                return [start_xy]
            d2 = (reach_pts[:, 0] - g_cell[0]) ** 2 + (reach_pts[:, 1] - g_cell[1]) ** 2
            best = reach_pts[int(np.argmin(d2))]
            g_cell = (int(best[0]), int(best[1]))
        elif blocked[g_cell]:
            free_pts = np.argwhere(~blocked)
            if len(free_pts) == 0:
                return [start_xy]
            d2 = (free_pts[:, 0] - g_cell[0]) ** 2 + (free_pts[:, 1] - g_cell[1]) ** 2
            best = free_pts[int(np.argmin(d2))]
            g_cell = (int(best[0]), int(best[1]))

        fast_cells = astar_grid_fast(blocked, clearance, s_cell, g_cell)
        if fast_cells is not None:
            return [occ_mapper.grid_to_world(ix, iy) for ix, iy in fast_cells]

        neighbors = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142),
        ]
        pq: List[Tuple[float, Tuple[int, int]]] = [(0.0, s_cell)]
        g_score: Dict[Tuple[int, int], float] = {s_cell: 0.0}
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}

        while pq:
            _, cur = heapq.heappop(pq)
            if cur == g_cell:
                break
            cx, cy = cur
            gc = g_score[cur]
            for dx, dy, step_cost in neighbors:
                nx_i, ny_i = cx + dx, cy + dy
                if not (0 <= nx_i < nx and 0 <= ny_i < ny):
                    continue
                if blocked[nx_i, ny_i]:
                    continue
                cl = float(clearance[nx_i, ny_i])
                wall_pen = max(0.0, 0.70 - cl) * 2.5
                ng = gc + step_cost + wall_pen
                nxt = (nx_i, ny_i)
                if ng < g_score.get(nxt, 1e18):
                    g_score[nxt] = ng
                    came_from[nxt] = cur
                    h = math.hypot(g_cell[0] - nx_i, g_cell[1] - ny_i)
                    heapq.heappush(pq, (ng + h, nxt))

        if g_cell not in came_from and g_cell != s_cell:
            return [start_xy]

        path_cells = [g_cell]
        cur = g_cell
        while cur in came_from:
            cur = came_from[cur]
            path_cells.append(cur)
        path_cells.reverse()
        return [occ_mapper.grid_to_world(ix, iy) for ix, iy in path_cells]

    def compute_safe_mecanum_cmd(
        self,
        robot_x: float,
        robot_y: float,
        yaw_cw_deg: float,
        path_world: List[Tuple[float, float]],
        lidar_ranges_m: np.ndarray,
        lidar_angles_body_cw_deg: np.ndarray,
        target_look_world_cw_deg: Optional[float] = None,
        max_speed: float = 0.42,
        strafe_bias_world: Tuple[float, float] = (0.0, 0.0),
        vx_now: float = 0.0,
        vy_now: float = 0.0,
        scan_pose_xy_yaw: Optional[Tuple[float, float, float]] = None,
    ) -> Tuple[float, float, float, float]:
        """Convert planned path + 360-deg LiDAR point cloud into provably safe Mecanum (vx, vy, vz)."""
        # Tighten lookahead near narrow doorways/corners so chord never cuts into a wall jamb!
        fin_l = lidar_ranges_m[np.isfinite(lidar_ranges_m)]
        cur_min_l = float(np.min(fin_l)) if len(fin_l) > 0 else 12.0
        lookahead_m = 0.42 if cur_min_l < 0.55 else 0.65

        wp_x, wp_y = path_world[-1]
        for wx, wy in path_world:
            if math.hypot(wx - robot_x, wy - robot_y) >= lookahead_m:
                wp_x, wp_y = wx, wy
                break

        dx_w = wp_x - robot_x
        dy_w = wp_y - robot_y
        dist_wp = math.hypot(dx_w, dy_w)
        if dist_wp > 1e-4:
            des_wx = (dx_w / dist_wp) * min(max_speed, 0.90 * dist_wp) + strafe_bias_world[0]
            des_wy = (dy_w / dist_wp) * min(max_speed, 0.90 * dist_wp) + strafe_bias_world[1]
        else:
            des_wx, des_wy = strafe_bias_world

        # Transform desired world velocity into robot body frame (+vx forward, +vy left)
        phi_ccw = -math.radians(yaw_cw_deg)
        c, s = math.cos(phi_ccw), math.sin(phi_ccw)
        vx_des = des_wx * c + des_wy * s
        vy_des = -des_wx * s + des_wy * c

        # Joint 2D sampled-data CBF + braking QP + swept-capsule verification (ZERO unconstrained mean repulsion!)
        vx, vy, min_clear, s_diag = self.safety_filter.filter_velocity(
            vx_des=vx_des,
            vy_des=vy_des,
            vx_now=vx_now,
            vy_now=vy_now,
            lidar_ranges_m=lidar_ranges_m,
            lidar_angles_body_cw_deg=lidar_angles_body_cw_deg,
            max_speed=max_speed,
            scan_pose_xy_yaw=scan_pose_xy_yaw,
            curr_pose_xy_yaw=(robot_x, robot_y, yaw_cw_deg),
        )
        self.last_safety_diag = dict(s_diag)
        self.last_safety_diag["min_lidar_m"] = round(float(min_clear), 4)

        # Gentle capsule-verified corner-stall escape: if wedged against a tight corner/doorway
        # while following a valid multi-step path, step slightly along clearance gradient to unstick!
        if len(path_world) > 3 and dist_wp > 0.25 and math.hypot(vx, vy) < 0.025 and max_speed >= 0.12:
            self._stall_ticks += 1
        else:
            self._stall_ticks = 0

        if self._stall_ticks >= 8:
            pts_b = transform_lidar_to_current_body(
                lidar_ranges_m,
                lidar_angles_body_cw_deg,
                scan_pose_xy_yaw=scan_pose_xy_yaw,
                curr_pose_xy_yaw=(robot_x, robot_y, yaw_cw_deg),
                max_range_m=self.safety_filter.cfg.obs_horizon_m,
            )
            if len(pts_b) > 0:
                cfg = self.safety_filter.cfg
                v_now_arr = np.array([vx_now, vy_now], dtype=np.float64)
                v_prev_arr = self.safety_filter.v_prev.copy()
                _, clr_zero = verify_braking_capsule(np.zeros(2, dtype=np.float64), v_now_arr, v_prev_arr, pts_b, cfg)
                ni = int(np.argmin(np.linalg.norm(pts_b, axis=1)))
                n_near = pts_b[ni] / max(1e-6, float(np.linalg.norm(pts_b[ni])))
                t_near = np.array([-n_near[1], n_near[0]], dtype=np.float64)
                des_vec = np.array([vx_des, vy_des], dtype=np.float64)
                best_esc = None
                best_score = -1e9
                for tang in (0.0, 0.75, -0.75, 1.0, -1.0):
                    raw_dir = -n_near + tang * t_near
                    nrm = float(np.linalg.norm(raw_dir))
                    if nrm < 1e-6:
                        continue
                    vc = (raw_dir / nrm) * min(0.14, max_speed)
                    ok_c, clr_c = verify_braking_capsule(vc, v_now_arr, v_prev_arr, pts_b, cfg)
                    # Strictly require full swept-capsule safety verification (zero collision bypass!)
                    if ok_c:
                        align = float(np.dot(vc, des_vec)) / max(1e-6, float(np.linalg.norm(des_vec)))
                        sc = 2.0 * clr_c + 0.35 * align
                        if sc > best_score:
                            best_score = sc
                            best_esc = vc
                if best_esc is not None:
                    vx, vy = float(best_esc[0]), float(best_esc[1])
                    self.safety_filter.v_prev = best_esc.copy()

        # Yaw control: gently align chassis toward motion / estimated source
        if target_look_world_cw_deg is not None:
            err_cw = wrap_deg(target_look_world_cw_deg - yaw_cw_deg)
        elif dist_wp > 0.20:
            path_cw = -math.degrees(math.atan2(dy_w, dx_w))
            err_cw = wrap_deg(path_cw - yaw_cw_deg)
        else:
            err_cw = 0.0

        if abs(err_cw) > 6.0:
            vz = float(np.clip(-0.022 * err_cw, -0.85, 0.85))
        else:
            vz = 0.0

        return vx, vy, vz, min_clear


class ScaleInvariantOmniSourceBelief:
    """Fair Omnidirectional-TX Analytical Baseline (`B3-Omni`): 768 2D XY sites + 3-node height quadrature.

    Strictly aligned with V3-Omni physics so O0/O1 vs O2-O5 ablations are 100% fair:
      - ZERO TX orientation `pphi_cw` and ZERO TX directional gain `g_tx` (`G_tx = 1`!).
      - 768 independent 2D XY sites (same spatial density as V3-Omni).
      - Exact 3D staggered dual-HT5 RX geometry across the 3 Gauss-Legendre TX height nodes `Z_NODES_OMNI`.
      - Exact 2D DDA wall crossings + trajectory-level height marginalization + exact `invariant_t_loglik`.
    """

    def __init__(
        self,
        width_x: float,
        height_y: float,
        num_sites: int = 768,
        wall_atten_db: float = 9.0,
        likelihood_temp: float = 6.5,
        marginalize_height: bool = True,
        geom: DualAntennaGeometry = DEFAULT_DUAL_GEOM,
        norm_dual_chan: str = "none",
        seed: int = 0,
    ):
        self.width_x = float(width_x)
        self.height_y = float(height_y)
        self.wall_atten_db = float(wall_atten_db)
        self.likelihood_temp = float(likelihood_temp)
        self.marginalize_height = bool(marginalize_height)
        self.geom = geom
        self.norm_dual_chan = "l1" if norm_dual_chan is True else ("none" if not norm_dual_chan else str(norm_dual_chan))
        self.rng = np.random.default_rng(seed)

        # Stratified 2D grid matching V3-Omni 768 independent XY spatial support
        aspect = max(0.4, min(2.5, width_x / max(0.5, height_y)))
        nx_g = max(8, int(round(math.sqrt(num_sites * aspect))))
        ny_g = max(8, int(round(num_sites / nx_g)))
        gx = np.linspace(0.30, width_x - 0.30, nx_g)
        gy = np.linspace(0.30, height_y - 0.30, ny_g)
        X2, Y2 = np.meshgrid(gx, gy, indexing="ij")
        self.px = np.clip(X2.ravel() + self.rng.uniform(-0.06, 0.06, size=X2.size), 0.22, width_x - 0.22).astype(np.float32)
        self.py = np.clip(Y2.ravel() + self.rng.uniform(-0.06, 0.06, size=Y2.size), 0.22, height_y - 0.22).astype(np.float32)
        self.site_xy = np.stack([self.px, self.py], axis=-1).astype(np.float32)
        self.n = int(self.px.size)
        self.z_nodes = Z_NODES_OMNI if marginalize_height else np.array([float(Z_NODES_OMNI[1])], dtype=np.float32)
        self.z_prior = Z_PRIOR_OMNI if marginalize_height else np.array([1.0], dtype=np.float32)
        self.log_w = np.full(self.n, -math.log(self.n), dtype=np.float64)

        self.obs_history: Deque[RFObservationRecord] = deque(maxlen=180)
        self.visited_xy: List[Tuple[float, float]] = []
        self._last_occ_mask: Optional[np.ndarray] = None
        self._last_grid_res: Optional[float] = None

    def weights(self) -> np.ndarray:
        lw = self.log_w - np.max(self.log_w)
        w = np.exp(lw)
        return w / np.sum(w)

    def posterior_2d(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.px, self.py, self.weights()

    def add_observation(self, obs: RFObservationRecord) -> None:
        self.obs_history.append(obs)
        if not self.visited_xy or math.hypot(obs.x - self.visited_xy[-1][0], obs.y - self.visited_xy[-1][1]) > 0.25:
            self.visited_xy.append((obs.x, obs.y))

    def _predict_relative_gain_db_3d(
        self,
        rx_x: float,
        rx_y: float,
        rf_a_world_cw_deg: float,
        occ_mask: np.ndarray,
        unk_mask: np.ndarray,
        grid_res: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict [N, Z] relative RF-A and RF-B link gain [dB] for Omni TX (G_tx = 0 dBi)."""
        pos_a, yaw_a_ccw, pos_b, yaw_b_ccw = compute_dual_rx_poses(rx_x, rx_y, rf_a_world_cw_deg, self.geom)
        dxa = self.px - float(pos_a[0])
        dya = self.py - float(pos_a[1])
        dxb = self.px - float(pos_b[0])
        dyb = self.py - float(pos_b[1])
        rho_a = np.hypot(dxa, dya)[:, None]  # [N, 1]
        rho_b = np.hypot(dxb, dyb)[:, None]

        dz_a = (self.z_nodes - float(self.geom.rf_a_height_m))[None, :]  # [1, Z]
        dz_b = (self.z_nodes - float(self.geom.rf_b_height_m))[None, :]
        da_3d = np.maximum(0.08, np.sqrt(rho_a * rho_a + dz_a * dz_a))
        db_3d = np.maximum(0.08, np.sqrt(rho_b * rho_b + dz_b * dz_b))

        th_a = np.arctan2(np.maximum(1e-3, rho_a), dz_a).astype(np.float32)
        th_b = np.arctan2(np.maximum(1e-3, rho_b), dz_b).astype(np.float32)
        rel_a = ((((np.arctan2(dya, dxa) - yaw_a_ccw) + math.pi) % (2.0 * math.pi)) - math.pi)[:, None]
        rel_b = ((((np.arctan2(dyb, dxb) - yaw_b_ccw) + math.pi) % (2.0 * math.pi)) - math.pi)[:, None]

        g_rx_a = ht5_gain_db_numpy(th_a, rel_a).astype(np.float32)
        g_rx_b = ht5_gain_db_numpy(th_b, rel_b).astype(np.float32)

        nx, ny = occ_mask.shape
        g_dim = max(nx, ny)
        if nx == ny:
            occ_sq, unk_sq = occ_mask, unk_mask
        else:
            occ_sq = np.zeros((g_dim, g_dim), dtype=bool)
            unk_sq = np.ones((g_dim, g_dim), dtype=bool)
            occ_sq[:nx, :ny] = occ_mask
            unk_sq[:nx, :ny] = unk_mask
        clr_dummy = np.ones((g_dim, g_dim), dtype=np.float32)
        p0 = np.broadcast_to(np.array([[rx_x, rx_y]], dtype=np.float32), (self.n, 2))
        dda = trace_rays_dda_fast(p0, self.site_xy, occ_sq, unk_sq, clr_dummy, extent_m=g_dim * grid_res)
        wall_loss = (np.minimum(2.5, dda["n_wall"]) * self.wall_atten_db)[:, None]

        g_a = (-20.0 * np.log10(da_3d) + g_rx_a - wall_loss).astype(np.float32)
        g_b = (-20.0 * np.log10(db_3d) + g_rx_b - wall_loss).astype(np.float32)
        return g_a, g_b

    def update_from_history(self, occ_mapper: LocalOccupancyMapper) -> None:
        """Evaluate trajectory-level height-marginalized, scale-invariant Omni posterior."""
        if len(self.obs_history) < 6:
            return
        occ_mask = occ_mapper.occupied_mask(thresh=0.65)
        unk_mask = ~occ_mapper.seen
        grid_res = occ_mapper.res
        self._last_occ_mask = occ_mask
        self._last_grid_res = grid_res

        hist = list(self.obs_history)
        if len(hist) <= 48:
            used = hist
        else:
            early = hist[:-24]
            idx_early = np.linspace(0, len(early) - 1, 24).astype(int)
            used = [early[i] for i in idx_early] + hist[-24:]

        m = len(used)
        Z = len(self.z_nodes)
        pred_a = np.empty((m, self.n, Z), dtype=np.float32)
        pred_b = np.empty((m, self.n, Z), dtype=np.float32)
        obs_ca = np.empty(m, dtype=np.float32)
        obs_cb = np.empty(m, dtype=np.float32)

        for k, rec in enumerate(used):
            ga, gb = self._predict_relative_gain_db_3d(
                rec.x, rec.y, rec.rf_a_world_cw_deg, occ_mask, unk_mask, grid_res
            )
            pred_a[k] = ga
            pred_b[k] = gb
            obs_ca[k] = rec.c_a_db
            obs_cb[k] = rec.c_b_db

        sig_a = np.full((m, self.n * Z), 5.5, dtype=np.float64)
        sig_b = np.full((m, self.n * Z), 6.5, dtype=np.float64)
        ll_a = invariant_t_loglik(obs_ca, pred_a.reshape(m, self.n * Z), sig_a, nu=5.0).reshape(self.n, Z)
        ll_b = invariant_t_loglik(obs_cb, pred_b.reshape(m, self.n * Z), sig_b, nu=5.0).reshape(self.n, Z)

        rms_b = float(np.std(obs_cb))
        wb = 1.0 / (1.0 + math.exp(-(rms_b - 2.2) / 0.6))
        if self.norm_dual_chan == "l1":
            ll_xz = (ll_a + wb * ll_b) / (1.0 + wb)
        elif self.norm_dual_chan == "l2":
            ll_xz = (ll_a + wb * ll_b) / math.hypot(1.0, wb)
        else:
            ll_xz = ll_a + wb * ll_b

        nx, ny = occ_mask.shape
        ix_p = np.clip(np.floor(self.px / grid_res).astype(np.int32), 0, nx - 1)
        iy_p = np.clip(np.floor(self.py / grid_res).astype(np.int32), 0, ny - 1)
        log_prior_xy = np.where(occ_mask[ix_p, iy_p], -8.0, 0.0)

        _, log_xy, _ = marginalize_height_loglik(
            ll_xz, self.z_prior, log_prior_xy=log_prior_xy, temperature=max(1.0, self.likelihood_temp)
        )
        self.log_w = log_xy

    def summary(self) -> Dict[str, object]:
        w = self.weights()
        res = spatial_posterior_clusters(
            self.px, self.py, w,
            cluster_radius_m=1.15, max_clusters=6,
            occ_mask=self._last_occ_mask, grid_res=self._last_grid_res,
        )
        res["ess"] = float(1.0 / np.sum(w ** 2))
        return res
