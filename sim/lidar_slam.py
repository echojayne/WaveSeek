"""2D LiDAR Correlative Scan Matcher (Likelihood-Field Local SLAM) for Mecanum Drift Elimination.

Corrects wheel-slip and IMU gyro-drift odometry purely from 5.5 Hz RPLIDAR A1 scans + local
occupancy map — ZERO ground-truth pose access!
"""

from __future__ import annotations

import math
from typing import Tuple
import numpy as np
from scipy.ndimage import gaussian_filter

from sim.gimbal_mecanum import wrap_deg
from sim.lidar_sim import LocalOccupancyMapper


class LidarScanMatcher:
    """Coarse-to-fine 2D correlative scan-to-map matcher against a live LocalOccupancyMapper."""

    def __init__(
        self,
        sigma_cells: float = 1.2,
        search_xy_m: float = 0.24,
        search_yaw_deg: float = 6.0,
    ):
        self.sigma_cells = float(sigma_cells)
        self.search_xy_m = float(search_xy_m)
        self.search_yaw_deg = float(search_yaw_deg)
        self.initialized = False
        self.est_x = 0.0
        self.est_y = 0.0
        self.est_yaw_cw = 0.0
        self._last_odom_x = 0.0
        self._last_odom_y = 0.0
        self._last_odom_yaw_cw = 0.0

    def reset(self, x0: float, y0: float, yaw0_cw_deg: float) -> None:
        """Initialize local SLAM frame at robot startup (0,0,0 or known initial local frame)."""
        self.est_x = float(x0)
        self.est_y = float(y0)
        self.est_yaw_cw = wrap_deg(yaw0_cw_deg)
        self._last_odom_x = float(x0)
        self._last_odom_y = float(y0)
        self._last_odom_yaw_cw = wrap_deg(yaw0_cw_deg)
        self.initialized = False

    def predict_from_odom(self, odom_x: float, odom_y: float, odom_yaw_cw: float) -> Tuple[float, float, float]:
        """Propagate estimated pose by incremental noisy odometry between LiDAR scans."""
        dx_o = odom_x - self._last_odom_x
        dy_o = odom_y - self._last_odom_y
        dyaw_cw = wrap_deg(odom_yaw_cw - self._last_odom_yaw_cw)

        # Rotate odometry displacement from odom-frame heading into scan-matched heading
        delta_heading_ccw = -math.radians(wrap_deg(self.est_yaw_cw - self._last_odom_yaw_cw))
        c, s = math.cos(delta_heading_ccw), math.sin(delta_heading_ccw)
        self.est_x += dx_o * c - dy_o * s
        self.est_y += dx_o * s + dy_o * c
        self.est_yaw_cw = wrap_deg(self.est_yaw_cw + dyaw_cw)

        self._last_odom_x = float(odom_x)
        self._last_odom_y = float(odom_y)
        self._last_odom_yaw_cw = wrap_deg(odom_yaw_cw)
        return self.est_x, self.est_y, self.est_yaw_cw

    def update(
        self,
        occ_mapper: LocalOccupancyMapper,
        ranges_m: np.ndarray,
        angles_body_cw_deg: np.ndarray,
        odom_x: float,
        odom_y: float,
        odom_yaw_cw: float,
    ) -> Tuple[float, float, float]:
        """Propagate by odometry, refine pose via 2-stage correlative LiDAR matching, and update map."""
        self.predict_from_odom(odom_x, odom_y, odom_yaw_cw)

        if not self.initialized:
            occ_mapper.update(self.est_x, self.est_y, self.est_yaw_cw, ranges_m, angles_body_cw_deg)
            self.initialized = True
            return self.est_x, self.est_y, self.est_yaw_cw

        # Subsample every 3rd valid ray (~100-120 endpoints) for <2 ms scan matching
        valid = np.isfinite(ranges_m) & (ranges_m < 10.5)
        idx = np.flatnonzero(valid)[::3]
        if len(idx) >= 20:
            r_sub = ranges_m[idx]
            ang_sub_cw = angles_body_cw_deg[idx]

            # Build smooth likelihood field from current occupied cells
            occ = occ_mapper.occupied_mask(thresh=0.60).astype(np.float32)
            if np.sum(occ) >= 15:
                lfield = gaussian_filter(occ, sigma=self.sigma_cells)
                res = occ_mapper.res
                nx, ny = lfield.shape

                def score_candidates(cx: float, cy: float, cyaw: float, dxs: np.ndarray, dys: np.ndarray, dyaws: np.ndarray, prior_w: float):
                    best_score = -1e18
                    best_pose = (cx, cy, cyaw)
                    for dyaw in dyaws:
                        yaw_c = wrap_deg(cyaw + float(dyaw))
                        ang_ccw = -np.deg2rad(ang_sub_cw + yaw_c)
                        px0 = r_sub * np.cos(ang_ccw)  # (K,)
                        py0 = r_sub * np.sin(ang_ccw)
                        for dx in dxs:
                            tx = cx + float(dx)
                            ix = np.floor((tx + px0) / res).astype(np.int32)
                            in_x = (ix >= 0) & (ix < nx)
                            for dy in dys:
                                ty = cy + float(dy)
                                iy = np.floor((ty + py0) / res).astype(np.int32)
                                mask = in_x & (iy >= 0) & (iy < ny)
                                if not np.any(mask):
                                    continue
                                match_val = float(np.mean(lfield[ix[mask], iy[mask]]))
                                # Mild Gaussian odometry prior to prevent jumping across symmetric corridors
                                pen = prior_w * (dx * dx + dy * dy + (dyaw / 15.0) ** 2)
                                sc = match_val - pen
                                if sc > best_score:
                                    best_score = sc
                                    best_pose = (tx, ty, yaw_c)
                    return best_pose

                # Stage 1: Coarse search (+-24 cm at 8 cm step, +-6 deg at 2 deg step)
                dxs_c = np.linspace(-self.search_xy_m, self.search_xy_m, 7)
                dys_c = np.linspace(-self.search_xy_m, self.search_xy_m, 7)
                dyaws_c = np.linspace(-self.search_yaw_deg, self.search_yaw_deg, 7)
                bx, by, byaw = score_candidates(self.est_x, self.est_y, self.est_yaw_cw, dxs_c, dys_c, dyaws_c, prior_w=0.18)

                # Stage 2: Fine refinement (+-6 cm at 3 cm step, +-1.5 deg at 0.75 deg step)
                dxs_f = np.linspace(-0.06, 0.06, 5)
                dys_f = np.linspace(-0.06, 0.06, 5)
                dyaws_f = np.linspace(-1.5, 1.5, 5)
                bx, by, byaw = score_candidates(bx, by, byaw, dxs_f, dys_f, dyaws_f, prior_w=0.08)

                self.est_x, self.est_y, self.est_yaw_cw = bx, by, byaw

        occ_mapper.update(self.est_x, self.est_y, self.est_yaw_cw, ranges_m, angles_body_cw_deg)
        return self.est_x, self.est_y, self.est_yaw_cw
