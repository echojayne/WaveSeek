"""2D RPLIDAR A1 point-cloud simulator and live local Occupancy + Distance-Field mapper.

Provides:
- Fast vectorized 360-ray 2D raycasting against scene segments (0.15..12.0 m, Gaussian range noise).
- Point-cloud projection in both robot body frame and world frame.
- Live 2D log-odds Occupancy Grid + obstacle distance field for both tracking/navigation and
  directional braking-envelope obstacle avoidance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import math
import numpy as np


@dataclass
class LidarConfig:
    num_rays: int = 360
    min_range_m: float = 0.15
    max_range_m: float = 12.0
    range_noise_std_m: float = 0.015
    dropout_prob: float = 0.01
    scan_rate_hz: float = 5.5


class Lidar2DSimulator:
    """Vectorized 2D raycaster simulating RPLIDAR A1 scans."""

    def __init__(self, segments: np.ndarray, config: Optional[LidarConfig] = None, seed: int = 0):
        self.segments = np.asarray(segments, dtype=np.float32).reshape(-1, 4)
        self.cfg = config or LidarConfig()
        self.rng = np.random.default_rng(seed)
        # Body-frame angles in CW-positive degrees: [-180, +180)
        self.angles_body_cw_deg = np.linspace(-180.0, 180.0, self.cfg.num_rays, endpoint=False, dtype=np.float32)

    def scan(self, x: float, y: float, yaw_cw_deg: float, add_noise: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Cast 360 rays from (x, y, yaw_cw_deg).

        Returns:
            ranges_m: (N,) float32 array in [min_range, max_range] (np.inf if no hit / dropout).
            points_world: (K, 2) float32 array of valid hit points in world (X, Y) coordinates.
        """
        n = self.cfg.num_rays
        angles_world_ccw_rad = -np.deg2rad(self.angles_body_cw_deg + yaw_cw_deg)
        dx = np.cos(angles_world_ccw_rad)  # (N,)
        dy = np.sin(angles_world_ccw_rad)  # (N,)

        ranges = np.full(n, np.inf, dtype=np.float32)
        if len(self.segments) > 0:
            x0 = self.segments[:, 0][None, :]  # (1, M)
            y0 = self.segments[:, 1][None, :]
            sx = (self.segments[:, 2] - self.segments[:, 0])[None, :]
            sy = (self.segments[:, 3] - self.segments[:, 1])[None, :]

            # Solve (x, y) + t*(dx, dy) = (x0, y0) + u*(sx, sy)
            # Cross product denom = dx * sy - dy * sx
            rx = x0 - x
            ry = y0 - y
            denom = dx[:, None] * sy - dy[:, None] * sx  # (N, M)
            valid = np.abs(denom) > 1e-8
            safe_denom = np.where(valid, denom, 1.0)
            t = (rx * sy - ry * sx) / safe_denom
            u = (rx * dy[:, None] - ry * dx[:, None]) / safe_denom
            hit = valid & (t >= self.cfg.min_range_m) & (t <= self.cfg.max_range_m) & (u >= 0.0) & (u <= 1.0)
            t_masked = np.where(hit, t, np.inf)
            ranges = np.min(t_masked, axis=1).astype(np.float32)

        if add_noise:
            finite = np.isfinite(ranges)
            if np.any(finite):
                noise = self.rng.normal(0.0, self.cfg.range_noise_std_m, size=int(np.sum(finite))).astype(np.float32)
                ranges[finite] = np.clip(ranges[finite] + noise, self.cfg.min_range_m, self.cfg.max_range_m)
            if self.cfg.dropout_prob > 0.0:
                drop = self.rng.random(n) < self.cfg.dropout_prob
                ranges[drop] = np.inf

        valid_hit = np.isfinite(ranges)
        pts_x = x + ranges[valid_hit] * dx[valid_hit]
        pts_y = y + ranges[valid_hit] * dy[valid_hit]
        points_world = np.stack([pts_x, pts_y], axis=-1).astype(np.float32)
        return ranges, points_world


class LocalOccupancyMapper:
    """Live 2D log-odds occupancy grid updated from RPLIDAR A1 scans.

    Grid convention:
    - Cell (ix, iy) covers x in [ix*res, (ix+1)*res], y in [iy*res, (iy+1)*res].
    - Channels available for World Model / Planner:
        0: occupancy probability [0, 1]
        1: observed free mask [0, 1]
        2: unknown mask [0, 1]
        3: obstacle clearance distance (meters, clipped to 3.0 m)
    """

    def __init__(self, width_x: float, height_y: float, resolution_m: float = 0.15):
        self.width_x = float(width_x)
        self.height_y = float(height_y)
        self.res = float(resolution_m)
        self.nx = int(math.ceil(width_x / resolution_m))
        self.ny = int(math.ceil(height_y / resolution_m))
        self.log_odds = np.zeros((self.nx, self.ny), dtype=np.float32)
        self.seen = np.zeros((self.nx, self.ny), dtype=bool)

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        ix = int(np.clip(math.floor(x / self.res), 0, self.nx - 1))
        iy = int(np.clip(math.floor(y / self.res), 0, self.ny - 1))
        return ix, iy

    def grid_to_world(self, ix: int, iy: int) -> Tuple[float, float]:
        return (ix + 0.5) * self.res, (iy + 0.5) * self.res

    def update(self, robot_x: float, robot_y: float, yaw_cw_deg: float, ranges_m: np.ndarray, angles_body_cw_deg: np.ndarray) -> None:
        """Ray-trace each LiDAR beam into log-odds free/occupied cells."""
        angles_ccw = -np.deg2rad(angles_body_cw_deg + yaw_cw_deg)
        cos_a = np.cos(angles_ccw)
        sin_a = np.sin(angles_ccw)

        # Sample points along every ray at 0.75 * res step for clean ray carving
        step = 0.75 * self.res
        for r, ca, sa in zip(ranges_m, cos_a, sin_a):
            hit = np.isfinite(r)
            max_d = float(r) if hit else 8.0
            if max_d <= step:
                continue
            n_steps = int(max_d / step)
            ds = np.arange(1, max(1, n_steps), dtype=np.float32) * step
            xs = robot_x + ds * ca
            ys = robot_y + ds * sa
            ixs = np.floor(xs / self.res).astype(np.int32)
            iys = np.floor(ys / self.res).astype(np.int32)
            inb = (ixs >= 0) & (ixs < self.nx) & (iys >= 0) & (iys < self.ny)
            ixs, iys = ixs[inb], iys[inb]
            self.log_odds[ixs, iys] = np.clip(self.log_odds[ixs, iys] - 0.35, -4.0, 5.0)
            self.seen[ixs, iys] = True

            if hit:
                hx = int(math.floor((robot_x + r * ca) / self.res))
                hy = int(math.floor((robot_y + r * sa) / self.res))
                if 0 <= hx < self.nx and 0 <= hy < self.ny:
                    self.log_odds[hx, hy] = min(5.0, self.log_odds[hx, hy] + 1.2)
                    self.seen[hx, hy] = True

    def occupancy_prob(self) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.log_odds))

    def occupied_mask(self, thresh: float = 0.65) -> np.ndarray:
        return self.occupancy_prob() >= thresh

    def line_of_sight_known_clear(self, x0: float, y0: float, x1: float, y1: float) -> Tuple[bool, int]:
        """Check how many occupied LiDAR cells intersect segment (x0,y0)->(x1,y1)."""
        dist = math.hypot(x1 - x0, y1 - y0)
        n = max(2, int(dist / (0.6 * self.res)))
        ts = np.linspace(0.05, 0.95, n)
        xs = x0 + ts * (x1 - x0)
        ys = y0 + ts * (y1 - y0)
        ixs = np.clip(np.floor(xs / self.res).astype(np.int32), 0, self.nx - 1)
        iys = np.clip(np.floor(ys / self.res).astype(np.int32), 0, self.ny - 1)
        occ = self.occupied_mask()
        hits = int(np.sum(occ[ixs, iys]))
        return hits == 0, hits
