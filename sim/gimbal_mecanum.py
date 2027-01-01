"""Exact Rosmaster X3 Mecanum chassis + Preemptive 1-DOF Pan Gimbal simulator.

Strictly aligned to verified real-robot specs (`configs/real_robot_spec.yaml`):
- Body/World yaw is clockwise-positive (deg); chassis `vz` and IMU `gyro_z` are CCW-positive (rad/s).
- Mecanum velocity limits: vx in [-0.55, 0.55], vy in [-0.40, 0.40], vz in [-1.20, 1.20].
- Accel slew limits: +0.90 / -1.80 m/s^2, angular accel 2.5 rad/s^2, drive heartbeat TTL = 320 ms.
- Gimbal S1 in [0, 180], S1_ref = 97 -> 0 deg, -1.5 deg/unit CW, smooth step 1 unit per 10 ms (fast)
  or 22 ms (normal), instant preemption on new command, 110/120 ms end-to-end physical lag buffer.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple
import math
import numpy as np


def wrap_deg(angle_deg: float) -> float:
    return ((angle_deg + 180.0) % 360.0) - 180.0


def s1_to_body_deg(s1: float) -> float:
    return (float(s1) - 97.0) * (-1.5)


def body_deg_to_s1(theta_body_deg: float) -> int:
    return int(np.clip(round(97.0 + theta_body_deg / (-1.5)), 0, 180))


@dataclass
class ChassisState:
    t: float = 0.0
    x: float = 0.0
    y: float = 0.0
    yaw_cw_deg: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0  # CCW rad/s
    # Estimated odometry state (drifting with realistic slip & IMU noise)
    odom_x: float = 0.0
    odom_y: float = 0.0
    odom_yaw_cw_deg: float = 0.0
    wheel_dist_m: float = 0.0
    collided: bool = False


class MecanumChassisSim:
    """Rosmaster X3 Mecanum dynamics with slew limits, heartbeat TTL, collision, and noisy odometry."""

    def __init__(
        self,
        x0: float,
        y0: float,
        yaw0_cw_deg: float,
        collision_fn,
        collision_radius_m: float = 0.28,
        vx_limit: float = 0.55,
        vy_limit: float = 0.40,
        vz_limit: float = 1.20,
        accel_pos: float = 0.90,
        accel_neg: float = 1.80,
        ang_accel: float = 2.50,
        ttl_s: float = 0.320,
        seed: int = 0,
    ):
        self.state = ChassisState(
            t=0.0,
            x=x0,
            y=y0,
            yaw_cw_deg=wrap_deg(yaw0_cw_deg),
            odom_x=x0,
            odom_y=y0,
            odom_yaw_cw_deg=wrap_deg(yaw0_cw_deg),
        )
        self.collision_fn = collision_fn
        self.collision_radius_m = collision_radius_m
        self.vx_limit = vx_limit
        self.vy_limit = vy_limit
        self.vz_limit = vz_limit
        self.accel_pos = accel_pos
        self.accel_neg = accel_neg
        self.ang_accel = ang_accel
        self.ttl_s = ttl_s
        self.rng = np.random.default_rng(seed)

        self.cmd_vx = 0.0
        self.cmd_vy = 0.0
        self.cmd_vz = 0.0
        self.last_cmd_time = -1e9
        # Episode-constant systematic calibration/slip errors + gyro bias
        self.vx_scale = float(1.0 + self.rng.normal(0.0, 0.03))
        self.vy_scale = float(1.0 + self.rng.normal(0.0, 0.08))
        self.gyro_bias_residual = float(self.rng.normal(0.0, 0.002))

    def set_command(self, vx: float, vy: float, vz: float, now_s: float) -> None:
        self.cmd_vx = float(np.clip(vx, -self.vx_limit, self.vx_limit))
        self.cmd_vy = float(np.clip(vy, -self.vy_limit, self.vy_limit))
        self.cmd_vz = float(np.clip(vz, -self.vz_limit, self.vz_limit))
        self.last_cmd_time = float(now_s)

    def stop(self, now_s: float) -> None:
        self.set_command(0.0, 0.0, 0.0, now_s)

    def _slew(self, current: float, target: float, dt: float, pos_lim: float, neg_lim: float) -> float:
        delta = target - current
        # Braking (moving towards 0) uses neg_lim; accelerating away from 0 uses pos_lim
        is_braking = abs(target) < abs(current)
        lim = (neg_lim if is_braking else pos_lim) * dt
        return current + float(np.clip(delta, -lim, lim))

    def step(self, dt: float) -> Tuple[float, float, float, float]:
        """Advance chassis by dt seconds. Returns telemetry (vx_meas, vy_meas, vz_meas, gyro_z_radps)."""
        s = self.state
        s.t += dt

        # Heartbeat TTL watchdog
        if (s.t - self.last_cmd_time) > self.ttl_s:
            des_vx, des_vy, des_vz = 0.0, 0.0, 0.0
        else:
            des_vx, des_vy, des_vz = self.cmd_vx, self.cmd_vy, self.cmd_vz

        s.vx = self._slew(s.vx, des_vx, dt, self.accel_pos, self.accel_neg)
        s.vy = self._slew(s.vy, des_vy, dt, self.accel_pos, self.accel_neg)
        s.vz = self._slew(s.vz, des_vz, dt, self.ang_accel, self.ang_accel)

        # True motion in right-handed world coordinates (+X forward at yaw_cw=0, +Y left)
        phi_ccw = -math.radians(s.yaw_cw_deg)
        # Apply realistic Mecanum slip to true body velocity
        true_vx = s.vx * self.vx_scale
        true_vy = s.vy * self.vy_scale
        wx = true_vx * math.cos(phi_ccw) - true_vy * math.sin(phi_ccw)
        wy = true_vx * math.sin(phi_ccw) + true_vy * math.cos(phi_ccw)

        cand_x = s.x + wx * dt
        cand_y = s.y + wy * dt
        if self.collision_fn(cand_x, cand_y, self.collision_radius_m):
            s.x = cand_x
            s.y = cand_y
            s.collided = False
        else:
            # Try sliding along single axis; if still blocked, halt linear motion
            if self.collision_fn(cand_x, s.y, self.collision_radius_m):
                s.x = cand_x
                s.collided = True
            elif self.collision_fn(s.x, cand_y, self.collision_radius_m):
                s.y = cand_y
                s.collided = True
            else:
                s.vx = 0.0
                s.vy = 0.0
                s.collided = True

        # vz is CCW rad/s -> yaw_cw decreases when vz > 0
        s.yaw_cw_deg = wrap_deg(s.yaw_cw_deg - math.degrees(s.vz * dt))

        # Noisy telemetry measurements
        vx_meas = float(s.vx + self.rng.normal(0.0, 0.008))
        vy_meas = float(s.vy + self.rng.normal(0.0, 0.012))
        gyro_z = float(s.vz + self.gyro_bias_residual + self.rng.normal(0.0, 0.004))

        # Dead-reckoning odometry integration (matching real robot conventions)
        odom_phi_ccw = -math.radians(s.odom_yaw_cw_deg)
        s.odom_x += (vx_meas * math.cos(odom_phi_ccw) - vy_meas * math.sin(odom_phi_ccw)) * dt
        s.odom_y += (vx_meas * math.sin(odom_phi_ccw) + vy_meas * math.cos(odom_phi_ccw)) * dt
        s.odom_yaw_cw_deg = wrap_deg(s.odom_yaw_cw_deg - math.degrees(gyro_z * dt))
        s.wheel_dist_m += math.hypot(vx_meas * dt, vy_meas * dt)
        return vx_meas, vy_meas, gyro_z, gyro_z


class PanGimbalSim:
    """Preemptive 1-DOF horizontal pan gimbal with smooth stepping and physical lag buffer."""

    def __init__(
        self,
        fast_aim: bool = True,
        s1_init: int = 97,
        backlash_deg: float = 1.5,
    ):
        self.fast_aim = fast_aim
        self.step_delay_s = 0.010 if fast_aim else 0.022
        self.lag_s = 0.110 if fast_aim else 0.120
        self.backlash_deg = float(backlash_deg)

        self.t = 0.0
        self.s1_target = int(np.clip(s1_init, 0, 180))
        self.s1_commanded = int(np.clip(s1_init, 0, 180))
        self._step_accum_s = 0.0
        self._last_dir = 0  # -1 or +1 in S1 units
        # Queue of (t, theta_commanded_body_deg, dir_sign)
        self._history: Deque[Tuple[float, float, int]] = deque([(0.0, s1_to_body_deg(self.s1_commanded), 0)])

    def set_target_s1(self, s1: int) -> None:
        """Preempt current move immediately (exact match to real `gimbal.py`)."""
        self.s1_target = int(np.clip(round(s1), 0, 180))

    def set_target_body_deg(self, theta_body_deg: float) -> None:
        self.set_target_s1(body_deg_to_s1(theta_body_deg))

    @property
    def commanded_body_deg(self) -> float:
        return s1_to_body_deg(self.s1_commanded)

    def physical_body_deg(self) -> float:
        """Physical antenna pointing angle at current time (lagged behind commanded_body_deg)."""
        t_eff = self.t - self.lag_s
        if t_eff <= self._history[0][0]:
            return self._history[0][1]
        while len(self._history) >= 2 and self._history[1][0] <= t_eff:
            self._history.popleft()
        if len(self._history) == 1:
            return self._history[0][1]
        t0, a0, d0 = self._history[0]
        t1, a1, d1 = self._history[1]
        alpha = (t_eff - t0) / max(1e-6, t1 - t0)
        ang = a0 + alpha * wrap_deg(a1 - a0)
        # Small mechanical backlash opposing motion direction
        direction = d1 if d1 != 0 else d0
        return wrap_deg(ang - 0.5 * self.backlash_deg * direction * (-1.0))

    def step(self, dt: float) -> None:
        """Advance smooth integer stepper at 1 unit per step_delay_s."""
        n_sub = max(1, int(math.ceil(dt / self.step_delay_s)))
        sub_dt = dt / n_sub
        for _ in range(n_sub):
            self.t += sub_dt
            self._step_accum_s += sub_dt
            while self._step_accum_s >= self.step_delay_s:
                self._step_accum_s -= self.step_delay_s
                if self.s1_commanded < self.s1_target:
                    self.s1_commanded += 1
                    self._last_dir = +1
                elif self.s1_commanded > self.s1_target:
                    self.s1_commanded -= 1
                    self._last_dir = -1
                self._history.append((self.t, s1_to_body_deg(self.s1_commanded), self._last_dir))
            if self._history[-1][0] < self.t - 1e-6:
                self._history.append((self.t, s1_to_body_deg(self.s1_commanded), self._last_dir))
        # Trim very old history beyond 1s
        while len(self._history) > 2 and self._history[1][0] < self.t - 1.0:
            self._history.popleft()
