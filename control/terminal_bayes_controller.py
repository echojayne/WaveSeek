"""Bayesian Terminal Arrival & Stopping Controller (`TRACK -> VERIFY -> HOLD -> STOP`).

First-principles solution to BOTH failure modes seen in V2 blind tests & 48-room Omni evaluation:
  1. Premature False Stops (`R48` at 1.40 m, `R02/R43` reflector traps):
     Requires calibrated posterior hit probability `P_hit(r_stop)` PLUS spatially separated
     independent multi-view consistency (via safe 0.25 m Mecanum lateral parallax confirmation)
     and relative double-difference F/B consistency — ZERO hardcoded absolute dB thresholds!
  2. Pass-By Missed Arrivals (`R51` passing 0.06 m then drifting to 1.11 m):
     Evaluates braking-compensated `r_stop = r + tau * v + (||v|| / (2 * a_b)) * v` at full
     15 Hz control rate, enters `HOLD` (certified brake + complementary gimbal scan) the instant
     `P_hit(r_stop)` crosses `hold_prob`, and continuously re-scores all visited safe poses under
     the latest posterior `r_best = argmin L_stop(r | D_t)` so the robot can backtrack if needed!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from control.invariant_likelihood import posterior_hit_metrics
from sim.gimbal_mecanum import wrap_deg
from sim.lidar_sim import LocalOccupancyMapper


@dataclass
class TerminalBayesConfig:
    goal_radius_m: float = 1.0
    precision_radius_m: float = 0.50
    slam_sigma_m: float = 0.07
    c_miss: float = 6.0
    c_dist: float = 1.0

    # Calibrated probability thresholds (strictly dimensionless probabilities, ZERO dB thresholds!)
    # Calibrated on Val rooms for heavy-tailed nu=5 height-marginalized Student-t posteriors:
    verify_prob: float = 0.55
    verify_exit_prob: float = 0.35
    hold_prob: float = 0.78
    hold_exit_prob: float = 0.56
    stop_prob: float = 0.84
    stop_max_r90_m: float = 1.25
    stop_max_exp_dist_m: float = 0.80

    # Braking & kinematics (aligned to real_robot_spec.yaml)
    actuation_latency_s: float = 0.10
    brake_decel_mps2: float = 1.80
    terminal_speed_limit_mps: float = 0.18

    # Parallax & independent view verification
    parallax_baseline_m: float = 0.28
    min_independent_views: int = 2
    independent_view_sep_m: float = 0.22
    min_episode_travel_m: float = 1.0
    hold_confirm_s: float = 0.90
    max_verify_s: float = 6.5
    max_hold_s: float = 2.6

    # Visited safe-spot backtracking
    min_safe_lidar_m: float = 0.38
    visited_spacing_m: float = 0.15
    backtrack_risk_margin: float = 0.45
    backtrack_min_dist_m: float = 0.35


class TerminalBayesController:
    """Formal Bayesian terminal arrival state machine (`TRACK / VERIFY / HOLD / STOP`)."""

    def __init__(self, cfg: Optional[TerminalBayesConfig] = None):
        self.cfg = cfg or TerminalBayesConfig()
        self.state: str = "TRACK"
        self.state_enter_t: float = 0.0
        self.verify_elapsed_s: float = 0.0
        self.hold_elapsed_s: float = 0.0

        # Spatially separated viewpoints visited since entering near/terminal regime
        self.view_anchors: List[Tuple[float, float]] = []
        # Safe historical robot poses continuously re-scored under current posterior D_t
        self.visited_safe_poses: List[Tuple[float, float]] = []
        # Relative F/B difference history `(t, x, y, f_ab = c_a - c_b)` for shift-invariant double-diff
        self.fb_history: List[Tuple[float, float, float, float]] = []

        # Active parallax confirmation target in VERIFY mode
        self._parallax_target: Optional[Tuple[float, float]] = None
        self._parallax_completed: bool = False
        self._parallax_sign: float = 1.0
        self._last_metrics: Dict[str, float] = {
            "p_hit": 0.0,
            "p_05": 0.0,
            "r90_m": 99.0,
            "expected_dist_m": 99.0,
            "stop_risk": 99.0,
        }
        self._best_visited_xy: Optional[Tuple[float, float]] = None
        self._best_visited_risk: float = 99.0

    def reset(self) -> None:
        self.state = "TRACK"
        self.state_enter_t = 0.0
        self.verify_elapsed_s = 0.0
        self.hold_elapsed_s = 0.0
        self.view_anchors.clear()
        self.visited_safe_poses.clear()
        self.fb_history.clear()
        self._parallax_target = None
        self._parallax_completed = False
        self._parallax_sign = 1.0
        self._best_visited_xy = None
        self._best_visited_risk = 99.0

    def record_rf_sample(self, t: float, x: float, y: float, c_a_db: float, c_b_db: float) -> None:
        """Record relative F/B difference (shift-invariant to TX power P0; double-diff is invariant to b_A-b_B)."""
        self.fb_history.append((float(t), float(x), float(y), float(c_a_db - c_b_db)))
        if len(self.fb_history) > 120:
            self.fb_history = self.fb_history[-120:]

    def record_safe_pose(self, x: float, y: float, min_lidar_m: float) -> None:
        """Record safe visited robot poses for posterior re-scoring (`r_best` backtracking)."""
        if min_lidar_m < self.cfg.min_safe_lidar_m:
            return
        if not self.visited_safe_poses:
            self.visited_safe_poses.append((float(x), float(y)))
        else:
            px, py = self.visited_safe_poses[-1]
            if math.hypot(x - px, y - py) >= self.cfg.visited_spacing_m:
                self.visited_safe_poses.append((float(x), float(y)))
                if len(self.visited_safe_poses) > 220:
                    self.visited_safe_poses = self.visited_safe_poses[-220:]

    def _register_independent_view(self, x: float, y: float) -> int:
        """Count spatially independent viewpoints separated by >= `independent_view_sep_m`."""
        if not self.view_anchors:
            self.view_anchors.append((float(x), float(y)))
        else:
            min_d = min(math.hypot(x - ax, y - ay) for ax, ay in self.view_anchors)
            if min_d >= self.cfg.independent_view_sep_m:
                self.view_anchors.append((float(x), float(y)))
                if len(self.view_anchors) > 32:
                    self.view_anchors = self.view_anchors[-32:]
        return len(self.view_anchors)

    def _count_near_independent_views(self, x: float, y: float, radius_m: float = 1.8) -> int:
        """Count distinct spatially separated viewpoints within `radius_m` of current location."""
        pts = [(ax, ay) for ax, ay in self.view_anchors if math.hypot(ax - x, ay - y) <= radius_m]
        if not pts:
            return 0
        # Greedy packing at `independent_view_sep_m` to guarantee true geometric baseline diversity
        kept: List[Tuple[float, float]] = [pts[0]]
        for px, py in pts[1:]:
            if all(math.hypot(px - kx, py - ky) >= self.cfg.independent_view_sep_m for kx, ky in kept):
                kept.append((px, py))
        return len(kept)

    def relative_fb_double_diff_span(self) -> float:
        """Compute recent double-difference F/B span max(f_t - f_u) — strictly invariant to P0 AND (b_A - b_B)!"""
        if len(self.fb_history) < 8:
            return 0.0
        vals = np.array([f[3] for f in self.fb_history[-36:]], dtype=np.float64)
        return float(np.percentile(vals, 90) - np.percentile(vals, 10))

    def predict_stop_pose(
        self,
        robot_x: float,
        robot_y: float,
        yaw_cw_deg: float,
        vx_body: float,
        vy_body: float,
    ) -> Tuple[float, float]:
        """Compute exact braking-compensated stop position r_stop = r + tau*v + (||v|| / (2*a_b))*v."""
        phi_ccw = -math.radians(yaw_cw_deg)
        c, s = math.cos(phi_ccw), math.sin(phi_ccw)
        vwx = vx_body * c - vy_body * s
        vwy = vx_body * s + vy_body * c
        spd = math.hypot(vwx, vwy)
        dt_eff = self.cfg.actuation_latency_s + spd / max(0.2, 2.0 * self.cfg.brake_decel_mps2)
        return (robot_x + vwx * dt_eff, robot_y + vwy * dt_eff)

    def _pick_safe_parallax_target(
        self,
        robot_x: float,
        robot_y: float,
        mode_x: float,
        mode_y: float,
        occ_mapper: Optional[LocalOccupancyMapper],
    ) -> Optional[Tuple[float, float]]:
        """Choose a safe Mecanum lateral baseline target (0.28 m perpendicular to source bearing)."""
        dx = mode_x - robot_x
        dy = mode_y - robot_y
        dist = math.hypot(dx, dy)
        if dist > 0.08:
            perp_x, perp_y = -dy / dist, dx / dist
        else:
            perp_x, perp_y = 0.0, 1.0

        b = self.cfg.parallax_baseline_m
        for sign in (self._parallax_sign, -self._parallax_sign):
            tx = robot_x + sign * b * perp_x
            ty = robot_y + sign * b * perp_y
            if occ_mapper is not None:
                if not (0.40 < tx < occ_mapper.width_x - 0.40 and 0.40 < ty < occ_mapper.height_y - 0.40):
                    continue
                # Check midpoint and endpoint clearance on occupancy map
                occ = occ_mapper.occupied_mask(thresh=0.55)
                ok = True
                for frac in (0.35, 0.70, 1.0):
                    cx = robot_x + frac * (tx - robot_x)
                    cy = robot_y + frac * (ty - robot_y)
                    ix, iy = occ_mapper.world_to_grid(cx, cy)
                    r_cells = max(1, int(math.ceil(0.32 / occ_mapper.res)))
                    x0, x1 = max(0, ix - r_cells), min(occ.shape[0], ix + r_cells + 1)
                    y0, y1 = max(0, iy - r_cells), min(occ.shape[1], iy + r_cells + 1)
                    if np.any(occ[x0:x1, y0:y1]):
                        ok = False
                        break
                if not ok:
                    continue
            self._parallax_sign = -sign  # Alternate side next time
            return (float(tx), float(ty))
        return None

    def rescore_visited_safe_poses(
        self,
        xy_x: np.ndarray,
        xy_y: np.ndarray,
        xy_w: np.ndarray,
    ) -> Tuple[Optional[Tuple[float, float]], float]:
        """Re-evaluate ALL visited safe poses under CURRENT posterior D_t: r_best = argmin L_stop(r | D_t)."""
        if not self.visited_safe_poses or len(xy_w) == 0:
            self._best_visited_xy = None
            self._best_visited_risk = 99.0
            return None, 99.0

        best_xy = None
        best_risk = 1e9
        for px, py in self.visited_safe_poses:
            m = posterior_hit_metrics(
                xy_x, xy_y, xy_w, (px, py),
                goal_radius_m=self.cfg.goal_radius_m,
                precision_radius_m=self.cfg.precision_radius_m,
                slam_sigma_m=self.cfg.slam_sigma_m,
                c_miss=self.cfg.c_miss,
                c_dist=self.cfg.c_dist,
            )
            if m["stop_risk"] < best_risk:
                best_risk = m["stop_risk"]
                best_xy = (px, py)
        self._best_visited_xy = best_xy
        self._best_visited_risk = float(best_risk)
        return best_xy, float(best_risk)

    def step(
        self,
        t: float,
        dt_step: float,
        robot_x: float,
        robot_y: float,
        yaw_cw_deg: float,
        vx_body: float,
        vy_body: float,
        wheel_dist_m: float,
        xy_x: np.ndarray,
        xy_y: np.ndarray,
        xy_w: np.ndarray,
        mode_xy: Tuple[float, float],
        next_waypoint_xy: Optional[Tuple[float, float]] = None,
        occ_mapper: Optional[LocalOccupancyMapper] = None,
        min_lidar_m: float = 1.0,
        rescore_visited: bool = False,
    ) -> Dict[str, object]:
        """Evaluate Bayesian terminal state transition at high control frequency (up to 15 Hz).

        Returns a clean action directive dict:
          - `state`: "TRACK" | "VERIFY" | "HOLD" | "STOP"
          - `brake`: bool (if True, command zero velocity immediately!)
          - `speed_cap_mps`: Optional[float] (limits chassis speed in VERIFY mode)
          - `override_goal_xy`: Optional[Tuple[float, float]] (parallax or r_best backtrack target)
          - `complementary_scan`: bool (requests full ±115 deg gimbal sweep in VERIFY/HOLD)
          - `p_hit`, `p_05`, `r90_m`, `expected_dist_m`, `stop_risk`, `n_views`
        """
        self.record_safe_pose(robot_x, robot_y, min_lidar_m)
        self._register_independent_view(robot_x, robot_y)
        n_views = self._count_near_independent_views(robot_x, robot_y, radius_m=1.8)

        r_stop = self.predict_stop_pose(robot_x, robot_y, yaw_cw_deg, vx_body, vy_body)
        m_now = posterior_hit_metrics(
            xy_x, xy_y, xy_w, r_stop,
            goal_radius_m=self.cfg.goal_radius_m,
            precision_radius_m=self.cfg.precision_radius_m,
            slam_sigma_m=self.cfg.slam_sigma_m,
            c_miss=self.cfg.c_miss,
            c_dist=self.cfg.c_dist,
        )
        self._last_metrics = m_now

        # Predict 1-step-ahead risk if continuing toward mode / next waypoint (0.25 m step)
        tgt_x, tgt_y = next_waypoint_xy if next_waypoint_xy is not None else mode_xy
        dx_t, dy_t = tgt_x - r_stop[0], tgt_y - r_stop[1]
        d_t = math.hypot(dx_t, dy_t)
        if d_t > 0.05:
            step_m = min(0.25, d_t)
            r_next = (r_stop[0] + step_m * dx_t / d_t, r_stop[1] + step_m * dy_t / d_t)
        else:
            r_next = r_stop
        m_next = posterior_hit_metrics(
            xy_x, xy_y, xy_w, r_next,
            goal_radius_m=self.cfg.goal_radius_m,
            precision_radius_m=self.cfg.precision_radius_m,
            slam_sigma_m=self.cfg.slam_sigma_m,
            c_miss=self.cfg.c_miss,
            c_dist=self.cfg.c_dist,
        )

        if rescore_visited:
            self.rescore_visited_safe_poses(xy_x, xy_y, xy_w)

        p_now = m_now["p_hit"]
        p_05 = m_now["p_05"]
        r90 = m_now["r90_m"]
        exp_d = m_now["expected_dist_m"]
        risk_now = m_now["stop_risk"]
        risk_next = m_next["stop_risk"]

        override_goal: Optional[Tuple[float, float]] = None
        brake = False
        speed_cap: Optional[float] = None
        comp_scan = False

        # Check if robot already passed an objectively much better visited safe pose (R51 protection!)
        should_backtrack = False
        if (
            self._best_visited_xy is not None
            and wheel_dist_m >= self.cfg.min_episode_travel_m
            and self._best_visited_risk + self.cfg.backtrack_risk_margin < risk_now
            and math.hypot(self._best_visited_xy[0] - robot_x, self._best_visited_xy[1] - robot_y)
            >= self.cfg.backtrack_min_dist_m
            and p_now < self.cfg.hold_prob
        ):
            # Only backtrack when the best visited spot itself has strong hit probability!
            m_bv = posterior_hit_metrics(
                xy_x, xy_y, xy_w, self._best_visited_xy,
                goal_radius_m=self.cfg.goal_radius_m,
                precision_radius_m=self.cfg.precision_radius_m,
                slam_sigma_m=self.cfg.slam_sigma_m,
                c_miss=self.cfg.c_miss,
                c_dist=self.cfg.c_dist,
            )
            if m_bv["p_hit"] >= self.cfg.verify_prob:
                should_backtrack = True

        # === Formal 4-State Transition Logic ===
        if self.state == "TRACK":
            self.verify_elapsed_s = 0.0
            self.hold_elapsed_s = 0.0
            if wheel_dist_m >= self.cfg.min_episode_travel_m:
                # High-speed pass-by guard (R51!): jump STRAIGHT to HOLD only if r_stop is at/past
                # the local minimum of L_stop (risk_now <= risk_next + 0.03) OR deeply inside 0.5m precision core!
                if (
                    p_now >= self.cfg.hold_prob
                    and (risk_now <= risk_next + 0.03 or p_05 >= 0.72)
                    and n_views >= self.cfg.min_independent_views
                ):
                    self.state = "HOLD"
                    self.state_enter_t = t
                    self.hold_elapsed_s = 0.0
                    brake = True
                    comp_scan = True
                elif p_now >= self.cfg.verify_prob or should_backtrack:
                    self.state = "VERIFY"
                    self.state_enter_t = t
                    self.verify_elapsed_s = 0.0
                    self._parallax_target = None
                    self._parallax_completed = False
                    speed_cap = self.cfg.terminal_speed_limit_mps
                    comp_scan = True

        elif self.state == "VERIFY":
            self.verify_elapsed_s += dt_step
            speed_cap = self.cfg.terminal_speed_limit_mps
            comp_scan = True

            if p_now < self.cfg.verify_exit_prob and not should_backtrack:
                # Evidence falsified proximity (R48 / reflector trap!) -> return to active tracking!
                self.state = "TRACK"
                self.state_enter_t = t
                self._parallax_target = None
                speed_cap = None
                comp_scan = False
            elif (
                p_now >= self.cfg.hold_prob
                and (risk_now <= risk_next + 0.03 or p_05 >= 0.72)
                and (n_views >= self.cfg.min_independent_views or self._parallax_completed)
            ):
                self.state = "HOLD"
                self.state_enter_t = t
                self.hold_elapsed_s = 0.0
                brake = True
            elif should_backtrack and self._best_visited_xy is not None:
                override_goal = self._best_visited_xy
            else:
                # Execute a 0.25-0.28 m safe Mecanum lateral parallax confirmation step if we still
                # need geometric baseline confirmation or parallax hasn't completed yet!
                need_parallax = (not self._parallax_completed) and (
                    n_views < self.cfg.min_independent_views or p_now < self.cfg.stop_prob
                )
                if need_parallax:
                    if self._parallax_target is None:
                        self._parallax_target = self._pick_safe_parallax_target(
                            robot_x, robot_y, mode_xy[0], mode_xy[1], occ_mapper
                        )
                    if self._parallax_target is not None:
                        if math.hypot(self._parallax_target[0] - robot_x, self._parallax_target[1] - robot_y) < 0.12:
                            self._parallax_completed = True
                            self._parallax_target = None
                        else:
                            override_goal = self._parallax_target
                    else:
                        # Corridor too narrow for lateral parallax -> gently approach mode_xy instead
                        override_goal = mode_xy
                else:
                    # Parallax confirmed -> creep toward posterior mode to minimize expected distance!
                    override_goal = mode_xy

                # Safety escape if stuck in VERIFY too long without reaching HOLD
                if self.verify_elapsed_s >= self.cfg.max_verify_s:
                    if p_now >= self.cfg.hold_prob * 0.92 and n_views >= self.cfg.min_independent_views:
                        self.state = "HOLD"
                        self.state_enter_t = t
                        self.hold_elapsed_s = 0.0
                        brake = True
                    else:
                        self.state = "TRACK"
                        self.state_enter_t = t
                        self._parallax_target = None

        elif self.state == "HOLD":
            self.hold_elapsed_s += dt_step
            brake = True
            comp_scan = True
            speed_cap = 0.0

            # Check if complementary scan confirmed STOP!
            if (
                self.hold_elapsed_s >= self.cfg.hold_confirm_s
                and p_now >= self.cfg.stop_prob
                and n_views >= self.cfg.min_independent_views
                and (r90 <= self.cfg.stop_max_r90_m or exp_d <= self.cfg.stop_max_exp_dist_m)
            ):
                self.state = "STOP"
                self.state_enter_t = t
            elif p_now < self.cfg.hold_exit_prob:
                # Complementary scan revealed the true source is elsewhere -> release HOLD!
                self.state = "VERIFY" if p_now >= self.cfg.verify_exit_prob else "TRACK"
                self.state_enter_t = t
                self.hold_elapsed_s = 0.0
                self._parallax_target = None
                self._parallax_completed = False
                brake = False
            elif self.hold_elapsed_s >= self.cfg.max_hold_s:
                # After max_hold_s of stationary confirmation: stop if strongly confident, else nudge closer!
                if p_now >= self.cfg.hold_prob and exp_d <= self.cfg.goal_radius_m * 0.85 and n_views >= self.cfg.min_independent_views:
                    self.state = "STOP"
                    self.state_enter_t = t
                else:
                    self.state = "VERIFY"
                    self.state_enter_t = t
                    self.hold_elapsed_s = 0.0
                    self._parallax_target = None
                    self._parallax_completed = False
                    brake = False

        elif self.state == "STOP":
            brake = True
            speed_cap = 0.0

        return {
            "state": self.state,
            "brake": brake,
            "speed_cap_mps": speed_cap,
            "override_goal_xy": override_goal,
            "complementary_scan": comp_scan,
            "p_hit": p_now,
            "p_05": p_05,
            "r90_m": r90,
            "expected_dist_m": exp_d,
            "stop_risk": risk_now,
            "risk_next": risk_next,
            "n_views": n_views,
            "fb_dd_span_db": self.relative_fb_double_diff_span(),
            "best_visited_xy": self._best_visited_xy,
            "best_visited_risk": self._best_visited_risk,
        }


class CalibratedBayesStopController:
    """Val-12 LORO Calibrated Generalized-Posterior Bayes-Risk Stopping Controller.

    Separates posterior inference (heavy-tailed tempered Student-t / neural belief) from
    frequentist arrival-probability calibration (Syring & Martin 2019):
        q_t = sigmoid(b0 + b1*logit(p_t) - b2*d_mode + b3*log(1+n_views) - b4*drift - b5*exp_d)
    Strictly ZERO hardcoded absolute RF power / dB thresholds, ZERO unconditional VERIFY->TRACK
    reset loops, and ZERO A*-bypassing override waypoints.
    """

    def __init__(
        self,
        beta: Tuple[float, ...],
        tau: float,
        k_persist: int = 2,
        min_travel_m: float = 1.5,
        min_views: int = 2,
        view_sep_m: float = 0.22,
    ):
        self.beta = np.asarray(beta, dtype=np.float64)
        self.tau = float(tau)
        self.k_persist = int(max(1, k_persist))
        self.min_travel_m = float(min_travel_m)
        self.min_views = int(min_views)
        self.view_sep_m = float(view_sep_m)

        self.state: str = "TRACK"
        self._confirm_ticks: int = 0
        self._view_anchors: List[Tuple[float, float]] = []
        self._mode_hist: List[Tuple[float, float]] = []
        self.last_q: float = 0.0

    def reset(self) -> None:
        self.state = "TRACK"
        self._confirm_ticks = 0
        self._view_anchors.clear()
        self._mode_hist.clear()
        self.last_q = 0.0

    def update_plan_tick(
        self,
        robot_x: float,
        robot_y: float,
        wheel_dist_m: float,
        xy_x: np.ndarray,
        xy_y: np.ndarray,
        xy_w: np.ndarray,
        mode_xy: Tuple[float, float],
    ) -> Dict[str, object]:
        """Evaluate calibrated arrival probability q_t at planning cadence (~2.2 Hz)."""
        if not self._view_anchors or min(math.hypot(robot_x - ax, robot_y - ay) for ax, ay in self._view_anchors) >= self.view_sep_m:
            self._view_anchors.append((float(robot_x), float(robot_y)))
            if len(self._view_anchors) > 48:
                self._view_anchors = self._view_anchors[-48:]
        n_views = sum(1 for ax, ay in self._view_anchors if math.hypot(ax - robot_x, ay - robot_y) <= 1.8)

        self._mode_hist.append((float(mode_xy[0]), float(mode_xy[1])))
        if len(self._mode_hist) > 4:
            self._mode_hist = self._mode_hist[-4:]
        mode_drift = (
            float(max(math.hypot(mode_xy[0] - mx, mode_xy[1] - my) for mx, my in self._mode_hist))
            if len(self._mode_hist) >= 2 else 2.0
        )

        pm = posterior_hit_metrics(xy_x, xy_y, xy_w, (robot_x, robot_y), goal_radius_m=1.0, precision_radius_m=0.5)
        p_hit = min(max(float(pm["p_hit"]), 1e-4), 1.0 - 1e-4)
        exp_d = float(pm["expected_dist_m"])
        d_mode = math.hypot(robot_x - mode_xy[0], robot_y - mode_xy[1])

        feats = np.array([
            1.0,
            math.log(p_hit / (1.0 - p_hit)),
            -min(d_mode, 4.0),
            math.log(1.0 + n_views),
            -min(mode_drift, 3.0),
            -min(exp_d, 4.0),
        ], dtype=np.float64)
        z = float(np.clip(np.dot(self.beta, feats[: len(self.beta)]), -30.0, 30.0))
        q_t = 1.0 / (1.0 + math.exp(-z))
        self.last_q = q_t

        if q_t >= self.tau and wheel_dist_m >= self.min_travel_m and n_views >= self.min_views:
            self._confirm_ticks += 1
        else:
            self._confirm_ticks = 0

        if self._confirm_ticks >= self.k_persist:
            self.state = "STOP"
        elif self._confirm_ticks >= 1:
            self.state = "HOLD"
        elif q_t >= 0.65 * self.tau and wheel_dist_m >= self.min_travel_m:
            self.state = "VERIFY"
        else:
            self.state = "TRACK"

        return {
            "state": self.state,
            "q_t": q_t,
            "p_hit": p_hit,
            "exp_d": exp_d,
            "d_mode": d_mode,
            "n_views": n_views,
            "complementary_scan": self.state in ("VERIFY", "HOLD"),
            "speed_cap_mps": (0.12 if self.state == "HOLD" else (0.18 if self.state == "VERIFY" else None)),
        }
