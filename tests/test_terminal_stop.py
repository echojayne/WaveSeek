"""Stage 0 Unit Tests for Bayesian Terminal Arrival Controller (`TRACK -> VERIFY -> HOLD -> STOP`).

Verifies:
  1. R51 Pass-By Guard: Robot moving at 0.45 m/s passing TX triggers braking-compensated HOLD & STOP
     with MissedArrival=0% and small terminal drift.
  2. R51 Backtrack Recovery: When robot has already overshot TX, continuous re-scoring of visited safe
     poses selects `r_best` near the TX and overrides goal to backtrack!
  3. R48 False-Stop Rejection: When posterior initially looks promising (`p_hit ~ 0.68`) then falsifies
     after lateral parallax (`p_hit ~ 0.20`), controller cleanly exits VERIFY back to TRACK (FalseStop=0%).
  4. Strict Power-Shift & Channel-Bias Invariance: identical state trajectory & `fb_dd_span_db` under
     independent (+20 dB on RF-A, -17 dB on RF-B) shifts.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.terminal_bayes_controller import TerminalBayesConfig, TerminalBayesController


def _make_gaussian_posterior(mx: float, my: float, std: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = np.linspace(mx - 2.0, mx + 2.0, 21)
    ys = np.linspace(my - 2.0, my + 2.0, 21)
    GX, GY = np.meshgrid(xs, ys, indexing="ij")
    px, py = GX.ravel(), GY.ravel()
    w = np.exp(-0.5 * ((px - mx) ** 2 + (py - my) ** 2) / max(1e-4, std * std))
    w /= np.sum(w)
    return px, py, w


def test_r51_passby_triggers_hold_and_stop() -> None:
    """Robot moving at 0.45 m/s approaches a tight posterior centered at (5.0, 5.0) and stops cleanly!"""
    ctrl = TerminalBayesController(TerminalBayesConfig())
    px, py, w = _make_gaussian_posterior(5.0, 5.0, std=0.22)

    dt = 1.0 / 15.0
    rx, ry = 3.2, 5.0
    vx = 0.45
    wheel_d = 2.0
    saw_hold = False
    stopped = False
    for k in range(120):
        t = k * dt
        out = ctrl.step(
            t=t, dt_step=dt, robot_x=rx, robot_y=ry, yaw_cw_deg=0.0,
            vx_body=vx, vy_body=0.0, wheel_dist_m=wheel_d,
            xy_x=px, xy_y=py, xy_w=w, mode_xy=(5.0, 5.0),
            next_waypoint_xy=(6.0, 5.0), min_lidar_m=1.0, rescore_visited=(k % 5 == 0),
        )
        if out["state"] == "HOLD":
            saw_hold = True
        if out["state"] == "STOP":
            stopped = True
            break
        if out["brake"]:
            vx = max(0.0, vx - 1.80 * dt)
        else:
            cap = out["speed_cap_mps"] if out["speed_cap_mps"] is not None else 0.45
            vx = min(vx, float(cap))
        rx += vx * dt
        wheel_d += abs(vx) * dt

    assert saw_hold, "Controller should enter HOLD before final STOP!"
    assert stopped, f"Controller failed to reach STOP (ended in {ctrl.state} at dist={abs(rx-5.0):.2f}m)"
    assert math.hypot(rx - 5.0, ry - 5.0) <= 0.55, f"Stopped too far from TX: {math.hypot(rx-5.0, ry-5.0):.2f}m"


def test_r51_visited_safe_backtrack() -> None:
    """Robot overshot TX at (5.0, 5.0) to (6.2, 5.0) before posterior converged -> must select r_best near (5.0, 5.0)!"""
    ctrl = TerminalBayesController(TerminalBayesConfig())
    # Record safe path passing right through (5.0, 5.0)
    for x in np.linspace(3.5, 6.2, 20):
        ctrl.record_safe_pose(float(x), 5.0, min_lidar_m=0.9)

    px, py, w = _make_gaussian_posterior(5.0, 5.0, std=0.25)
    best_xy, best_risk = ctrl.rescore_visited_safe_poses(px, py, w)
    assert best_xy is not None
    assert math.hypot(best_xy[0] - 5.0, best_xy[1] - 5.0) < 0.15, f"Unexpected r_best={best_xy}"

    out = ctrl.step(
        t=10.0, dt_step=1.0 / 15.0, robot_x=6.2, robot_y=5.0, yaw_cw_deg=0.0,
        vx_body=0.2, vy_body=0.0, wheel_dist_m=4.0,
        xy_x=px, xy_y=py, xy_w=w, mode_xy=(5.0, 5.0),
        min_lidar_m=0.9, rescore_visited=True,
    )
    assert out["state"] == "VERIFY", f"Expected VERIFY backtrack trigger, got {out['state']}"
    # Step once in VERIFY -> should override goal to best_visited_xy near (5.0, 5.0)!
    out2 = ctrl.step(
        t=10.07, dt_step=1.0 / 15.0, robot_x=6.2, robot_y=5.0, yaw_cw_deg=0.0,
        vx_body=0.1, vy_body=0.0, wheel_dist_m=4.0,
        xy_x=px, xy_y=py, xy_w=w, mode_xy=(5.0, 5.0),
        min_lidar_m=0.9, rescore_visited=True,
    )
    assert out2["override_goal_xy"] is not None
    assert math.hypot(out2["override_goal_xy"][0] - 5.0, out2["override_goal_xy"][1] - 5.0) < 0.20


def test_r48_false_stop_rejection_via_parallax() -> None:
    """Initially uncertain proximity enters VERIFY, then falsified posterior cleanly returns to TRACK (no false STOP!)."""
    ctrl = TerminalBayesController(TerminalBayesConfig())
    # Moderate proximity belief (p_hit ~ 0.72) at (5.0, 5.0) while robot is at (4.4, 5.0)
    px1, py1, w1 = _make_gaussian_posterior(5.0, 5.0, std=0.52)
    out1 = ctrl.step(
        t=5.0, dt_step=0.1, robot_x=4.4, robot_y=5.0, yaw_cw_deg=0.0,
        vx_body=0.2, vy_body=0.0, wheel_dist_m=3.0,
        xy_x=px1, xy_y=py1, xy_w=w1, mode_xy=(5.0, 5.0), min_lidar_m=1.0,
    )
    assert out1["state"] == "VERIFY", f"Expected VERIFY entry, got {out1['state']} (p_hit={out1['p_hit']:.2f})"

    # After lateral parallax shift, posterior reveals real source is 2.2 m away!
    px2, py2, w2 = _make_gaussian_posterior(6.6, 5.0, std=0.35)
    out2 = ctrl.step(
        t=5.5, dt_step=0.1, robot_x=4.4, robot_y=5.25, yaw_cw_deg=0.0,
        vx_body=0.0, vy_body=0.15, wheel_dist_m=3.3,
        xy_x=px2, xy_y=py2, xy_w=w2, mode_xy=(6.6, 5.0), min_lidar_m=1.0,
    )
    assert out2["state"] == "TRACK", f"Should reject false early stop and return to TRACK, got {out2['state']}"


def test_terminal_controller_strict_power_shift_invariance() -> None:
    """Verify double-difference F/B & state transitions are 100% invariant to independent A/B dB shifts!"""
    px, py, w = _make_gaussian_posterior(5.0, 5.0, std=0.25)

    def _run(da: float, db: float):
        c = TerminalBayesController(TerminalBayesConfig())
        for k in range(24):
            ca = -35.0 + 4.0 * math.sin(0.3 * k) + da
            cb = -52.0 - 3.0 * math.cos(0.3 * k) + db
            c.record_rf_sample(0.1 * k, 4.7 + 0.01 * k, 5.0, ca, cb)
        return c.step(
            t=2.5, dt_step=0.1, robot_x=4.9, robot_y=5.0, yaw_cw_deg=0.0,
            vx_body=0.1, vy_body=0.0, wheel_dist_m=3.0,
            xy_x=px, xy_y=py, xy_w=w, mode_xy=(5.0, 5.0), min_lidar_m=1.0,
        )

    r0 = _run(0.0, 0.0)
    r1 = _run(+20.0, -17.5)
    assert r0["state"] == r1["state"]
    assert abs(float(r0["p_hit"]) - float(r1["p_hit"])) < 1e-12
    assert abs(float(r0["fb_dd_span_db"]) - float(r1["fb_dd_span_db"])) < 1e-12


if __name__ == "__main__":
    test_r51_passby_triggers_hold_and_stop()
    test_r51_visited_safe_backtrack()
    test_r48_false_stop_rejection_via_parallax()
    test_terminal_controller_strict_power_shift_invariance()
    print("ALL test_terminal_stop.py PASSED!")
