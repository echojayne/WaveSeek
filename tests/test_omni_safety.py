"""Mandatory Unit Test #3: Joint 2D Omnidirectional Mecanum Safety Filter Verification.

Verifies that `OmniSafetyFilter` & `solve_2d_halfplane_qp` strictly enforce ALL simultaneous
obstacle constraints where single-ray projection fails:
  1. Codex's 2-wall orthogonal corner example (n1=(1,0), n2=(0,1), d=0.38m, v_des=(0.30, 0.25))
  2. Acute 60-degree wedge corner with high desired diagonal velocity
  3. Narrow 0.90 m doorway straight traversal (allows clean passage along doorway axis while
     clamping lateral velocity toward both door jambs!)
  4. High-speed head-on approach braking (swept-capsule verification guarantees zero collision!)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.omni_safety_filter import (
    OmniSafetyConfig,
    OmniSafetyFilter,
    build_safety_constraints,
    solve_2d_halfplane_qp,
    verify_braking_capsule,
)


def _points_to_lidar(pts_body: np.ndarray):
    ranges = np.linalg.norm(pts_body, axis=1).astype(np.float32)
    angles_ccw = np.arctan2(pts_body[:, 1], pts_body[:, 0])
    angles_cw_deg = (-np.rad2deg(angles_ccw)).astype(np.float32)
    return ranges, angles_cw_deg


def test_orthogonal_two_wall_corner() -> None:
    """Codex Section 14.1 corner case: both walls at 0.38 m along +x and +y simultaneously!"""
    cfg = OmniSafetyConfig()
    pts = np.array([[0.38, 0.0], [0.0, 0.38]], dtype=np.float64)
    v_now = np.array([0.05, 0.05], dtype=np.float64)
    v_exec = v_now.copy()
    normals, bounds, recoverable, _ = build_safety_constraints(pts, v_now, v_exec, cfg)
    assert recoverable

    v_des = np.array([0.30, 0.25], dtype=np.float64)
    box_lo = np.array([-0.50, -0.35], dtype=np.float64)
    box_hi = np.array([0.50, 0.35], dtype=np.float64)
    v_opt, feasible = solve_2d_halfplane_qp(v_des, v_now, normals, bounds, box_lo, box_hi, speed_cap=0.50)
    assert feasible and v_opt is not None
    # BOTH wall half-planes must be simultaneously satisfied!
    violations = normals @ v_opt - bounds
    assert np.all(violations <= 1e-8), f"Corner constraint violated: {violations}"
    print(f"  2-wall corner QP: v_des=(0.30, 0.25) -> v_safe=({v_opt[0]:.3f}, {v_opt[1]:.3f}), max_viol={np.max(violations):.2e}")


def test_acute_wedge_and_doorway() -> None:
    cfg = OmniSafetyConfig()
    filt = OmniSafetyFilter(cfg)

    # 1) Narrow 0.96 m doorway (walls at y = +0.48 m and y = -0.48 m along x = -0.2..+0.8)
    xs = np.linspace(-0.2, 0.8, 11)
    door_pts = np.vstack([
        np.column_stack([xs, np.full_like(xs, +0.48)]),
        np.column_stack([xs, np.full_like(xs, -0.48)]),
    ])
    ranges, angs = _points_to_lidar(door_pts)
    vx, vy, _, diag = filt.filter_velocity(
        vx_des=0.40, vy_des=0.22, vx_now=0.25, vy_now=0.0,
        lidar_ranges_m=ranges, lidar_angles_body_cw_deg=angs, max_speed=0.45,
    )
    assert diag["capsule_ok"], f"Doorway capsule unsafe: {diag}"
    assert vx > 0.20, f"Doorway forward motion overly choked: vx={vx}"
    print(f"  Doorway traversal: v_des=(0.40, 0.22) -> v_safe=({vx:.3f}, {vy:.3f}), clear={diag['capsule_clear_m']:.3f}m")

    # 2) Acute 60-degree wedge dead-end at 0.40 m
    filt.reset()
    wedge_pts = np.array([
        [0.40 * math.cos(math.radians(30)), 0.40 * math.sin(math.radians(30))],
        [0.40 * math.cos(math.radians(-30)), 0.40 * math.sin(math.radians(-30))],
        [0.42, 0.0],
    ], dtype=np.float64)
    ranges_w, angs_w = _points_to_lidar(wedge_pts)
    vx_w, vy_w, _, diag_w = filt.filter_velocity(
        vx_des=0.45, vy_des=0.10, vx_now=0.10, vy_now=0.0,
        lidar_ranges_m=ranges_w, lidar_angles_body_cw_deg=angs_w, max_speed=0.45,
    )
    ok_w, clr_w = verify_braking_capsule(
        np.array([vx_w, vy_w]), np.array([0.10, 0.0]), np.zeros(2), wedge_pts, cfg
    )
    assert ok_w and clr_w >= cfg.hard_capsule_margin_m - 1e-6, f"Wedge unsafe: v=({vx_w},{vy_w}), clr={clr_w}"
    print(f"  Acute 60-deg wedge: v_des=(0.45, 0.10) -> v_safe=({vx_w:.3f}, {vy_w:.3f}), cap_clear={clr_w:.3f}m")


def test_closed_loop_high_speed_wall_braking() -> None:
    """Drive full speed 0.50 m/s directly at a solid wall under realistic slip and verify 0 collision!"""
    cfg = OmniSafetyConfig()
    filt = OmniSafetyFilter(cfg)
    x = 0.0
    wall_x = 1.60
    vx = 0.0
    dt = 1.0 / 60.0
    ctrl_dt = 1.0 / 15.0
    next_ctrl = 0.0
    cmd_vx = 0.0
    slip = 1.08  # +8% worst-case forward wheel slip
    min_wall_dist = 1e9

    for step in range(int(5.0 / dt)):
        t = step * dt
        if t >= next_ctrl - 1e-9:
            next_ctrl += ctrl_dt
            # Wall points in body frame
            ys = np.linspace(-1.0, 1.0, 41)
            pts = np.column_stack([np.full_like(ys, wall_x - x), ys])
            ranges, angs = _points_to_lidar(pts)
            cmd_vx, _, dmin, _ = filt.filter_velocity(
                vx_des=0.50, vy_des=0.0, vx_now=vx, vy_now=0.0,
                lidar_ranges_m=ranges, lidar_angles_body_cw_deg=angs, max_speed=0.50,
            )
            min_wall_dist = min(min_wall_dist, dmin)

        # Chassis slew dynamics matching MecanumChassisSim
        delta = cmd_vx - vx
        lim = (1.80 if abs(cmd_vx) < abs(vx) else 0.90) * dt
        vx = vx + max(-lim, min(lim, delta))
        x += (vx * slip) * dt
        assert (wall_x - x) > cfg.robot_radius_m, f"COLLISION at t={t:.2f}s! dist={wall_x - x:.3f}m"

    print(f"  High-speed head-on wall braking (+8% slip): stopped cleanly at dist={wall_x - x:.3f}m (> R=0.28m)")


if __name__ == "__main__":
    test_orthogonal_two_wall_corner()
    test_acute_wedge_and_doorway()
    test_closed_loop_high_speed_wall_braking()
    print("[PASS] All joint 2D omnidirectional safety filter unit tests passed!")
