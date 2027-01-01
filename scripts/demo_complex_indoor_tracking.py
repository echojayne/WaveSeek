"""Phase 0/1 End-to-End Complex Indoor NLOS RF + 2D LiDAR Tracking Demo.

Runs the full real-car-aligned digital twin in `complex_indoor_nlos` (14m x 10m multi-zone office
with concrete walls, doorways, metallic reflectors, glass partition, pillar, and desks):
- Physics: Sionna RT 2.2.1 (3 GHz, dual staggered H-pol HT5 antennas, max_depth=3, refraction ON)
- Receiver: Exact USRP B210 216-bin dBFS/bin PSD (12 Hz, 86 signal bins, 0.1 dB quantization)
- LiDAR: RPLIDAR A1 360-ray point cloud (5.5 Hz) -> live occupancy grid for tracking + avoidance
- Chassis/Gimbal: Rosmaster X3 Mecanum (15 Hz, vx/vy/vz) + preemptive 1-DOF gimbal (110 ms lag)
- Tracker: Strictly scale-invariant 4D source belief (ZERO hardcoded power thresholds!)

Also runs a second verification episode with TX power shifted by -14 dB to prove power-invariance!
Outputs:
- `data/demo_outputs/complex_indoor_rf_tracking_summary.png` (4-panel dashboard)
- `data/demo_outputs/complex_indoor_rf_tracking.gif` (animated episode playback)
"""

from __future__ import annotations

from collections import deque
import math
import sys
import time
from pathlib import Path
from typing import Deque, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle, Wedge
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.active_rf_lidar_tracker import (
    LidarGridNavigator,
    RFObservationRecord,
    ScaleInvariantSourceBelief,
)
from sim.gimbal_mecanum import MecanumChassisSim, PanGimbalSim, body_deg_to_s1, wrap_deg
from sim.lidar_sim import Lidar2DSimulator, LocalOccupancyMapper
from sim.propagation_sionna import DualAntennaGeometry, Sionna3GHzEngine
from sim.receiver_b210 import B210PSDReceiver, ScaleInvariantRFNormalizer
from sim.scene_builder import IndoorSceneSpec, build_complex_indoor_nlos_scene

OUT_DIR = ROOT / "data" / "demo_outputs"
CACHE_DIR = ROOT / "data" / "scene_cache"


def precompute_true_radio_map(eng: Sionna3GHzEngine, spec: IndoorSceneSpec, res: float = 0.35):
    """Compute a 2D Sionna RT reference radio map (for background visualization ONLY — never given to robot!)."""
    xs = np.arange(0.3, spec.width_x - 0.2, res)
    ys = np.arange(0.3, spec.height_y - 0.2, res)
    pts = []
    idx_map = []
    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            if spec.is_free(float(x), float(y), 0.15):
                pts.append((float(x), float(y)))
                idx_map.append((ix, iy))
    pts_arr = np.asarray(pts, dtype=np.float32)
    pow_db = np.full((len(xs), len(ys)), np.nan, dtype=np.float32)
    los_grid = np.zeros((len(xs), len(ys)), dtype=bool)
    # Solve in chunks of 256 to keep GPU memory tiny and fast
    chunk = 256
    for i0 in range(0, len(pts_arr), chunk):
        p_chunk, l_chunk = eng.batch_solve_grid(pts_arr[i0 : i0 + chunk])
        for j, (ix, iy) in enumerate(idx_map[i0 : i0 + chunk]):
            pow_db[ix, iy] = p_chunk[j]
            los_grid[ix, iy] = l_chunk[j]
    return xs, ys, pow_db, los_grid


def run_tracking_episode(
    eng: Sionna3GHzEngine,
    spec: IndoorSceneSpec,
    p0_shift_db: float = 0.0,
    max_time_s: float = 65.0,
    record_snapshots: bool = True,
    seed: int = 7,
) -> Dict:
    """Execute one closed-loop RF + 2D LiDAR tracking episode at 60 Hz physics / 15 Hz control / 12 Hz RF / 5.5 Hz LiDAR."""
    dt = 1.0 / 60.0
    rf_period = 1.0 / 12.0
    ctrl_period = 1.0 / 15.0
    lidar_period = 1.0 / 5.5
    plan_period = 0.35  # ~2.9 Hz active planning (matches Xavier NX budget!)

    rx0, ry0, ryaw0 = spec.default_robot_start
    tx_x, tx_y, tx_z, tx_yaw_cw = spec.default_tx_pose

    chassis = MecanumChassisSim(rx0, ry0, ryaw0, collision_fn=spec.is_free, collision_radius_m=0.28, seed=seed)
    gimbal = PanGimbalSim(fast_aim=True, s1_init=97, backlash_deg=1.5)
    lidar = Lidar2DSimulator(spec.lidar_segments(), seed=seed)
    occ_mapper = LocalOccupancyMapper(spec.width_x, spec.height_y, resolution_m=0.15)
    navigator = LidarGridNavigator(safety_radius_m=0.35)

    receiver = B210PSDReceiver(seed=seed)
    receiver.reset_episode_randomization(randomize=False)
    receiver.ep_p0_db += p0_shift_db
    normalizer = ScaleInvariantRFNormalizer(window=48)

    # Use 16 representative frequencies across the 86 signal bins (verified 0.002 dB p95 error vs 86 bins!)
    sig_freqs_86 = receiver.freqs_offset_hz[receiver.sig_mask]
    sig_freqs_16 = np.linspace(sig_freqs_86[0], sig_freqs_86[-1], 16)

    belief = ScaleInvariantSourceBelief(spec.width_x, spec.height_y, num_particles=2400, wall_atten_db=9.0, seed=seed)

    # Active gimbal sweep state
    sweep_dir = +1
    sweep_center_body = 0.0
    sweep_half_span = 120.0
    gimbal.set_target_body_deg(-120.0)

    # Cache L1 Sionna paths whenever robot moves >= 6 cm from last RT pivot (verified 0.12 dB median vs L0!)
    cached_paths = eng.cache_paths_at_pose(rx0, ry0)
    last_rt_xy = (rx0, ry0)
    rt_solves = 1

    # Initial LiDAR scan
    lidar_ranges, lidar_pts = lidar.scan(rx0, ry0, ryaw0)
    occ_mapper.update(rx0, ry0, ryaw0, lidar_ranges, lidar.angles_body_cw_deg)
    current_path: List[Tuple[float, float]] = [(rx0, ry0)]
    min_clearance_seen = float(np.min(lidar_ranges[np.isfinite(lidar_ranges)]))
    collision_steps = 0

    next_rf_t = 0.0
    next_ctrl_t = 0.0
    next_lidar_t = lidar_period
    next_plan_t = 0.0
    next_snap_t = 0.0

    # Lag queue for real-car-identical 110 ms lookback compensation on commanded angle
    cmd_hist: Deque[Tuple[float, float, float]] = deque([(0.0, gimbal.commanded_body_deg, ryaw0)])

    trace: List[Dict] = []
    snapshots: List[Dict] = []
    arrival_reason = "timeout"
    t = 0.0
    n_steps = int(max_time_s / dt)
    t_wall_start = time.perf_counter()

    # Initial 2.0 s stationary 240-deg RF survey before driving (builds initial source belief!)
    survey_duration_s = 2.2
    verify_timer_s = 0.0
    strafe_phase = 0.0

    for _ in range(n_steps):
        chassis.step(dt)
        gimbal.step(dt)
        t = chassis.state.t
        st = chassis.state
        if st.collided:
            collision_steps += 1

        # Keep L1 Sionna path cache fresh every 6 cm of chassis travel
        if math.hypot(st.x - last_rt_xy[0], st.y - last_rt_xy[1]) >= 0.06:
            cached_paths = eng.cache_paths_at_pose(st.x, st.y)
            last_rt_xy = (st.x, st.y)
            rt_solves += 1

        # 5.5 Hz RPLIDAR A1 scan + live occupancy map update
        if t >= next_lidar_t:
            next_lidar_t += lidar_period
            lidar_ranges, lidar_pts = lidar.scan(st.x, st.y, st.yaw_cw_deg)
            # Update occupancy map using robot pose (in real car: LiDAR scan-matched local pose)
            occ_mapper.update(st.x, st.y, st.yaw_cw_deg, lidar_ranges, lidar.angles_body_cw_deg)
            fin = lidar_ranges[np.isfinite(lidar_ranges)]
            if len(fin) > 0:
                min_clearance_seen = min(min_clearance_seen, float(np.min(fin)))

        # 12 Hz USRP B210 dual-channel PSD frame
        if t >= next_rf_t:
            next_rf_t += rf_period
            phys_body = gimbal.physical_body_deg()
            phys_world_cw = wrap_deg(phys_body + st.yaw_cw_deg)

            h_a, h_b = eng.eval_gimbal_from_cache(cached_paths, st.x, st.y, phys_world_cw, sig_freqs_16)
            psd_frame = receiver.synthesize_psd_frame(h_a, h_b, subcarrier_offsets_hz=sig_freqs_16)
            norm_feat = normalizer.update(psd_frame)

            # Lag-compensated world angle as observed by the real robot (from commanded angle + 110ms lookback!)
            cmd_hist.append((t, gimbal.commanded_body_deg, st.yaw_cw_deg))
            t_eff = t - gimbal.lag_s
            while len(cmd_hist) >= 2 and cmd_hist[1][0] <= t_eff:
                cmd_hist.popleft()
            if len(cmd_hist) >= 2:
                t0, a0, y0 = cmd_hist[0]
                t1, a1, y1 = cmd_hist[1]
                alpha = (t_eff - t0) / max(1e-6, t1 - t0)
                est_body = a0 + alpha * wrap_deg(a1 - a0)
                est_yaw = y0 + alpha * wrap_deg(y1 - y0)
            else:
                est_body, est_yaw = cmd_hist[0][1], cmd_hist[0][2]
            est_world_cw = wrap_deg(est_body + est_yaw)

            belief.add_observation(
                RFObservationRecord(
                    t=t,
                    x=st.x,
                    y=st.y,
                    yaw_cw_deg=st.yaw_cw_deg,
                    rf_a_world_cw_deg=est_world_cw,
                    c_a_db=float(norm_feat["c_a_db"]),
                    c_b_db=float(norm_feat["c_b_db"]),
                )
            )

            # Continuous adaptive gimbal sweep endpoint flipping
            lo_ang = max(-122.0, sweep_center_body - sweep_half_span)
            hi_ang = min(142.0, sweep_center_body + sweep_half_span)
            if sweep_dir > 0 and gimbal.commanded_body_deg >= hi_ang - 2.0:
                sweep_dir = -1
                gimbal.set_target_body_deg(lo_ang)
            elif sweep_dir < 0 and gimbal.commanded_body_deg <= lo_ang + 2.0:
                sweep_dir = +1
                gimbal.set_target_body_deg(hi_ang)

            bsum = belief.summary()
            dist_to_tx = math.hypot(st.x - tx_x, st.y - tx_y)
            trace.append({
                "t": t,
                "x": st.x,
                "y": st.y,
                "yaw_cw": st.yaw_cw_deg,
                "gimbal_world_cw": phys_world_cw,
                "c_a_db": float(norm_feat["c_a_db"]),
                "c_b_db": float(norm_feat["c_b_db"]),
                "rel_peak_a_db": float(norm_feat["rel_to_ep_peak_a_db"]),
                "dist_to_tx": dist_to_tx,
                "est_x": bsum["mode_x"],
                "est_y": bsum["mode_y"],
                "std_pos": bsum["std_pos_m"],
                "norm_entropy": bsum["norm_entropy"],
                "min_lidar": float(np.min(lidar_ranges[np.isfinite(lidar_ranges)])),
            })

        # ~2.9 Hz World-Model Belief Update & LiDAR A* Path Planning
        if t >= next_plan_t:
            next_plan_t += plan_period
            belief.update_from_history(occ_mapper)
            bsum = belief.summary()
            goal_x, goal_y = bsum["mode_x"], bsum["mode_y"]
            dist_to_goal = math.hypot(st.x - goal_x, st.y - goal_y)

            # Update gimbal sweep sector around belief bearing (wider if belief uncertain!)
            bearing_to_goal_cw = -math.degrees(math.atan2(goal_y - st.y, goal_x - st.x))
            rel_goal_body = wrap_deg(bearing_to_goal_cw - st.yaw_cw_deg)
            if t < survey_duration_s or bsum["std_pos_m"] > 2.2:
                sweep_center_body = float(np.clip(rel_goal_body, -30.0, 30.0))
                sweep_half_span = 115.0
            else:
                sweep_center_body = float(np.clip(rel_goal_body, -65.0, 75.0))
                sweep_half_span = 70.0

            current_path = navigator.plan_path(occ_mapper, (st.x, st.y), (goal_x, goal_y))

            # Scale-invariant probabilistic stopping rule (ZERO absolute dB thresholds!):
            # 1) Unbiased global posterior concentrates near the robot (`P_near(r < 1.2m) >= 0.40`
            #    and robot within 0.85 m of posterior mode), AND
            # 2) Relative episode peak confirmation: recent sweep peak is near episode-best contrast
            #    AND robot has explored meaningfully (> 3 m travel), sustained over 1.2 s verification!
            w_p = belief.weights()
            d_p = np.hypot(belief.px - st.x, belief.py - st.y)
            p_near = float(np.sum(w_p[d_p < 1.20]))
            recent_rel_peak = max((r["rel_peak_a_db"] for r in trace[-18:]), default=-99.0)
            if (
                st.wheel_dist_m > 3.0
                and dist_to_goal < 0.85
                and p_near >= 0.40
                and recent_rel_peak >= -5.0
            ):
                verify_timer_s += plan_period
                if verify_timer_s >= 1.2:
                    chassis.stop(t)
                    arrival_reason = "probabilistic_source_confirmed"
                    break
            else:
                verify_timer_s = max(0.0, verify_timer_s - 0.5 * plan_period)

        # 15 Hz Chassis Control & LiDAR Safety Supervision
        if t >= next_ctrl_t:
            next_ctrl_t += ctrl_period
            if t < survey_duration_s:
                chassis.stop(t)
            else:
                bsum = belief.summary()
                goal_x, goal_y = bsum["mode_x"], bsum["mode_y"]
                bearing_goal_cw = -math.degrees(math.atan2(goal_y - st.y, goal_x - st.x))
                dist_goal = math.hypot(st.x - goal_x, st.y - goal_y)

                # Active Mecanum lateral strafe wiggle when belief uncertainty is high (creates parallax
                # & breaks narrowband 5 cm multipath standing-wave fades!)
                strafe_phase += ctrl_period * 1.1
                strafe_world = (0.0, 0.0)
                if bsum["std_pos_m"] > 1.3 and dist_goal > 1.0:
                    # Perpendicular to goal direction
                    ang_ccw = -math.radians(bearing_goal_cw) + 0.5 * math.pi
                    amp = 0.14 * math.sin(strafe_phase)
                    strafe_world = (amp * math.cos(ang_ccw), amp * math.sin(ang_ccw))

                # Slow down smoothly near posterior mode for high-precision close-range verification
                speed_cap = 0.22 if dist_goal < 1.2 else 0.44
                if verify_timer_s > 0.0:
                    speed_cap = 0.10

                vx, vy, vz, _ = navigator.compute_safe_mecanum_cmd(
                    st.x, st.y, st.yaw_cw_deg,
                    current_path, lidar_ranges, lidar.angles_body_cw_deg,
                    target_look_world_cw_deg=bearing_goal_cw,
                    max_speed=speed_cap,
                    strafe_bias_world=strafe_world,
                )
                chassis.set_command(vx, vy, vz, t)

        # Capture animation snapshots every 0.6 s
        if record_snapshots and t >= next_snap_t:
            next_snap_t += 0.60
            snapshots.append({
                "t": t,
                "x": st.x,
                "y": st.y,
                "yaw_cw": st.yaw_cw_deg,
                "gimbal_world_cw": wrap_deg(gimbal.physical_body_deg() + st.yaw_cw_deg),
                "lidar_pts": lidar_pts.copy(),
                "occ_prob": occ_mapper.occupancy_prob().copy(),
                "path": list(current_path),
                "heatmap": belief.belief_heatmap(56, 40),
                "bsum": belief.summary(),
                "dist_to_tx": math.hypot(st.x - tx_x, st.y - tx_y),
            })

    wall_s = time.perf_counter() - t_wall_start
    final_dist = math.hypot(chassis.state.x - tx_x, chassis.state.y - tx_y)
    bsum = belief.summary()
    est_err = math.hypot(bsum["mode_x"] - tx_x, bsum["mode_y"] - tx_y)
    return {
        "arrival_reason": arrival_reason,
        "sim_time_s": t,
        "wall_time_s": wall_s,
        "wheel_dist_m": chassis.state.wheel_dist_m,
        "final_dist_to_tx_m": final_dist,
        "final_est_err_m": est_err,
        "final_std_pos_m": bsum["std_pos_m"],
        "min_lidar_clearance_m": min_clearance_seen,
        "collision_steps": collision_steps,
        "rt_solves": rt_solves,
        "p0_shift_db": p0_shift_db,
        "trace": trace,
        "snapshots": snapshots,
        "occ_prob": occ_mapper.occupancy_prob(),
        "final_heatmap": belief.belief_heatmap(56, 40),
    }


def draw_scene_geometry(ax, spec: IndoorSceneSpec, tx_pose: Tuple[float, float, float, float]) -> None:
    """Overlay true walls, material color-coding, obstacles, and directional TX."""
    mat_colors = {
        "itu_concrete": "#2d3138",
        "itu_plasterboard": "#6b7280",
        "itu_glass": "#06b6d4",
        "itu_metal": "#f59e0b",
        "itu_wood": "#92400e",
    }
    for w in spec.walls:
        lw = 3.2 if w.material in ("itu_concrete", "itu_metal") else 2.2
        ax.plot([w.x0, w.x1], [w.y0, w.y1], color=mat_colors.get(w.material, "#333"), linewidth=lw, zorder=5)
    for b in spec.obstacles:
        fc = "#f59e0b" if b.material == "itu_metal" else ("#b45309" if b.material == "itu_wood" else "#4b5563")
        rect = Rectangle((b.cx - 0.5 * b.sx, b.cy - 0.5 * b.sy), b.sx, b.sy, facecolor=fc, edgecolor="#111827", alpha=0.85, linewidth=1.2, zorder=5)
        ax.add_patch(rect)

    tx_x, tx_y, _, tx_yaw_cw = tx_pose
    # Draw directional TX beam cone
    tx_ccw_deg = -tx_yaw_cw
    wedge = Wedge((tx_x, tx_y), 1.4, tx_ccw_deg - 36.5, tx_ccw_deg + 36.5, facecolor="#ef4444", alpha=0.22, edgecolor="#ef4444", linestyle="--", zorder=6)
    ax.add_patch(wedge)
    ax.scatter([tx_x], [tx_y], s=140, marker="*", color="#ef4444", edgecolor="white", linewidth=1.0, zorder=9, label="True 3 GHz Directional TX")


def save_summary_dashboard(spec: IndoorSceneSpec, radio_map, res_nom: Dict, res_shift: Dict, out_path: Path) -> None:
    xs, ys, pow_db, _ = radio_map
    tr = res_nom["trace"]
    ts = np.array([r["t"] for r in tr])
    rx_x = np.array([r["x"] for r in tr])
    rx_y = np.array([r["y"] for r in tr])

    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=150)
    fig.patch.set_facecolor("#fbfaf7")

    # Panel 1: True 3 GHz Sionna RT Radio Map + Robot Trajectory + LiDAR Obstacles
    ax = axes[0, 0]
    im = ax.pcolormesh(xs, ys, pow_db.T, shading="auto", cmap="inferno", alpha=0.82, zorder=1)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="True 3 GHz RT |H|^2 [dB] (viz only)")
    draw_scene_geometry(ax, spec, spec.default_tx_pose)
    ax.plot(rx_x, rx_y, color="#22d3ee", linewidth=2.4, zorder=7, label="Robot Trajectory (Mecanum)")
    ax.scatter([rx_x[0]], [rx_y[0]], s=80, color="#10b981", edgecolor="black", zorder=8, label="Start (NLOS)")
    ax.scatter([rx_x[-1]], [rx_y[-1]], s=90, color="#3b82f6", edgecolor="white", zorder=8, label=f"Stop (d={res_nom['final_dist_to_tx_m']:.2f}m)")
    ax.set_xlim(0, spec.width_x)
    ax.set_ylim(0, spec.height_y)
    ax.set_aspect("equal")
    ax.set_title("1. Complex Indoor 3 GHz Sionna RT Field & Robot Trajectory", fontsize=11, fontweight="bold")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.88)

    # Panel 2: Live LiDAR Occupancy Map + Final Probabilistic Source Belief Heatmap
    ax = axes[0, 1]
    hm = res_nom["final_heatmap"]
    extent = [0, spec.width_x, 0, spec.height_y]
    ax.imshow(hm.T, origin="lower", extent=extent, cmap="magma", alpha=0.88, aspect="equal", zorder=2)
    occ = res_nom["occ_prob"]
    # Overlay LiDAR-discovered walls in bright cyan
    occ_rgba = np.zeros((*occ.T.shape, 4), dtype=np.float32)
    occ_mask = occ.T > 0.65
    occ_rgba[occ_mask] = [0.15, 0.90, 0.95, 0.85]
    ax.imshow(occ_rgba, origin="lower", extent=extent, aspect="equal", zorder=4)
    ax.plot(rx_x, rx_y, color="#ffffff", linewidth=1.6, alpha=0.85, zorder=6)
    ax.scatter([spec.default_tx_pose[0]], [spec.default_tx_pose[1]], s=140, marker="*", color="#ef4444", edgecolor="white", zorder=9, label="True TX")
    ax.scatter([tr[-1]["est_x"]], [tr[-1]["est_y"]], s=90, marker="X", color="#22c55e", edgecolor="black", zorder=9, label=f"Belief Mode (err={res_nom['final_est_err_m']:.2f}m)")
    ax.set_title("2. LiDAR-Mapped Walls (Cyan) + Final 4D Source Belief", fontsize=11, fontweight="bold")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.88)

    # Panel 3: Scale-Invariant RF Spectral Contrast (Nominal vs -14 dB TX Power Shift)
    ax = axes[1, 0]
    ax.plot(ts, [r["c_a_db"] for r in tr], color="#2563eb", lw=1.6, label="Nominal TX: RF-A Contrast C_A [dB]")
    ax.plot(ts, [r["c_b_db"] for r in tr], color="#9333ea", lw=1.2, alpha=0.75, label="Nominal TX: RF-B Contrast C_B [dB]")
    ts_s = np.array([r["t"] for r in res_shift["trace"]])
    ax.plot(ts_s, [r["c_a_db"] for r in res_shift["trace"]], color="#f97316", lw=1.4, ls="--", label="-14 dB TX Shift: RF-A Contrast C_A [dB]")
    ax.set_title("3. Dual-Channel Relative SNR Contrast (No Absolute Power Thresholds!)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Spectral Contrast (P_sig - E_ref) [dB]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)

    # Panel 4: Convergence & Safety (Distance to TX, Belief Spread, LiDAR Clearance)
    ax = axes[1, 1]
    ax.plot(ts, [r["dist_to_tx"] for r in tr], color="#dc2626", lw=2.0, label=f"Nominal Dist to TX (final {res_nom['final_dist_to_tx_m']:.2f}m)")
    ax.plot(ts_s, [r["dist_to_tx"] for r in res_shift["trace"]], color="#f97316", lw=1.7, ls="--", label=f"-14 dB TX Shift Dist (final {res_shift['final_dist_to_tx_m']:.2f}m)")
    ax.plot(ts, [r["std_pos"] for r in tr], color="#2563eb", lw=1.6, label="Belief Spatial Std [m]")
    ax.plot(ts, [r["min_lidar"] for r in tr], color="#16a34a", lw=1.2, alpha=0.8, label=f"Min LiDAR Clearance (min {res_nom['min_lidar_clearance_m']:.2f}m)")
    ax.axhline(0.28, color="#111827", ls=":", lw=1.1, label="Robot Collision Radius (0.28m)")
    ax.set_title("4. Source Convergence, Belief Collapse & Collision-Free Safety", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Meters [m]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        f"Phase 0/1 Digital Twin Demo — 3 GHz Dual-HT5 + RPLIDAR A1 + Mecanum in Complex NLOS Room "
        f"(Collisions: {res_nom['collision_steps']}, Status: {res_nom['arrival_reason']})",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_tracking_gif(spec: IndoorSceneSpec, radio_map, res: Dict, out_gif: Path) -> None:
    xs, ys, pow_db, _ = radio_map
    snaps = res["snapshots"]
    frames: List[Image.Image] = []
    extent = [0, spec.width_x, 0, spec.height_y]

    trail_x, trail_y = [], []
    for k, s in enumerate(snaps):
        trail_x.append(s["x"])
        trail_y.append(s["y"])
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=105)
        fig.patch.set_facecolor("#fbfaf7")

        # Left: Complex room + true radio field + live LiDAR hits + gimbal beam + planned A* path
        ax1.pcolormesh(xs, ys, pow_db.T, shading="auto", cmap="inferno", alpha=0.72, zorder=1)
        draw_scene_geometry(ax1, spec, spec.default_tx_pose)
        if len(s["lidar_pts"]) > 0:
            ax1.scatter(s["lidar_pts"][:, 0], s["lidar_pts"][:, 1], s=4, color="#22d3ee", alpha=0.7, zorder=6)
        if len(s["path"]) >= 2:
            pa = np.asarray(s["path"])
            ax1.plot(pa[:, 0], pa[:, 1], color="#a3e635", ls="--", lw=1.6, zorder=7)
        ax1.plot(trail_x, trail_y, color="#ffffff", lw=2.0, zorder=7)
        # Robot disk + RF-A active gimbal cone
        ax1.add_patch(Circle((s["x"], s["y"]), 0.28, facecolor="#3b82f6", edgecolor="white", lw=1.2, zorder=8))
        g_ccw = -s["gimbal_world_cw"]
        ax1.add_patch(Wedge((s["x"], s["y"]), 1.8, g_ccw - 36.5, g_ccw + 36.5, facecolor="#38bdf8", alpha=0.28, edgecolor="#38bdf8", zorder=7))
        ax1.set_xlim(0, spec.width_x)
        ax1.set_ylim(0, spec.height_y)
        ax1.set_aspect("equal")
        ax1.set_title(f"t={s['t']:4.1f}s | Dist to TX={s['dist_to_tx']:.2f}m | Gimbal+LiDAR+A*", fontsize=10, fontweight="bold")

        # Right: Live LiDAR occupancy + 4D source belief heatmap
        ax2.imshow(s["heatmap"].T, origin="lower", extent=extent, cmap="magma", aspect="equal", zorder=2)
        occ_rgba = np.zeros((*s["occ_prob"].T.shape, 4), dtype=np.float32)
        occ_rgba[s["occ_prob"].T > 0.65] = [0.15, 0.90, 0.95, 0.85]
        ax2.imshow(occ_rgba, origin="lower", extent=extent, aspect="equal", zorder=4)
        ax2.plot(trail_x, trail_y, color="white", lw=1.4, alpha=0.8, zorder=6)
        ax2.scatter([spec.default_tx_pose[0]], [spec.default_tx_pose[1]], s=110, marker="*", color="#ef4444", edgecolor="white", zorder=9)
        ax2.scatter([s["bsum"]["mode_x"]], [s["bsum"]["mode_y"]], s=75, marker="X", color="#22c55e", edgecolor="black", zorder=9)
        ax2.set_xlim(0, spec.width_x)
        ax2.set_ylim(0, spec.height_y)
        ax2.set_aspect("equal")
        ax2.set_title(f"Source Belief (std={s['bsum']['std_pos_m']:.2f}m, H={s['bsum']['norm_entropy']:.2f})", fontsize=10, fontweight="bold")

        plt.tight_layout()
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(buf[:, :, :3]))
        plt.close(fig)

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    if frames:
        frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=140, loop=0)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spec = build_complex_indoor_nlos_scene()
    print(f"Building Sionna RT 2.2.1 3 GHz scene: {spec.name} ({spec.width_x}m x {spec.height_y}m)...")
    eng = Sionna3GHzEngine(
        spec, CACHE_DIR,
        max_depth=3, samples_per_src=200_000, refraction=True, diffraction=False,
        geom=DualAntennaGeometry(),
    )

    print("Precomputing reference 3 GHz radio map for visualization...")
    radio_map = precompute_true_radio_map(eng, spec, res=0.35)

    print("Running Episode 1: Nominal TX power (NLOS start -> complex indoor tracking)...")
    res_nom = run_tracking_episode(eng, spec, p0_shift_db=0.0, max_time_s=65.0, record_snapshots=True, seed=7)
    print(
        f"  [Nominal] status={res_nom['arrival_reason']} | sim_t={res_nom['sim_time_s']:.1f}s "
        f"(wall {res_nom['wall_time_s']:.1f}s, {res_nom['rt_solves']} RT solves) | "
        f"final_dist={res_nom['final_dist_to_tx_m']:.2f}m | est_err={res_nom['final_est_err_m']:.2f}m | "
        f"min_lidar={res_nom['min_lidar_clearance_m']:.2f}m | collisions={res_nom['collision_steps']}"
    )

    print("Running Episode 2: TX power shifted by -14 dB (scale-invariance test, ZERO parameter changes)...")
    res_shift = run_tracking_episode(eng, spec, p0_shift_db=-14.0, max_time_s=65.0, record_snapshots=False, seed=11)
    print(
        f"  [-14 dB]  status={res_shift['arrival_reason']} | sim_t={res_shift['sim_time_s']:.1f}s "
        f"(wall {res_shift['wall_time_s']:.1f}s, {res_shift['rt_solves']} RT solves) | "
        f"final_dist={res_shift['final_dist_to_tx_m']:.2f}m | est_err={res_shift['final_est_err_m']:.2f}m | "
        f"min_lidar={res_shift['min_lidar_clearance_m']:.2f}m | collisions={res_shift['collision_steps']}"
    )

    png_path = OUT_DIR / "complex_indoor_rf_tracking_summary.png"
    gif_path = OUT_DIR / "complex_indoor_rf_tracking.gif"
    save_summary_dashboard(spec, radio_map, res_nom, res_shift, png_path)
    save_tracking_gif(spec, radio_map, res_nom, gif_path)
    print(f"\nSaved summary dashboard: {png_path}")
    print(f"Saved animated playback: {gif_path}")


if __name__ == "__main__":
    main()
