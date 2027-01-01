"""Closed-Loop Unseen-Room Generalization & Ablation Benchmark (8 Completely Unseen Test Rooms).

Evaluates across rooms 40..47 (spanning all 6 complex indoor archetypes, never seen in training or val!),
with:
  - Exact Sionna RT 2.2.1 3 GHz dual-staggered H-pol HT5 multipath physics
  - Exact USRP B210 216-bin dBFS/bin PSD with randomized unknown TX power P0 in [-15, +15] dB
  - Realistic Mecanum wheel slip + IMU gyro drift corrected purely by 2D LiDAR Scan Matching (ZERO GT pose!)
  - Zero hardcoded absolute power thresholds!

Compares 3 methods under identical seeds & room/TX conditions:
  1. `B1_GreedyRF`      : Reactive max-contrast bearing follower + LiDAR obstacle avoidance (no belief / no WM)
  2. `B3_GeoBelief`     : Phase-1 analytical wall-count 4D Belief + LiDAR A* + LiDAR SLAM
  3. `Ours_SpatialEM_WM`: Trained ONNX Spatial EM World Model + Heteroscedastic 4D Belief + Active EIG Planner + LiDAR SLAM
"""

from __future__ import annotations

from collections import deque
import json
import math
import sys
import time
from pathlib import Path
from typing import Deque, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Wedge
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.active_rf_lidar_tracker import (
    LidarGridNavigator,
    RFObservationRecord,
    ScaleInvariantSourceBelief,
    clamp_gimbal_window,
)
from control.world_model_planner import ONNXSpatialEMWorldModel, WorldModelSourceBelief
from control.world_model_planner_v2 import ONNXSpatialEMWorldModelV2, WorldModelV2SourceBelief
from sim.gimbal_mecanum import MecanumChassisSim, PanGimbalSim, wrap_deg
from sim.lidar_sim import Lidar2DSimulator, LocalOccupancyMapper
from sim.lidar_slam import LidarScanMatcher
from sim.procedural_rooms import generate_procedural_room
from sim.propagation_sionna import DualAntennaGeometry, Sionna3GHzEngine
from sim.receiver_b210 import B210PSDReceiver, ScaleInvariantRFNormalizer
from sim.scene_builder import IndoorSceneSpec

CACHE_DIR = ROOT / "data" / "scene_cache"
DEPLOY_DIR = ROOT / "deployment"
OUT_DIR = ROOT / "data" / "demo_outputs"


def run_episode_method(
    method: str,
    eng: Sionna3GHzEngine,
    spec: IndoorSceneSpec,
    wm: ONNXSpatialEMWorldModel | ONNXSpatialEMWorldModelV2 | None,
    p0_shift_db: float,
    max_time_s: float = 65.0,
    seed: int = 0,
) -> Dict:
    dt = 1.0 / 60.0
    rf_period = 1.0 / 12.0
    ctrl_period = 1.0 / 15.0
    lidar_period = 1.0 / 5.5
    plan_period = 0.45  # ~2.2 Hz active planning (fits comfortably inside Xavier NX budget!)

    rx0, ry0, ryaw0 = spec.default_robot_start
    tx_x, tx_y, tx_z, tx_yaw = spec.default_tx_pose

    chassis = MecanumChassisSim(rx0, ry0, ryaw0, collision_fn=spec.is_free, collision_radius_m=0.28, seed=seed)
    gimbal = PanGimbalSim(fast_aim=True, s1_init=97, backlash_deg=1.5)
    lidar = Lidar2DSimulator(spec.lidar_segments(), seed=seed)
    occ_mapper = LocalOccupancyMapper(spec.width_x, spec.height_y, resolution_m=0.15)
    slam = LidarScanMatcher()
    slam.reset(rx0, ry0, ryaw0)
    navigator = LidarGridNavigator(safety_radius_m=0.35)

    receiver = B210PSDReceiver(seed=seed)
    receiver.reset_episode_randomization(randomize=False)
    receiver.ep_p0_db += p0_shift_db
    normalizer = ScaleInvariantRFNormalizer(window=48)
    sig_freqs_86 = receiver.freqs_offset_hz[receiver.sig_mask]
    sig_freqs_16 = np.linspace(sig_freqs_86[0], sig_freqs_86[-1], 16)

    belief_geo = (
        ScaleInvariantSourceBelief(
            spec.width_x, spec.height_y, num_particles=1536, wall_atten_db=9.0,
            use_invariant_likelihood=(method != "B3_E1_LegacyBelief"), seed=seed,
        )
        if method in ("B3_GeoBelief", "B3_E1_LegacyBelief")
        else None
    )
    belief_wm = None
    if method == "Ours_SpatialEM_WM":
        belief_wm = WorldModelSourceBelief(wm, spec.width_x, spec.height_y, num_particles=1536, seed=seed)
    elif method == "Ours_V2_PureAStar":
        belief_wm = WorldModelV2SourceBelief(
            wm, spec.width_x, spec.height_y, num_particles=1536, use_active_planner=False, seed=seed
        )
    elif method == "Ours_V2_ActivePOMDP":
        belief_wm = WorldModelV2SourceBelief(
            wm, spec.width_x, spec.height_y, num_particles=1536, use_active_planner=True, seed=seed
        )

    sweep_dir = +1
    sweep_center_body, sweep_half_span = clamp_gimbal_window(0.0, 110.0)
    gimbal.set_target_body_deg(sweep_center_body - sweep_half_span)

    cached_paths = eng.cache_paths_at_pose(rx0, ry0)
    last_rt_xy = (rx0, ry0)

    lidar_ranges, _ = lidar.scan(rx0, ry0, ryaw0)
    est_x, est_y, est_yaw = slam.update(occ_mapper, lidar_ranges, lidar.angles_body_cw_deg, rx0, ry0, ryaw0)
    last_scan_pose = (est_x, est_y, est_yaw)
    vx_meas, vy_meas = 0.0, 0.0
    current_path: List[Tuple[float, float]] = [(est_x, est_y)]
    min_clear = float(np.min(lidar_ranges[np.isfinite(lidar_ranges)]))
    collisions = 0
    collision_events = 0
    prev_collided = False
    min_tx_dist = math.hypot(rx0 - tx_x, ry0 - tx_y)
    first_arrive_t: float = -1.0

    next_rf_t, next_ctrl_t, next_lidar_t, next_plan_t = 0.0, 0.0, lidar_period, 0.0
    cmd_hist: Deque[Tuple[float, float, float]] = deque([(0.0, gimbal.commanded_body_deg, est_yaw)])
    recent_rf: Deque[Tuple[float, float]] = deque(maxlen=24)  # (world_cw, c_a) for B1 greedy

    traj_xy: List[Tuple[float, float]] = [(rx0, ry0)]
    rel_peak_hist: List[float] = []
    arrival_reason = "timeout"
    survey_s = 2.0
    verify_s = 0.0
    strafe_phase = 0.0
    greedy_bearing_cw = ryaw0
    goal_xy = (est_x, est_y)
    plan_latencies_ms: List[float] = []
    t = 0.0

    for _ in range(int(max_time_s / dt)):
        vx_meas, vy_meas, _, _ = chassis.step(dt)
        gimbal.step(dt)
        st = chassis.state
        t = st.t
        if st.collided:
            collisions += 1
            if not prev_collided:
                collision_events += 1
        prev_collided = st.collided
        d_tx_now = math.hypot(st.x - tx_x, st.y - tx_y)
        if d_tx_now < min_tx_dist:
            min_tx_dist = d_tx_now
        if first_arrive_t < 0.0 and d_tx_now <= 1.0:
            first_arrive_t = t

        # Propagate local SLAM estimate using ONLY noisy odometry between LiDAR frames
        est_x, est_y, est_yaw = slam.predict_from_odom(st.odom_x, st.odom_y, st.odom_yaw_cw_deg)

        if math.hypot(st.x - last_rt_xy[0], st.y - last_rt_xy[1]) >= 0.07:
            cached_paths = eng.cache_paths_at_pose(st.x, st.y)
            last_rt_xy = (st.x, st.y)

        # 5.5 Hz RPLIDAR A1 scan + scan-matching SLAM update (zero GT pose!)
        if t >= next_lidar_t:
            next_lidar_t += lidar_period
            lidar_ranges, _ = lidar.scan(st.x, st.y, st.yaw_cw_deg)
            est_x, est_y, est_yaw = slam.update(
                occ_mapper, lidar_ranges, lidar.angles_body_cw_deg, st.odom_x, st.odom_y, st.odom_yaw_cw_deg
            )
            last_scan_pose = (est_x, est_y, est_yaw)
            fin = lidar_ranges[np.isfinite(lidar_ranges)]
            if len(fin) > 0:
                min_clear = min(min_clear, float(np.min(fin)))

        # 12 Hz USRP B210 PSD frame
        if t >= next_rf_t:
            next_rf_t += rf_period
            phys_world_cw = wrap_deg(gimbal.physical_body_deg() + st.yaw_cw_deg)
            h_a, h_b = eng.eval_gimbal_from_cache(cached_paths, st.x, st.y, phys_world_cw, sig_freqs_16)
            psd_frame = receiver.synthesize_psd_frame(h_a, h_b, subcarrier_offsets_hz=sig_freqs_16)
            nf = normalizer.update(psd_frame)

            # Real-car 110 ms lag lookback using ONLY SLAM-estimated yaw!
            cmd_hist.append((t, gimbal.commanded_body_deg, est_yaw))
            t_eff = t - gimbal.lag_s
            while len(cmd_hist) >= 2 and cmd_hist[1][0] <= t_eff:
                cmd_hist.popleft()
            if len(cmd_hist) >= 2:
                t0, a0, y0 = cmd_hist[0]
                t1, a1, y1 = cmd_hist[1]
                alpha = (t_eff - t0) / max(1e-6, t1 - t0)
                obs_body = a0 + alpha * wrap_deg(a1 - a0)
                obs_yaw = y0 + alpha * wrap_deg(y1 - y0)
            else:
                obs_body, obs_yaw = cmd_hist[0][1], cmd_hist[0][2]
            obs_world_cw = wrap_deg(obs_body + obs_yaw)

            rec = RFObservationRecord(
                t=t, x=est_x, y=est_y, yaw_cw_deg=est_yaw,
                rf_a_world_cw_deg=obs_world_cw,
                c_a_db=float(nf["c_a_db"]), c_b_db=float(nf["c_b_db"]),
            )
            if belief_geo is not None:
                belief_geo.add_observation(rec)
            elif belief_wm is not None:
                belief_wm.add_observation(rec)
            recent_rf.append((obs_world_cw, float(nf["c_a_db"])))
            rel_peak_hist.append(float(nf["rel_to_ep_peak_a_db"]))
            traj_xy.append((st.x, st.y))

            # Continuously sweep gimbal between [lo_ang, hi_ang] — always update target when window shifts!
            lo_ang = max(-122.0, sweep_center_body - sweep_half_span)
            hi_ang = min(142.0, sweep_center_body + sweep_half_span)
            if sweep_dir > 0:
                if gimbal.commanded_body_deg >= hi_ang - 2.5:
                    sweep_dir = -1
                    gimbal.set_target_body_deg(lo_ang)
                else:
                    gimbal.set_target_body_deg(hi_ang)
            else:
                if gimbal.commanded_body_deg <= lo_ang + 2.5:
                    sweep_dir = +1
                    gimbal.set_target_body_deg(hi_ang)
                else:
                    gimbal.set_target_body_deg(lo_ang)

        # ~2.2 Hz Planning Step
        if t >= next_plan_t:
            next_plan_t += plan_period
            tp0 = time.perf_counter()

            if method == "B1_GreedyRF":
                if len(recent_rf) >= 6:
                    best_ang, _ = max(recent_rf, key=lambda x: x[1])
                    greedy_bearing_cw = wrap_deg(greedy_bearing_cw + 0.45 * wrap_deg(best_ang - greedy_bearing_cw))
                ang_ccw = -math.radians(greedy_bearing_cw)
                goal_xy = (
                    float(np.clip(est_x + 2.5 * math.cos(ang_ccw), 0.5, spec.width_x - 0.5)),
                    float(np.clip(est_y + 2.5 * math.sin(ang_ccw), 0.5, spec.height_y - 0.5)),
                )
                sweep_center_body = float(np.clip(wrap_deg(greedy_bearing_cw - est_yaw), -65.0, 75.0))
                sweep_half_span = 75.0
                current_path = navigator.plan_path(occ_mapper, (est_x, est_y), goal_xy)
                # Greedy stopping: relative peak turnover after travel (still no absolute dB threshold!)
                if st.wheel_dist_m > 3.5 and len(rel_peak_hist) > 24:
                    if max(rel_peak_hist[-12:]) < -3.5 and max(rel_peak_hist[-24:-12]) > -0.5:
                        verify_s += plan_period
                        if verify_s >= 1.2:
                            chassis.stop(t)
                            arrival_reason = "greedy_turnover_stop"
                            break
                    else:
                        verify_s = 0.0

            elif method in ("B3_GeoBelief", "B3_E1_LegacyBelief"):
                assert belief_geo is not None
                belief_geo.update_from_history(occ_mapper)
                bsum = belief_geo.summary()
                goal_xy = (float(bsum["mode_x"]), float(bsum["mode_y"]))
                dist_g = math.hypot(est_x - goal_xy[0], est_y - goal_xy[1])
                bear_cw = -math.degrees(math.atan2(goal_xy[1] - est_y, goal_xy[0] - est_x))
                rel_b = wrap_deg(bear_cw - est_yaw)
                sweep_center_body, sweep_half_span = clamp_gimbal_window(
                    rel_b, 110.0 if float(bsum["std_pos_m"]) > 2.2 else 70.0
                )
                current_path = navigator.plan_path(occ_mapper, (est_x, est_y), goal_xy)

                w_p = belief_geo.weights()
                p_near = float(np.sum(w_p[np.hypot(belief_geo.px - est_x, belief_geo.py - est_y) < 1.10]))
                rec_rel = max(rel_peak_hist[-18:], default=-99.0)
                if st.wheel_dist_m > 2.5 and dist_g < 0.42 and p_near >= 0.42 and rec_rel >= -5.0:
                    verify_s += plan_period
                    if verify_s >= 0.9:
                        chassis.stop(t)
                        arrival_reason = "probabilistic_confirmed"
                        break
                else:
                    verify_s = max(0.0, verify_s - 0.5 * plan_period)

            else:  # Ours_SpatialEM_WM
                assert belief_wm is not None
                belief_wm.update(occ_mapper)
                goal_xy, sweep_center_body, sweep_half_span, _ = belief_wm.plan_active_waypoint_and_gimbal(
                    est_x, est_y, est_yaw, occ_mapper
                )
                bsum = belief_wm.summary()
                mode_xy = (bsum["mode_x"], bsum["mode_y"])
                dist_m = math.hypot(est_x - mode_xy[0], est_y - mode_xy[1])
                current_path = navigator.plan_path(occ_mapper, (est_x, est_y), goal_xy)

                w_p = belief_wm.weights()
                p_near = float(np.sum(w_p[np.hypot(belief_wm.px - est_x, belief_wm.py - est_y) < 1.10]))
                rec_rel = max(rel_peak_hist[-18:], default=-99.0)
                if st.wheel_dist_m > 2.5 and dist_m < 0.42 and p_near >= 0.42 and rec_rel >= -5.0:
                    verify_s += plan_period
                    if verify_s >= 0.9:
                        chassis.stop(t)
                        arrival_reason = "wm_probabilistic_confirmed"
                        break
                else:
                    verify_s = max(0.0, verify_s - 0.5 * plan_period)

            plan_latencies_ms.append((time.perf_counter() - tp0) * 1e3)

        # 15 Hz Mecanum Execution + LiDAR Safety Shield
        if t >= next_ctrl_t:
            next_ctrl_t += ctrl_period
            if t < survey_s:
                chassis.stop(t)
            else:
                bear_cw = -math.degrees(math.atan2(goal_xy[1] - est_y, goal_xy[0] - est_x))
                dist_g = math.hypot(est_x - goal_xy[0], est_y - goal_xy[1])
                strafe_phase += ctrl_period * 1.1
                strafe_w = (0.0, 0.0)
                cur_fin = lidar_ranges[np.isfinite(lidar_ranges)]
                cur_min_l = float(np.min(cur_fin)) if len(cur_fin) > 0 else 12.0
                if method != "B1_GreedyRF" and dist_g > 1.0 and cur_min_l > 0.78:
                    ang_ccw = -math.radians(bear_cw) + 0.5 * math.pi
                    amp = 0.10 * math.sin(strafe_phase)
                    strafe_w = (amp * math.cos(ang_ccw), amp * math.sin(ang_ccw))
                sp_cap = 0.12 if verify_s > 0.0 else (0.24 if dist_g < 1.2 else 0.44)
                vx, vy, vz, _ = navigator.compute_safe_mecanum_cmd(
                    est_x, est_y, est_yaw,
                    current_path, lidar_ranges, lidar.angles_body_cw_deg,
                    target_look_world_cw_deg=bear_cw,
                    max_speed=sp_cap,
                    strafe_bias_world=strafe_w,
                    vx_now=vx_meas,
                    vy_now=vy_meas,
                    scan_pose_xy_yaw=last_scan_pose,
                )
                chassis.set_command(vx, vy, vz, t)

    final_dist = math.hypot(chassis.state.x - tx_x, chassis.state.y - tx_y)
    slam_err = math.hypot(est_x - chassis.state.x, est_y - chassis.state.y)
    if belief_geo is not None:
        bs = belief_geo.summary()
        est_err = math.hypot(bs["mode_x"] - tx_x, bs["mode_y"] - tx_y)
    elif belief_wm is not None:
        bs = belief_wm.summary()
        est_err = math.hypot(bs["mode_x"] - tx_x, bs["mode_y"] - tx_y)
    else:
        est_err = final_dist

    success = (final_dist <= 1.0) and (collisions == 0)
    return {
        "method": method,
        "room": spec.name,
        "p0_shift_db": p0_shift_db,
        "success": success,
        "reason": arrival_reason,
        "sim_t_s": round(t, 1),
        "wheel_dist_m": round(chassis.state.wheel_dist_m, 2),
        "final_dist_m": round(final_dist, 2),
        "min_dist_m": round(min_tx_dist, 2),
        "first_arrive_t_s": round(first_arrive_t, 1),
        "est_err_m": round(est_err, 2),
        "slam_err_m": round(slam_err, 3),
        "min_lidar_m": round(min_clear, 2),
        "collisions": collisions,
        "collision_events": collision_events,
        "plan_p95_ms": round(float(np.percentile(plan_latencies_ms, 95)) if plan_latencies_ms else 0.0, 1),
        "traj_xy": traj_xy,
    }


def save_ablation_figure(
    room_specs: List[IndoorSceneSpec],
    all_results: Dict[str, List[Dict]],
    out_path: Path,
    methods: List[str] | None = None,
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.8), dpi=140)
    fig.patch.set_facecolor("#fbfaf7")
    if methods is None:
        methods = list(all_results.keys())
    colors = {
        "B1_GreedyRF": "#f97316",
        "B3_GeoBelief": "#2563eb",
        "Ours_SpatialEM_WM": "#9333ea",
        "Ours_V2_PureAStar": "#0d9488",
        "Ours_V2_ActivePOMDP": "#16a34a",
    }
    labels = {
        "B1_GreedyRF": "B1 Greedy RF",
        "B3_GeoBelief": "B3 Geo Belief (E2)",
        "Ours_SpatialEM_WM": "V1 EM WM",
        "Ours_V2_PureAStar": "V2 WM + Pure A* (E6)",
        "Ours_V2_ActivePOMDP": "V2 WM + Active POMDP (E7)",
    }
    shorts = {
        "B1_GreedyRF": "B1",
        "B3_GeoBelief": "B3",
        "Ours_SpatialEM_WM": "V1",
        "Ours_V2_PureAStar": "V2-A*",
        "Ours_V2_ActivePOMDP": "V2-Act",
    }

    for idx, spec in enumerate(room_specs):
        ax = axes[idx // 4, idx % 4]
        ax.set_facecolor("#f3f4f6")
        for w in spec.walls:
            c = "#f59e0b" if w.material == "itu_metal" else ("#06b6d4" if w.material == "itu_glass" else "#374151")
            ax.plot([w.x0, w.x1], [w.y0, w.y1], color=c, lw=2.4, zorder=3)
        for b in spec.obstacles:
            fc = "#f59e0b" if b.material == "itu_metal" else ("#b45309" if b.material == "itu_wood" else "#6b7280")
            ax.add_patch(Rectangle((b.cx - 0.5 * b.sx, b.cy - 0.5 * b.sy), b.sx, b.sy, fc=fc, ec="#111", alpha=0.8, zorder=3))

        tx_x, tx_y, _, tx_yaw = spec.default_tx_pose
        ax.add_patch(Wedge((tx_x, tx_y), 1.3, -tx_yaw - 36.5, -tx_yaw + 36.5, fc="#ef4444", alpha=0.22, ec="#ef4444", ls="--", zorder=4))
        ax.scatter([tx_x], [tx_y], s=110, marker="*", color="#ef4444", ec="white", zorder=9)
        rx0, ry0, _ = spec.default_robot_start
        ax.scatter([rx0], [ry0], s=55, color="#111827", zorder=8)

        title_parts = []
        for m in methods:
            r = all_results[m][idx]
            pts = np.asarray(r["traj_xy"])
            is_main = m in ("Ours_V2_ActivePOMDP", "Ours_SpatialEM_WM")
            ls = ":" if m == "B1_GreedyRF" else ("--" if m == "B3_GeoBelief" else ("-." if m == "Ours_V2_PureAStar" else "-"))
            lw = 2.4 if is_main else 1.5
            ax.plot(pts[:, 0], pts[:, 1], color=colors.get(m, "#111"), ls=ls, lw=lw, zorder=7 if is_main else 6, label=labels.get(m, m) if idx == 0 else None)
            ax.scatter([pts[-1, 0]], [pts[-1, 1]], s=38, color=colors.get(m, "#111"), ec="white", zorder=8)
            title_parts.append(f"{shorts.get(m, m)}:{r['final_dist_m']:.2f}m")

        ax.set_xlim(0, spec.width_x)
        ax.set_ylim(0, spec.height_y)
        ax.set_aspect("equal")
        ax.set_title(f"{spec.name.replace('room_', 'R')}\n" + " | ".join(title_parts), fontsize=8.0, fontweight="bold")
        if idx == 0:
            ax.legend(loc="upper left", fontsize=7.0, framealpha=0.9)

    fig.suptitle(
        "V2 Unseen-Room Generalization & Ablation Benchmark (8 Never-Seen Rooms, LiDAR SLAM Only, Unknown TX Power +-15 dB)",
        fontsize=12.0, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    wm_v1 = ONNXSpatialEMWorldModel(DEPLOY_DIR, extent_m=16.0) if (DEPLOY_DIR / "observation_model.onnx").exists() else None
    wm_v2 = ONNXSpatialEMWorldModelV2(DEPLOY_DIR, extent_m=16.0) if (DEPLOY_DIR / "observation_model_v2.onnx").exists() else None
    test_room_ids = list(range(40, 48))  # 8 completely unseen test rooms!
    p0_shifts = [-14.0, +10.0, -8.0, +12.0, -12.0, +6.0, -10.0, +14.0]
    if wm_v2 is not None:
        methods = ["B1_GreedyRF", "B3_GeoBelief", "Ours_V2_PureAStar", "Ours_V2_ActivePOMDP"]
    else:
        methods = ["B1_GreedyRF", "B3_GeoBelief", "Ours_SpatialEM_WM"]

    room_specs: List[IndoorSceneSpec] = []
    all_results: Dict[str, List[Dict]] = {m: [] for m in methods}

    print("=== Closed-Loop Generalization Benchmark on 8 Completely Unseen Test Rooms (LiDAR SLAM + Random TX Power) ===")
    for idx, rid in enumerate(test_room_ids):
        spec = generate_procedural_room(rid)
        room_specs.append(spec)
        p0_sh = p0_shifts[idx]
        eng = Sionna3GHzEngine(
            spec, CACHE_DIR, max_depth=3, samples_per_src=150_000, refraction=True, diffraction=False,
            geom=DualAntennaGeometry(),
        )
        print(f"\n[Room {rid}] {spec.name} ({spec.width_x}m x {spec.height_y}m, P0 shift={p0_sh:+.0f} dB)")
        for m in methods:
            wm_use = wm_v2 if "V2" in m else wm_v1
            res = run_episode_method(m, eng, spec, wm_use, p0_shift_db=p0_sh, max_time_s=65.0, seed=100 + rid)
            all_results[m].append(res)
            mark = "OK" if res["success"] else "FAIL"
            print(
                f"  {m:20s} | {mark:4s} | dist={res['final_dist_m']:4.2f}m (min {res['min_dist_m']:4.2f}m) | est_err={res['est_err_m']:4.2f}m | "
                f"SLAM={res['slam_err_m']:.3f}m | travel={res['wheel_dist_m']:5.2f}m | t={res['sim_t_s']:4.1f}s | "
                f"coll={res['collisions']}(ev={res['collision_events']}) | plan_p95={res['plan_p95_ms']:5.1f}ms | {res['reason']}",
                flush=True,
            )

    print("\n=== AGGREGATE SUMMARY ACROSS 8 UNSEEN ROOMS ===")
    summary_table = {}
    for m in methods:
        rs = all_results[m]
        succ = sum(1 for r in rs if r["success"])
        dists = [r["final_dist_m"] for r in rs]
        errs = [r["est_err_m"] for r in rs]
        slams = [r["slam_err_m"] for r in rs]
        travels = [r["wheel_dist_m"] for r in rs]
        colls = sum(r["collisions"] for r in rs)
        coll_ev = sum(r["collision_events"] for r in rs)
        p95_ms = float(np.median([r["plan_p95_ms"] for r in rs]))
        summary_table[m] = {
            "success_rate": f"{succ}/{len(rs)} ({succ/len(rs)*100:.1f}%)",
            "median_final_dist_m": round(float(np.median(dists)), 2),
            "p90_final_dist_m": round(float(np.percentile(dists, 90)), 2),
            "median_est_err_m": round(float(np.median(errs)), 2),
            "median_slam_err_m": round(float(np.median(slams)), 3),
            "mean_travel_m": round(float(np.mean(travels)), 2),
            "total_collisions": colls,
            "total_collision_events": coll_ev,
            "median_plan_p95_ms": round(p95_ms, 1),
        }
        print(
            f"  {m:20s} | Succ={summary_table[m]['success_rate']:13s} | "
            f"MedDist={summary_table[m]['median_final_dist_m']:.2f}m (P90 {summary_table[m]['p90_final_dist_m']:.2f}m) | "
            f"MedEstErr={summary_table[m]['median_est_err_m']:.2f}m | SLAM={summary_table[m]['median_slam_err_m']:.3f}m | "
            f"Travel={summary_table[m]['mean_travel_m']:.2f}m | Coll={colls}(ev={coll_ev}) | PlanP95={p95_ms:.1f}ms"
        )

    fig_path = OUT_DIR / "unseen_8rooms_ablation_v2.png"
    save_ablation_figure(room_specs, all_results, fig_path, methods=methods)

    clean_json = {
        "summary": summary_table,
        "per_room": {m: [{k: v for k, v in r.items() if k != "traj_xy"} for r in rs] for m, rs in all_results.items()},
    }
    (OUT_DIR / "unseen_8rooms_ablation_v2.json").write_text(json.dumps(clean_json, indent=2), encoding="utf-8")
    print(f"\nSaved 8-room unseen V2 ablation figure to {fig_path}!")


if __name__ == "__main__":
    main()
