"""Comprehensive Large-Scale & Hard-Environment Evaluation Suite for V3-Omni.

Three cleanly separated modes:
  1. `--mode main112` :
       28 completely unseen rooms (16 standard `R40..R55` + 12 NEW hard complex `R148..R159`)
       x 4 diverse `(robot_start, tx_pose, p0_shift_db)` episodes per room = **112 paired episodes/method**
       across 4 methods (`448` closed-loop Sionna RT episodes!):
         - `O0_B3_Omni_V2Stop`  : Analytical Omni baseline + V2 stop
         - `O1_B3_Omni_V3Stop`  : Analytical Omni baseline + V3 Bayesian stop
         - `V3_Omni_48Room`     : 48-room trained V3-Omni (ZERO-SHOT OOD on all 48 hard episodes!)
         - `V3_Omni_Scaled`     : 100-room / 12-archetype trained V3-Omni (exact data-scaling test!)
       Computes room-clustered bootstrap 95% CIs, per-archetype (12 archetypes!) breakdowns,
       and complete failure-mode taxonomy.

  2. `--mode stress72` :
       Targeted adversarial stress tests on all 12 unseen hard rooms (`R148..R159`) x 6 conditions
       (`72` episodes for `V3_Omni_Scaled`):
         - `S0_Nominal`
         - `S1a_P0_-20_B_-6`   (extreme low TX power & negative RF-B bias)
         - `S1b_P0_+20_B_+6`   (extreme high TX power & positive RF-B bias)
         - `S2a_TxZ_0.32m`     (out-of-prior floor-level TX)
         - `S2b_TxZ_1.15m`     (out-of-prior high-shelf TX)
         - `S3_DegradedSensor` (6% LiDAR dropout, 2.7x LiDAR noise, 1.8x wheel/gyro drift)

  3. `--mode plot` :
       Generates `comprehensive_eval_summary.png` & `stress_12archetypes_mosaic.png`.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.active_rf_lidar_tracker import (
    LidarGridNavigator,
    RFObservationRecord,
    ScaleInvariantOmniSourceBelief,
    clamp_gimbal_window,
)
from control.omni_safety_filter import OmniSafetyConfig
from control.terminal_bayes_controller import TerminalBayesConfig, TerminalBayesController
from control.world_model_planner_v3_omni import ONNXSpatialEMWorldModelV3Omni, WorldModelV3OmniBelief
from models.omni_physics import assert_omni_engine
from sim.gimbal_mecanum import MecanumChassisSim, PanGimbalSim, wrap_deg
from sim.lidar_sim import Lidar2DSimulator, LidarConfig, LocalOccupancyMapper
from sim.lidar_slam import LidarScanMatcher
from sim.procedural_rooms import (
    ALL_ARCHETYPES,
    ARCHETYPES,
    HARD_ARCHETYPES,
    archetype_for_room_id,
    generate_procedural_room,
    sample_diverse_episodes,
)
from sim.propagation_sionna import DualAntennaGeometry, Sionna3GHzEngine
from sim.receiver_b210 import B210PSDReceiver, ScaleInvariantRFNormalizer
from sim.scene_builder import IndoorSceneSpec

CACHE_DIR = ROOT / "data" / "scene_cache"
DEPLOY_DIR = ROOT / "deployment"
OUT_DIR = ROOT / "data" / "demo_outputs"

UNSEEN_28_IDS = list(range(40, 56)) + list(range(148, 160))
UNSEEN_HARD_12_IDS = list(range(148, 160))

MAIN_METHODS = [
    "O0_B3_Omni_V2Stop",
    "O1_B3_Omni_V3Stop",
    "V3_Omni_48Room",
    "V3_Omni_Scaled",
]


def run_omni_episode_custom(
    method: str,
    eng: Sionna3GHzEngine,
    spec: IndoorSceneSpec,
    wm_v3: Optional[ONNXSpatialEMWorldModelV3Omni],
    robot_start: Tuple[float, float, float],
    tx_pose: Tuple[float, float, float, float],
    p0_shift_db: float = 0.0,
    rf_b_bias_shift_db: float = 0.0,
    max_time_s: float = 65.0,
    seed: int = 0,
    lidar_cfg: Optional[LidarConfig] = None,
    odom_noise_scale: float = 1.0,
) -> Dict:
    """Execute one closed-loop Omni-TX episode with explicit start/TX/stress configuration."""
    assert_omni_engine(eng)
    tx_x, tx_y, tx_z, tx_yaw = tx_pose
    eng.set_tx_pose(tx_x, tx_y, tx_z, tx_yaw)

    dt = 1.0 / 60.0
    rf_period = 1.0 / 12.0
    ctrl_period = 1.0 / 15.0
    lidar_period = 1.0 / 5.5
    plan_period = 0.45

    rx0, ry0, ryaw0 = robot_start
    chassis = MecanumChassisSim(rx0, ry0, ryaw0, collision_fn=spec.is_free, collision_radius_m=0.28, seed=seed)
    if odom_noise_scale != 1.0:
        chassis.vx_scale = 1.0 + (chassis.vx_scale - 1.0) * odom_noise_scale
        chassis.vy_scale = 1.0 + (chassis.vy_scale - 1.0) * odom_noise_scale
        chassis.gyro_bias_residual *= odom_noise_scale

    gimbal = PanGimbalSim(fast_aim=True, s1_init=97, backlash_deg=1.5 * odom_noise_scale)
    lidar = Lidar2DSimulator(spec.lidar_segments(), config=lidar_cfg, seed=seed)
    occ_mapper = LocalOccupancyMapper(spec.width_x, spec.height_y, resolution_m=0.15)
    slam = LidarScanMatcher()
    slam.reset(rx0, ry0, ryaw0)
    navigator = LidarGridNavigator(
        safety_radius_m=0.38,
        safety_cfg=OmniSafetyConfig(safety_margin_m=0.098, hard_capsule_margin_m=0.068),
    )

    receiver = B210PSDReceiver(seed=seed)
    receiver.reset_episode_randomization(randomize=False)
    receiver.ep_p0_db += p0_shift_db
    receiver.ep_rf_b_offset_db += rf_b_bias_shift_db
    normalizer = ScaleInvariantRFNormalizer(window=48)
    sig_freqs_86 = receiver.freqs_offset_hz[receiver.sig_mask]
    sig_freqs_16 = np.linspace(sig_freqs_86[0], sig_freqs_86[-1], 16)

    use_v3_stop = method in ("O1_B3_Omni_V3Stop", "V3_Omni_48Room", "V3_Omni_Scaled")
    term_ctrl = TerminalBayesController(TerminalBayesConfig()) if use_v3_stop else None

    belief_b3: Optional[ScaleInvariantOmniSourceBelief] = None
    belief_v3: Optional[WorldModelV3OmniBelief] = None

    if method in ("O0_B3_Omni_V2Stop", "O1_B3_Omni_V3Stop"):
        belief_b3 = ScaleInvariantOmniSourceBelief(
            spec.width_x, spec.height_y, num_sites=768, wall_atten_db=9.0, marginalize_height=True, seed=seed
        )
    else:
        assert wm_v3 is not None, f"Method {method} requires V3-Omni ONNX model!"
        belief_v3 = WorldModelV3OmniBelief(
            wm_v3, spec.width_x, spec.height_y, num_global=768,
            use_active_planner=True, marginalize_height=True, fixed_height_idx=1,
            use_local_refinement=True, seed=seed,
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
    fin0 = lidar_ranges[np.isfinite(lidar_ranges)]
    min_clear = float(np.min(fin0)) if len(fin0) > 0 else 12.0
    collisions = 0
    collision_events = 0
    prev_collided = False

    min_tx_dist = math.hypot(rx0 - tx_x, ry0 - tx_y)
    first_arrive_t = -1.0
    overshoot_dist_m = 0.0
    prev_gt_xy = (rx0, ry0)

    next_rf_t, next_ctrl_t, next_lidar_t, next_plan_t = 0.0, 0.0, lidar_period, 0.0
    cmd_hist: Deque[Tuple[float, float, float]] = deque([(0.0, gimbal.commanded_body_deg, est_yaw)])

    traj_xy: List[Tuple[float, float]] = [(round(rx0, 2), round(ry0, 2))]
    rel_peak_hist: List[float] = []
    arrival_reason = "timeout"
    survey_s = 2.0
    verify_s = 0.0
    strafe_phase = 0.0
    goal_xy = (est_x, est_y)
    mode_xy = (est_x, est_y)
    plan_latencies_ms: List[float] = []
    t = 0.0
    rf_count = 0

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

        step_move = math.hypot(st.x - prev_gt_xy[0], st.y - prev_gt_xy[1])
        prev_gt_xy = (st.x, st.y)
        d_tx_now = math.hypot(st.x - tx_x, st.y - tx_y)
        if d_tx_now < min_tx_dist:
            min_tx_dist = d_tx_now
        if first_arrive_t < 0.0 and d_tx_now <= 1.0:
            first_arrive_t = t
        elif first_arrive_t >= 0.0:
            overshoot_dist_m += step_move

        est_x, est_y, est_yaw = slam.predict_from_odom(st.odom_x, st.odom_y, st.odom_yaw_cw_deg)

        if math.hypot(st.x - last_rt_xy[0], st.y - last_rt_xy[1]) >= 0.07:
            cached_paths = eng.cache_paths_at_pose(st.x, st.y)
            last_rt_xy = (st.x, st.y)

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

        if t >= next_rf_t:
            next_rf_t += rf_period
            rf_count += 1
            phys_world_cw = wrap_deg(gimbal.physical_body_deg() + st.yaw_cw_deg)
            h_a, h_b = eng.eval_gimbal_from_cache(cached_paths, st.x, st.y, phys_world_cw, sig_freqs_16)
            psd_frame = receiver.synthesize_psd_frame(h_a, h_b, subcarrier_offsets_hz=sig_freqs_16)
            nf = normalizer.update(psd_frame)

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
            if belief_b3 is not None:
                belief_b3.add_observation(rec)
            elif belief_v3 is not None:
                belief_v3.add_observation(rec)
            if term_ctrl is not None:
                term_ctrl.record_rf_sample(t, est_x, est_y, rec.c_a_db, rec.c_b_db)
            rel_peak_hist.append(float(nf["rel_to_ep_peak_a_db"]))
            if (rf_count % 3) == 0:
                traj_xy.append((round(st.x, 2), round(st.y, 2)))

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

        if t >= next_plan_t:
            next_plan_t += plan_period
            tp0 = time.perf_counter()
            is_term = (term_ctrl is not None) and (term_ctrl.state in ("VERIFY", "HOLD"))

            if belief_b3 is not None:
                belief_b3.update_from_history(occ_mapper)
                bsum = belief_b3.summary()
                mode_xy = (float(bsum["mode_x"]), float(bsum["mode_y"]))
                goal_xy = mode_xy
                bear_cw = -math.degrees(math.atan2(goal_xy[1] - est_y, goal_xy[0] - est_x))
                rel_b = wrap_deg(bear_cw - est_yaw)
                sweep_center_body, sweep_half_span = clamp_gimbal_window(
                    rel_b, 110.0 if float(bsum["std_pos_m"]) > 2.2 else 72.0
                )
                px_p, py_p, w_p = belief_b3.posterior_2d()
            else:
                assert belief_v3 is not None
                belief_v3.update(occ_mapper, terminal_mode=is_term)
                goal_xy, sweep_center_body, sweep_half_span, _ = belief_v3.plan_active_waypoint_and_gimbal(
                    est_x, est_y, est_yaw, occ_mapper
                )
                bsum = belief_v3.summary()
                mode_xy = (float(bsum["mode_x"]), float(bsum["mode_y"]))
                px_p, py_p, w_p = belief_v3.posterior_2d()

            if term_ctrl is not None and t >= survey_s:
                term_ctrl.rescore_visited_safe_poses(px_p, py_p, w_p)
                if term_ctrl.state == "VERIFY" and term_ctrl._parallax_target is not None:
                    goal_xy = term_ctrl._parallax_target

            current_path = navigator.plan_path(occ_mapper, (est_x, est_y), goal_xy)

            if not use_v3_stop:
                dist_m = math.hypot(est_x - mode_xy[0], est_y - mode_xy[1])
                p_near = float(np.sum(w_p[np.hypot(px_p - est_x, py_p - est_y) < 1.10]))
                rec_rel = max(rel_peak_hist[-18:], default=-99.0)
                if st.wheel_dist_m > 2.5 and dist_m < 0.42 and p_near >= 0.42 and rec_rel >= -5.0:
                    verify_s += plan_period
                    if verify_s >= 0.9:
                        chassis.stop(t)
                        arrival_reason = "v2_probabilistic_confirmed"
                        break
                else:
                    verify_s = max(0.0, verify_s - 0.5 * plan_period)

            plan_latencies_ms.append((time.perf_counter() - tp0) * 1e3)

        if t >= next_ctrl_t:
            next_ctrl_t += ctrl_period
            if t < survey_s:
                chassis.stop(t)
            else:
                cur_fin = lidar_ranges[np.isfinite(lidar_ranges)]
                cur_min_l = float(np.min(cur_fin)) if len(cur_fin) > 0 else 12.0

                term_brake = False
                term_speed_cap: Optional[float] = None
                exec_path = current_path
                exec_goal = goal_xy

                if term_ctrl is not None:
                    px_p, py_p, w_p = belief_v3.posterior_2d() if belief_v3 is not None else belief_b3.posterior_2d()
                    t_dir = term_ctrl.step(
                        t=t, dt_step=ctrl_period, robot_x=est_x, robot_y=est_y, yaw_cw_deg=est_yaw,
                        vx_body=vx_meas, vy_body=vy_meas, wheel_dist_m=st.wheel_dist_m,
                        xy_x=px_p, xy_y=py_p, xy_w=w_p, mode_xy=mode_xy,
                        next_waypoint_xy=current_path[min(4, len(current_path) - 1)] if current_path else mode_xy,
                        occ_mapper=occ_mapper, min_lidar_m=cur_min_l, rescore_visited=False,
                    )
                    if t_dir["complementary_scan"]:
                        sweep_center_body, sweep_half_span = clamp_gimbal_window(0.0, 118.0)
                    if t_dir["state"] == "STOP":
                        chassis.stop(t)
                        arrival_reason = "v3_bayes_terminal_stop"
                        break
                    term_brake = bool(t_dir["brake"])
                    term_speed_cap = t_dir["speed_cap_mps"]
                    if t_dir["override_goal_xy"] is not None:
                        exec_goal = t_dir["override_goal_xy"]
                        exec_path = [(est_x, est_y), exec_goal]

                if term_brake:
                    chassis.stop(t)
                else:
                    bear_cw = -math.degrees(math.atan2(exec_goal[1] - est_y, exec_goal[0] - est_x))
                    dist_g = math.hypot(est_x - exec_goal[0], est_y - exec_goal[1])
                    strafe_phase += ctrl_period * 1.1
                    strafe_w = (0.0, 0.0)
                    if (term_speed_cap is None) and dist_g > 1.0 and cur_min_l > 0.78:
                        ang_ccw = -math.radians(bear_cw) + 0.5 * math.pi
                        amp = 0.10 * math.sin(strafe_phase)
                        strafe_w = (amp * math.cos(ang_ccw), amp * math.sin(ang_ccw))

                    if term_speed_cap is not None:
                        sp_cap = float(term_speed_cap)
                    else:
                        sp_cap = 0.12 if verify_s > 0.0 else (0.24 if dist_g < 1.2 else 0.44)

                    vx, vy, vz, _ = navigator.compute_safe_mecanum_cmd(
                        est_x, est_y, est_yaw, exec_path, lidar_ranges, lidar.angles_body_cw_deg,
                        target_look_world_cw_deg=bear_cw, max_speed=sp_cap, strafe_bias_world=strafe_w,
                        vx_now=vx_meas, vy_now=vy_meas, scan_pose_xy_yaw=last_scan_pose,
                    )
                    chassis.set_command(vx, vy, vz, t)

    traj_xy.append((round(chassis.state.x, 2), round(chassis.state.y, 2)))
    final_dist = math.hypot(chassis.state.x - tx_x, chassis.state.y - tx_y)
    slam_err = math.hypot(est_x - chassis.state.x, est_y - chassis.state.y)
    bs = belief_v3.summary() if belief_v3 is not None else belief_b3.summary()
    est_err = math.hypot(float(bs["mode_x"]) - tx_x, float(bs["mode_y"]) - tx_y)
    success = (final_dist <= 1.0) and (collisions == 0)
    term_state = term_ctrl.state if term_ctrl is not None else "V2"

    return {
        "method": method,
        "room": spec.name,
        "tx_pattern": "iso",
        "robot_start": [round(rx0, 2), round(ry0, 2), round(ryaw0, 1)],
        "tx_pose": [round(tx_x, 2), round(tx_y, 2), round(tx_z, 3)],
        "p0_shift_db": round(p0_shift_db, 1),
        "rf_b_bias_shift_db": round(rf_b_bias_shift_db, 1),
        "success": success,
        "reason": arrival_reason,
        "term_state": term_state,
        "sim_t_s": round(t, 1),
        "wheel_dist_m": round(chassis.state.wheel_dist_m, 2),
        "final_dist_m": round(final_dist, 2),
        "min_dist_m": round(min_tx_dist, 2),
        "drift_m": round(max(0.0, final_dist - min_tx_dist), 2),
        "overshoot_m": round(overshoot_dist_m, 2),
        "first_arrive_t_s": round(first_arrive_t, 1),
        "est_err_m": round(est_err, 2),
        "slam_err_m": round(slam_err, 3),
        "min_lidar_m": round(min_clear, 2),
        "collisions": collisions,
        "collision_events": collision_events,
        "plan_p50_ms": round(float(np.percentile(plan_latencies_ms, 50)) if plan_latencies_ms else 0.0, 1),
        "plan_p95_ms": round(float(np.percentile(plan_latencies_ms, 95)) if plan_latencies_ms else 0.0, 1),
        "traj_xy": traj_xy,
    }


def _worker_main_room(args: Tuple[int, int, str, str]) -> Tuple[int, List[Dict]]:
    """Run all 4 episodes x all 4 methods inside ONE room, reusing the loaded Sionna RT scene!"""
    rid, n_ep, deploy_48_s, deploy_sc_s = args
    spec = generate_procedural_room(rid)
    arch = archetype_for_room_id(rid)
    is_hard = rid >= 100
    max_t = 85.0 if is_hard else 65.0

    episodes = sample_diverse_episodes(
        spec, n_episodes=n_ep, seed=500_000 + rid * 31,
        min_sep_m=5.5 if is_hard else 4.5,
        min_geodesic_m=8.5 if is_hard else 5.5,
        prefer_deep_nlos=True,
    )
    p0_rng = np.random.default_rng(700_000 + rid * 19)
    p0_shifts = [float(p0_rng.uniform(-16.0, 16.0)) for _ in range(n_ep)]

    eng = Sionna3GHzEngine(
        spec, CACHE_DIR, tx_pattern="iso", max_depth=3, samples_per_src=150_000,
        refraction=True, diffraction=False, geom=DualAntennaGeometry(),
    )
    assert_omni_engine(eng)
    wm_48 = ONNXSpatialEMWorldModelV3Omni(Path(deploy_48_s), extent_m=16.0)
    wm_sc = ONNXSpatialEMWorldModelV3Omni(Path(deploy_sc_s), extent_m=16.0)

    records: List[Dict] = []
    for ep in episodes:
        ep_i = int(ep["ep_idx"])
        p0_sh = p0_shifts[ep_i]
        seed = 1000 + rid * 10 + ep_i
        for m in MAIN_METHODS:
            wm = wm_48 if m == "V3_Omni_48Room" else (wm_sc if m == "V3_Omni_Scaled" else None)
            r = run_omni_episode_custom(
                method=m, eng=eng, spec=spec, wm_v3=wm,
                robot_start=ep["robot_start"], tx_pose=ep["tx_pose"],
                p0_shift_db=p0_sh, max_time_s=max_t, seed=seed,
            )
            r["room_id"] = rid
            r["archetype"] = arch
            r["is_hard"] = is_hard
            r["ep_idx"] = ep_i
            r["init_euc_m"] = ep["euc_dist_m"]
            r["init_geo_m"] = ep["geo_dist_m"]
            r["init_walls"] = ep["n_walls_crossed"]
            # Keep full traj only for ep_idx==0 to keep JSON crisp & compact
            if ep_i > 0:
                r["traj_xy"] = []
            records.append(r)
    return rid, records


def _worker_stress_room(args: Tuple[int, str]) -> Tuple[int, List[Dict]]:
    """Run all 6 adversarial stress conditions on one unseen hard room for V3_Omni_Scaled."""
    rid, deploy_sc_s = args
    spec = generate_procedural_room(rid)
    arch = archetype_for_room_id(rid)
    eng = Sionna3GHzEngine(
        spec, CACHE_DIR, tx_pattern="iso", max_depth=3, samples_per_src=150_000,
        refraction=True, diffraction=False, geom=DualAntennaGeometry(),
    )
    assert_omni_engine(eng)
    wm_sc = ONNXSpatialEMWorldModelV3Omni(Path(deploy_sc_s), extent_m=16.0)

    r_start = spec.default_robot_start
    tx_x, tx_y, tx_z, tx_yaw = spec.default_tx_pose
    seed = 9000 + rid

    stress_specs = [
        ("S0_Nominal",         (tx_x, tx_y, tx_z, tx_yaw),   0.0,  0.0, None, 1.0),
        ("S1a_P0_-20_B_-6",    (tx_x, tx_y, tx_z, tx_yaw), -20.0, -6.0, None, 1.0),
        ("S1b_P0_+20_B_+6",    (tx_x, tx_y, tx_z, tx_yaw), +20.0, +6.0, None, 1.0),
        ("S2a_TxZ_0.32m",      (tx_x, tx_y, 0.32, tx_yaw),   0.0,  0.0, None, 1.0),
        ("S2b_TxZ_1.15m",      (tx_x, tx_y, 1.15, tx_yaw),   0.0,  0.0, None, 1.0),
        ("S3_DegradedSensor",  (tx_x, tx_y, tx_z, tx_yaw),   0.0,  0.0,
         LidarConfig(range_noise_std_m=0.04, dropout_prob=0.06), 1.8),
    ]
    out: List[Dict] = []
    for cond_name, tp, p0_sh, b_sh, lcfg, oscale in stress_specs:
        r = run_omni_episode_custom(
            method="V3_Omni_Scaled", eng=eng, spec=spec, wm_v3=wm_sc,
            robot_start=r_start, tx_pose=tp, p0_shift_db=p0_sh, rf_b_bias_shift_db=b_sh,
            max_time_s=85.0, seed=seed, lidar_cfg=lcfg, odom_noise_scale=oscale,
        )
        r["room_id"] = rid
        r["archetype"] = arch
        r["stress_cond"] = cond_name
        r["traj_xy"] = []
        out.append(r)
    return rid, out


def summarize_records(recs: List[Dict]) -> Dict:
    n = max(1, len(recs))
    succ = sum(1 for r in recs if r["success"])
    finals = [r["final_dist_m"] for r in recs]
    ests = [r["est_err_m"] for r in recs]
    drifts = [r["drift_m"] for r in recs]
    overs = [r["overshoot_m"] for r in recs]
    times = [r["sim_t_s"] for r in recs]
    coll_ev = sum(r["collision_events"] for r in recs)
    coll_fr = sum(r["collisions"] for r in recs)
    zero_coll_eps = sum(1 for r in recs if r["collisions"] == 0)
    entered_1m = [r for r in recs if r["min_dist_m"] <= 1.0]
    missed_arr = sum(1 for r in entered_1m if r["final_dist_m"] > 1.0)
    stopped = [r for r in recs if r["reason"] != "timeout"]
    false_stop = sum(1 for r in stopped if r["final_dist_m"] > 1.0)
    p95_ms = float(np.median([r["plan_p95_ms"] for r in recs]))
    return {
        "n": len(recs),
        "succ": succ,
        "succ_pct": round(100.0 * succ / n, 1),
        "med_dist_m": round(float(np.median(finals)), 2),
        "p90_dist_m": round(float(np.percentile(finals, 90)), 2),
        "p95_dist_m": round(float(np.percentile(finals, 95)), 2),
        "max_dist_m": round(float(np.max(finals)), 2),
        "med_est_m": round(float(np.median(ests)), 2),
        "med_drift_m": round(float(np.median(drifts)), 2),
        "med_overshoot_m": round(float(np.median(overs)), 2),
        "med_time_s": round(float(np.median(times)), 1),
        "missed_arr_pct": round(100.0 * missed_arr / max(1, len(entered_1m)), 1),
        "false_stop_pct": round(100.0 * false_stop / max(1, len(stopped)), 1),
        "stop_rate_pct": round(100.0 * len(stopped) / n, 1),
        "zero_coll_pct": round(100.0 * zero_coll_eps / n, 1),
        "coll_events": int(coll_ev),
        "coll_frames": int(coll_fr),
        "plan_p95_ms": round(p95_ms, 1),
    }


def room_clustered_bootstrap_diff(
    recs_a: List[Dict], recs_b: List[Dict], n_boot: int = 2000, seed: int = 42,
) -> Dict[str, float]:
    """Paired room-clustered bootstrap 95% CI for Success Rate (A - B) & P90 Dist (A - B)."""
    by_r_a: Dict[int, List[Dict]] = {}
    by_r_b: Dict[int, List[Dict]] = {}
    for r in recs_a:
        by_r_a.setdefault(int(r["room_id"]), []).append(r)
    for r in recs_b:
        by_r_b.setdefault(int(r["room_id"]), []).append(r)
    room_ids = sorted(set(by_r_a.keys()) & set(by_r_b.keys()))
    rng = np.random.default_rng(seed)

    d_succ = np.zeros(n_boot, dtype=np.float64)
    d_p90 = np.zeros(n_boot, dtype=np.float64)
    n_r = len(room_ids)
    for b in range(n_boot):
        draw = rng.integers(0, n_r, size=n_r)
        sa, sb, fa, fb = [], [], [], []
        for idx in draw:
            rid = room_ids[int(idx)]
            for r in by_r_a[rid]:
                sa.append(1.0 if r["success"] else 0.0)
                fa.append(r["final_dist_m"])
            for r in by_r_b[rid]:
                sb.append(1.0 if r["success"] else 0.0)
                fb.append(r["final_dist_m"])
        d_succ[b] = 100.0 * (float(np.mean(sa)) - float(np.mean(sb)))
        d_p90[b] = float(np.percentile(fa, 90)) - float(np.percentile(fb, 90))

    obs_succ = 100.0 * (float(np.mean([r["success"] for r in recs_a])) - float(np.mean([r["success"] for r in recs_b])))
    obs_p90 = float(np.percentile([r["final_dist_m"] for r in recs_a], 90)) - float(np.percentile([r["final_dist_m"] for r in recs_b], 90))
    return {
        "succ_diff_pct": round(obs_succ, 1),
        "succ_ci95_lo": round(float(np.percentile(d_succ, 2.5)), 1),
        "succ_ci95_hi": round(float(np.percentile(d_succ, 97.5)), 1),
        "p90_diff_m": round(obs_p90, 2),
        "p90_ci95_lo": round(float(np.percentile(d_p90, 2.5)), 2),
        "p90_ci95_hi": round(float(np.percentile(d_p90, 97.5)), 2),
    }


def classify_failure_taxonomy(recs: List[Dict]) -> Dict[str, int]:
    tax = {
        "success": 0,
        "collision_only_near_tx": 0,
        "collision_far": 0,
        "false_stop": 0,
        "missed_arrival_overshoot": 0,
        "near_tx_timeout": 0,
        "deep_nlos_timeout": 0,
    }
    for r in recs:
        if r["success"]:
            tax["success"] += 1
        elif r["collisions"] > 0:
            if r["final_dist_m"] <= 1.0:
                tax["collision_only_near_tx"] += 1
            else:
                tax["collision_far"] += 1
        elif r["reason"] != "timeout":
            tax["false_stop"] += 1
        elif r["min_dist_m"] <= 1.0:
            if r["final_dist_m"] <= 1.5:
                tax["near_tx_timeout"] += 1
            else:
                tax["missed_arrival_overshoot"] += 1
        else:
            tax["deep_nlos_timeout"] += 1
    return tax


def run_main_112(args) -> None:
    t0 = time.perf_counter()
    n_ep = args.episodes_per_room
    jobs = [(rid, n_ep, args.deploy_48, args.deploy_scaled) for rid in UNSEEN_28_IDS]
    print(
        f"=== Comprehensive Paired Closed-Loop Benchmark: {len(UNSEEN_28_IDS)} Unseen Rooms x {n_ep} Eps x 4 Methods "
        f"= {len(UNSEEN_28_IDS) * n_ep * 4} Episodes ({args.workers} GPU workers) ===",
        flush=True,
    )
    all_recs: List[Dict] = []
    ctx = mp.get_context("spawn")
    done_rooms = 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = {ex.submit(_worker_main_room, jb): jb[0] for jb in jobs}
        for fut in as_completed(futs):
            rid, recs = fut.result()
            all_recs.extend(recs)
            done_rooms += 1
            s_sc = sum(1 for r in recs if r["method"] == "V3_Omni_Scaled" and r["success"])
            s_48 = sum(1 for r in recs if r["method"] == "V3_Omni_48Room" and r["success"])
            s_b3 = sum(1 for r in recs if r["method"] == "O1_B3_Omni_V3Stop" and r["success"])
            print(
                f"  [{done_rooms:2d}/{len(UNSEEN_28_IDS)}] R{rid:03d} ({archetype_for_room_id(rid):22s}) | "
                f"B3+V3Stop={s_b3}/{n_ep}, V3-48Rm={s_48}/{n_ep}, V3-Scaled={s_sc}/{n_ep} | "
                f"elapsed={time.perf_counter()-t0:.0f}s",
                flush=True,
            )

    summary = {"all112": {}, "std64": {}, "hard48": {}, "by_archetype": {}, "bootstrap_ci": {}, "failure_taxonomy": {}}
    print("\n================ COMPREHENSIVE BENCHMARK SUMMARY ================")
    for subset_name, pred in [
        ("all112", lambda r: True),
        ("std64", lambda r: not r["is_hard"]),
        ("hard48", lambda r: r["is_hard"]),
    ]:
        print(f"\n--- Subset: {subset_name} ---")
        for m in MAIN_METHODS:
            sub = [r for r in all_recs if r["method"] == m and pred(r)]
            sm = summarize_records(sub)
            summary[subset_name][m] = sm
            print(
                f"  {m:19s} | Succ={sm['succ']:3d}/{sm['n']:3d} ({sm['succ_pct']:5.1f}%) | "
                f"Med={sm['med_dist_m']:.2f}m P90={sm['p90_dist_m']:.2f}m Max={sm['max_dist_m']:.2f}m | "
                f"Miss={sm['missed_arr_pct']:4.1f}% FStop={sm['false_stop_pct']:4.1f}% | "
                f"Coll={sm['coll_events']:2d}ev | P95={sm['plan_p95_ms']:.1f}ms"
            )

    # Room-clustered Bootstrap 95% CIs
    for subset_name, pred in [("all112", lambda r: True), ("std64", lambda r: not r["is_hard"]), ("hard48", lambda r: r["is_hard"])]:
        summary["bootstrap_ci"][subset_name] = {}
        ra = [r for r in all_recs if r["method"] == "V3_Omni_Scaled" and pred(r)]
        for base_m in ["O0_B3_Omni_V2Stop", "O1_B3_Omni_V3Stop", "V3_Omni_48Room"]:
            rb = [r for r in all_recs if r["method"] == base_m and pred(r)]
            ci = room_clustered_bootstrap_diff(ra, rb)
            summary["bootstrap_ci"][subset_name][f"V3_Scaled_vs_{base_m}"] = ci

    # Per-archetype breakdown (ALL 12 archetypes!)
    print("\n--- Per-Archetype Success Rate (All 12 Archetypes) ---")
    for arch in ALL_ARCHETYPES:
        summary["by_archetype"][arch] = {}
        row = []
        for m in MAIN_METHODS:
            sub = [r for r in all_recs if r["method"] == m and r["archetype"] == arch]
            sm = summarize_records(sub)
            summary["by_archetype"][arch][m] = sm
            row.append(f"{sm['succ']:2d}/{sm['n']:2d} ({sm['succ_pct']:5.1f}%)")
        tag = "[HARD]" if arch in HARD_ARCHETYPES else "[STD] "
        print(f"  {tag} {arch:22s} | B3-V2={row[0]} | B3-V3={row[1]} | V3-48={row[2]} | V3-Scaled={row[3]}")

    # Failure taxonomy
    for m in MAIN_METHODS:
        summary["failure_taxonomy"][m] = classify_failure_taxonomy([r for r in all_recs if r["method"] == m])
    print("\nFailure Taxonomy (V3_Omni_Scaled):", summary["failure_taxonomy"]["V3_Omni_Scaled"])
    print("Bootstrap CIs (ALL112):", summary["bootstrap_ci"]["all112"])
    print("Bootstrap CIs (HARD48):", summary["bootstrap_ci"]["hard48"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "comprehensive_112ep_results.json"
    out_p.write_text(json.dumps({"summary": summary, "episodes": all_recs}, indent=2), encoding="utf-8")
    print(f"\nSaved comprehensive 112-episode benchmark to {out_p} in {time.perf_counter()-t0:.1f}s!", flush=True)


def run_stress_72(args) -> None:
    t0 = time.perf_counter()
    jobs = [(rid, args.deploy_scaled) for rid in UNSEEN_HARD_12_IDS]
    print(f"=== Running 72 Hard-Room Adversarial Stress Episodes (12 Unseen Hard Rooms x 6 Conditions) ===", flush=True)
    all_recs: List[Dict] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = {ex.submit(_worker_stress_room, jb): jb[0] for jb in jobs}
        for fut in as_completed(futs):
            rid, recs = fut.result()
            all_recs.extend(recs)
            s_ok = sum(1 for r in recs if r["success"])
            print(f"  Stress R{rid:03d} ({archetype_for_room_id(rid):22s}) | {s_ok}/6 conditions passed", flush=True)

    conds = ["S0_Nominal", "S1a_P0_-20_B_-6", "S1b_P0_+20_B_+6", "S2a_TxZ_0.32m", "S2b_TxZ_1.15m", "S3_DegradedSensor"]
    summary = {}
    print("\n================ ADVERSARIAL STRESS-TEST SUMMARY (12 Unseen Hard Rooms) ================")
    for c in conds:
        sub = [r for r in all_recs if r["stress_cond"] == c]
        sm = summarize_records(sub)
        summary[c] = sm
        print(
            f"  {c:20s} | Succ={sm['succ']:2d}/{sm['n']:2d} ({sm['succ_pct']:5.1f}%) | "
            f"Med={sm['med_dist_m']:.2f}m P90={sm['p90_dist_m']:.2f}m | "
            f"FStop={sm['false_stop_pct']:4.1f}% | Coll={sm['coll_events']:2d}ev | MedEst={sm['med_est_m']:.2f}m"
        )

    out_p = OUT_DIR / "comprehensive_stress72_results.json"
    out_p.write_text(json.dumps({"summary": summary, "episodes": all_recs}, indent=2), encoding="utf-8")
    print(f"Saved stress-test results to {out_p} in {time.perf_counter()-t0:.1f}s!", flush=True)


def generate_plots() -> None:
    main_p = OUT_DIR / "comprehensive_112ep_results.json"
    stress_p = OUT_DIR / "comprehensive_stress72_results.json"
    main_d = json.loads(main_p.read_text(encoding="utf-8"))
    stress_d = json.loads(stress_p.read_text(encoding="utf-8")) if stress_p.exists() else None
    summ = main_d["summary"]
    eps = main_d["episodes"]

    # --- Figure 1: 4-Panel Comprehensive Summary (`comprehensive_eval_summary.png`) ---
    fig, axes = plt.subplots(2, 2, figsize=(18, 12), dpi=150)
    fig.patch.set_facecolor("#FAF8F5")

    colors = {
        "O0_B3_Omni_V2Stop": "#94A3B8",
        "O1_B3_Omni_V3Stop": "#F59E0B",
        "V3_Omni_48Room": "#8B5CF6",
        "V3_Omni_Scaled": "#0D9488",
    }
    labels = {
        "O0_B3_Omni_V2Stop": "O0: B3-Omni + V2Stop",
        "O1_B3_Omni_V3Stop": "O1: B3-Omni + V3Stop",
        "V3_Omni_48Room": "V3-Omni (48-Room / Zero-Shot OOD)",
        "V3_Omni_Scaled": "V3-Omni Scaled (100-Room / 12-Arch)",
    }

    # Panel A: All 12 Archetypes Success Rate
    ax = axes[0, 0]
    ax.set_facecolor("#FFFFFF")
    x = np.arange(len(ALL_ARCHETYPES))
    w = 0.19
    for i, m in enumerate(MAIN_METHODS):
        vals = [summ["by_archetype"][a][m]["succ_pct"] for a in ALL_ARCHETYPES]
        ax.bar(x + (i - 1.5) * w, vals, width=w, color=colors[m], label=labels[m], edgecolor="white", linewidth=0.5)
    ax.axvline(5.5, color="#DC2626", linestyle="--", linewidth=1.3, alpha=0.8)
    ax.text(2.5, 105, "6 Standard Unseen Archetypes (64 eps)", ha="center", fontsize=9.5, fontweight="bold", color="#334155")
    ax.text(8.5, 105, "6 NEW Hard Complex Archetypes (48 eps)", ha="center", fontsize=9.5, fontweight="bold", color="#B91C1C")
    short_names = [a.replace("_", "\n") for a in ALL_ARCHETYPES]
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=7.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Closed-Loop Success Rate (%)", fontsize=10)
    ax.set_title("A. Per-Archetype Success Rate Across All 12 Unseen Archetypes (112 Paired Eps)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(fontsize=8, loc="lower left", ncol=2)

    # Panel B: Error CDF (Standard 64 vs Hard 48)
    ax = axes[0, 1]
    ax.set_facecolor("#FFFFFF")
    for m in MAIN_METHODS:
        d_hard = np.sort([r["final_dist_m"] for r in eps if r["method"] == m and r["is_hard"]])
        y_hard = 100.0 * np.arange(1, len(d_hard) + 1) / max(1, len(d_hard))
        ax.plot(d_hard, y_hard, color=colors[m], linewidth=2.3, label=f"{labels[m]} [Hard]")
        if m == "V3_Omni_Scaled":
            d_std = np.sort([r["final_dist_m"] for r in eps if r["method"] == m and not r["is_hard"]])
            y_std = 100.0 * np.arange(1, len(d_std) + 1) / max(1, len(d_std))
            ax.plot(d_std, y_std, color=colors[m], linewidth=1.8, linestyle="--", label="V3-Omni Scaled [Std 64]")
    ax.axvline(1.0, color="#DC2626", linestyle=":", linewidth=1.5, label="1.0 m Success Radius")
    ax.set_xlim(0, 8.0)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Final Distance to Omnidirectional TX (m)", fontsize=10)
    ax.set_ylabel("Cumulative Episodes (%)", fontsize=10)
    ax.set_title("B. Final Localization & Stopping Error CDF (Hard 48 vs Std 64)", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8.2, loc="lower right")

    # Panel C: Overall / Std / Hard Grouped Comparison + P90
    ax = axes[1, 0]
    ax.set_facecolor("#FFFFFF")
    groups = ["All Unseen\n(112 eps)", "Standard Unseen\n(64 eps)", "Hard Complex\n(48 eps)"]
    gkeys = ["all112", "std64", "hard48"]
    gx = np.arange(len(groups))
    gw = 0.19
    for i, m in enumerate(MAIN_METHODS):
        vals = [summ[gk][m]["succ_pct"] for gk in gkeys]
        bars = ax.bar(gx + (i - 1.5) * gw, vals, width=gw, color=colors[m], label=labels[m])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(gx)
    ax.set_xticklabels(groups, fontsize=9.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Success Rate (%)", fontsize=10)
    ax.set_title("C. Data-Scaling & OOD Generalization (48-Room vs 100-Room Scaled)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(fontsize=8, loc="lower right")

    # Panel D: Adversarial Stress Tests (72 Hard-Room Episodes)
    ax = axes[1, 1]
    ax.set_facecolor("#FFFFFF")
    if stress_d is not None:
        ss = stress_d["summary"]
        conds = ["S0_Nominal", "S1a_P0_-20_B_-6", "S1b_P0_+20_B_+6", "S2a_TxZ_0.32m", "S2b_TxZ_1.15m", "S3_DegradedSensor"]
        c_labels = ["Nominal\n(0dB)", "Low P0\n(-20dB, -6dB)", "High P0\n(+20dB, +6dB)", "Low TX\n(z=0.32m)", "High TX\n(z=1.15m)", "Degraded\nLiDAR+Odom"]
        c_cols = ["#0D9488", "#2563EB", "#2563EB", "#D97706", "#D97706", "#DC2626"]
        vals = [ss[c]["succ_pct"] for c in conds]
        meds = [ss[c]["med_dist_m"] for c in conds]
        sx = np.arange(len(conds))
        bars = ax.bar(sx, vals, width=0.58, color=c_cols, alpha=0.88, edgecolor="white")
        for b, v, md in zip(bars, vals, meds):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%\n({md:.2f}m)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        ax.set_xticks(sx)
        ax.set_xticklabels(c_labels, fontsize=8.5)
        ax.set_ylim(0, 115)
        ax.set_ylabel("Success Rate (%) & MedDist (m)", fontsize=10)
        ax.set_title("D. Adversarial Stress Tests on 12 Unseen Hard Rooms (V3-Omni Scaled)", fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.28)

    fig.suptitle("V3-Omni Comprehensive Large-Scale & Hard-Environment Evaluation (448 + 72 Sionna RT Episodes)", fontsize=13.5, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out1 = OUT_DIR / "comprehensive_eval_summary.png"
    fig.savefig(out1, dpi=150)
    plt.close(fig)

    # --- Figure 2: 3x4 12-Archetype Unseen Room Trajectory Mosaic (`stress_12archetypes_mosaic.png`) ---
    # Pick 1 representative unseen room per archetype (first 6 std `R40..45`, first 6 hard `R148..153`)
    rep_rids = [42, 43, 44, 45, 40, 41, 148, 149, 150, 151, 152, 153]
    fig, axes = plt.subplots(3, 4, figsize=(22, 15.5), dpi=140)
    fig.patch.set_facecolor("#FAF8F5")
    mat_col = {"itu_concrete": "#1E293B", "itu_brick": "#7C2D12", "itu_plasterboard": "#64748B", "itu_glass": "#0EA5E9", "itu_metal": "#EA580C", "itu_wood": "#A16207"}

    for idx, rid in enumerate(rep_rids):
        ax = axes[idx // 4, idx % 4]
        ax.set_facecolor("#FFFFFF")
        spec = generate_procedural_room(rid)
        arch = archetype_for_room_id(rid)

        for o in spec.obstacles:
            fc = "#FDBA74" if o.material == "itu_metal" else ("#CBD5E1" if o.material == "itu_concrete" else "#E7D5B8")
            ec = "#C2410C" if o.material == "itu_metal" else "#475569"
            ax.add_patch(Rectangle((o.cx - 0.5 * o.sx, o.cy - 0.5 * o.sy), o.sx, o.sy, facecolor=fc, edgecolor=ec, linewidth=0.9, alpha=0.85))
        for w in spec.walls:
            col = mat_col.get(w.material, "#1E293B")
            lw = 2.6 if w.material == "itu_metal" else (2.0 if w.material == "itu_glass" else 2.2)
            ls = "--" if w.material == "itu_glass" else "-"
            ax.plot([w.x0, w.x1], [w.y0, w.y1], color=col, linewidth=lw, linestyle=ls)

        ep0 = [r for r in eps if int(r["room_id"]) == rid and int(r["ep_idx"]) == 0]
        by_m = {r["method"]: r for r in ep0}

        if ep0:
            rx0, ry0, _ = ep0[0]["robot_start"]
            tx_x, tx_y, tx_z = ep0[0]["tx_pose"]
            ax.scatter([rx0], [ry0], c="#2563EB", s=55, marker="o", zorder=8, label="Start" if idx == 0 else None)
            ax.scatter([tx_x], [tx_y], c="#DC2626", s=160, marker="*", zorder=9, label="Omni TX" if idx == 0 else None)
            ax.add_patch(Circle((tx_x, tx_y), 1.0, fill=False, edgecolor="#DC2626", linestyle=":", linewidth=1.2))

        for m, col, ls, lw, lbl in [
            ("O1_B3_Omni_V3Stop", "#F59E0B", "--", 1.5, "O1: B3+V3Stop"),
            ("V3_Omni_48Room", "#8B5CF6", "-.", 1.6, "V3-Omni (48-Room OOD)"),
            ("V3_Omni_Scaled", "#0D9488", "-", 2.3, "V3-Omni Scaled"),
        ]:
            if m in by_m and by_m[m]["traj_xy"]:
                tr = np.asarray(by_m[m]["traj_xy"], dtype=np.float32)
                ax.plot(tr[:, 0], tr[:, 1], color=col, linestyle=ls, linewidth=lw, alpha=0.92, label=lbl if idx == 0 else None)
                ax.scatter([tr[-1, 0]], [tr[-1, 1]], c=col, s=36, marker="s", zorder=7)

        r_sc = by_m.get("V3_Omni_Scaled")
        r_48 = by_m.get("V3_Omni_48Room")
        tag = "HARD" if rid >= 100 else "STD"
        if r_sc and r_48:
            ok_s = "OK" if r_sc["success"] else "FAIL"
            ok_4 = "OK" if r_48["success"] else "FAIL"
            ax.set_title(
                f"[{tag}] R{rid:03d} {arch}\nScaled: {ok_s} {r_sc['final_dist_m']:.2f}m ({r_sc['sim_t_s']:.0f}s) | 48Rm: {ok_4} {r_48['final_dist_m']:.2f}m",
                fontsize=8.6, fontweight="bold", color="#0F766E" if r_sc["success"] else "#B91C1C",
            )
        ax.set_xlim(-0.3, spec.width_x + 0.3)
        ax.set_ylim(-0.3, spec.height_y + 0.3)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=5, fontsize=9.5, frameon=True, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle("Unseen 12-Archetype Indoor Environments & Closed-Loop Trajectories (Concrete=Dark, Glass=Dashed Blue, Metal=Orange)", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out2 = OUT_DIR / "stress_12archetypes_mosaic.png"
    fig.savefig(out2, dpi=140)
    plt.close(fig)
    print(f"Saved plots:\n  {out1}\n  {out2}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["main112", "stress72", "plot"], required=True)
    p.add_argument("--episodes-per-room", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--deploy-48", type=str, default=str(DEPLOY_DIR / "v3_omni_48room"))
    p.add_argument("--deploy-scaled", type=str, default=str(DEPLOY_DIR / "v3_omni_scaled"))
    args = p.parse_args()

    if args.mode == "main112":
        run_main_112(args)
    elif args.mode == "stress72":
        run_stress_72(args)
    elif args.mode == "plot":
        generate_plots()


if __name__ == "__main__":
    main()
