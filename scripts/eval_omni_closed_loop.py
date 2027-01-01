"""Closed-Loop Omni-TX (`tx_pattern="iso"`) Ablation (O0-O5) & 48-Room Head-to-Head Benchmark.

Implements Codex Section 19 exact ablation matrix under 100% unified Omni-TX physics (`assert_omni_engine`),
pure 2D LiDAR SLAM (ZERO GT pose), unknown TX power `P0` in `[-14, +14] dB`, and `OmniSafetyFilter`:
  - `O0_B3_Omni_V2Stop`      : Fair B3-Omni (768 2D + 3-height) + V2 stopping rule
  - `O1_B3_Omni_V3Stop`      : Fair B3-Omni (768 2D + 3-height) + V3 Bayesian Terminal Stop
  - `O2_V3_FixedZ_AStar`     : V3-Omni ONNX (fixed mid-height) + Pure A* + V2 stop
  - `O3_V3_FullZ_AStar`      : V3-Omni ONNX (3-height GL) + Pure A* + V2 stop
  - `O4_V3_FullZ_EIG_V2Stop` : V3-Omni ONNX (3-height GL) + Fast Location EIG + V2 stop
  - `O5_V3_Omni_Full`        : Full V3-Omni (3-height GL + Fast Location EIG + Bayesian Terminal Stop!)

Supports:
  - `--mode ablations16` : Runs O0..O5 across 16 unseen Omni rooms (`R40..R47` + `R48..R55`), parallel GPU workers!
  - `--mode all48`       : Runs `O5_V3_Omni_Full` across ALL 48 Omni rooms (`R00..R47`) for direct head-to-head
                           comparison vs directional-trained V2-on-Omni (`38/48`)!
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
from sim.lidar_sim import Lidar2DSimulator, LocalOccupancyMapper
from sim.lidar_slam import LidarScanMatcher
from sim.procedural_rooms import generate_procedural_room
from sim.propagation_sionna import DualAntennaGeometry, Sionna3GHzEngine
from sim.receiver_b210 import B210PSDReceiver, ScaleInvariantRFNormalizer
from sim.scene_builder import IndoorSceneSpec

CACHE_DIR = ROOT / "data" / "scene_cache"
DEPLOY_DIR = ROOT / "deployment"
OUT_DIR = ROOT / "data" / "demo_outputs"

ALL_ABLATION_METHODS = [
    "O0_B3_Omni_V2Stop",
    "O1_B3_Omni_V3Stop",
    "O2_V3_FixedZ_AStar",
    "O3_V3_FullZ_AStar",
    "O4_V3_FullZ_EIG_V2Stop",
    "O5_V3_Omni_Full",
]


def run_omni_episode(
    method: str,
    eng: Sionna3GHzEngine,
    spec: IndoorSceneSpec,
    wm_v3: Optional[ONNXSpatialEMWorldModelV3Omni],
    p0_shift_db: float,
    max_time_s: float = 65.0,
    seed: int = 0,
) -> Dict:
    """Execute one closed-loop Omni-TX episode with strict physics & zero-threshold discipline."""
    assert_omni_engine(eng)
    dt = 1.0 / 60.0
    rf_period = 1.0 / 12.0
    ctrl_period = 1.0 / 15.0
    lidar_period = 1.0 / 5.5
    plan_period = 0.45

    rx0, ry0, ryaw0 = spec.default_robot_start
    tx_x, tx_y, tx_z, _ = spec.default_tx_pose

    chassis = MecanumChassisSim(rx0, ry0, ryaw0, collision_fn=spec.is_free, collision_radius_m=0.28, seed=seed)
    gimbal = PanGimbalSim(fast_aim=True, s1_init=97, backlash_deg=1.5)
    lidar = Lidar2DSimulator(spec.lidar_segments(), seed=seed)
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
    normalizer = ScaleInvariantRFNormalizer(window=48)
    sig_freqs_86 = receiver.freqs_offset_hz[receiver.sig_mask]
    sig_freqs_16 = np.linspace(sig_freqs_86[0], sig_freqs_86[-1], 16)

    use_v3_stop = method in ("O1_B3_Omni_V3Stop", "O5_V3_Omni_Full")
    term_ctrl = TerminalBayesController(TerminalBayesConfig()) if use_v3_stop else None

    belief_b3: Optional[ScaleInvariantOmniSourceBelief] = None
    belief_v3: Optional[WorldModelV3OmniBelief] = None

    if method in ("O0_B3_Omni_V2Stop", "O1_B3_Omni_V3Stop"):
        belief_b3 = ScaleInvariantOmniSourceBelief(
            spec.width_x, spec.height_y, num_sites=768, wall_atten_db=9.0, marginalize_height=True, seed=seed
        )
    else:
        assert wm_v3 is not None, f"Method {method} requires V3-Omni ONNX model!"
        marg_z = method != "O2_V3_FixedZ_AStar"
        use_act = method in ("O4_V3_FullZ_EIG_V2Stop", "O5_V3_Omni_Full")
        belief_v3 = WorldModelV3OmniBelief(
            wm_v3, spec.width_x, spec.height_y, num_global=768,
            use_active_planner=use_act, marginalize_height=marg_z, fixed_height_idx=1,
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
    min_clear = float(np.min(lidar_ranges[np.isfinite(lidar_ranges)]))
    collisions = 0
    collision_events = 0
    prev_collided = False

    min_tx_dist = math.hypot(rx0 - tx_x, ry0 - tx_y)
    first_arrive_t = -1.0
    overshoot_dist_m = 0.0
    prev_gt_xy = (rx0, ry0)

    next_rf_t, next_ctrl_t, next_lidar_t, next_plan_t = 0.0, 0.0, lidar_period, 0.0
    cmd_hist: Deque[Tuple[float, float, float]] = deque([(0.0, gimbal.commanded_body_deg, est_yaw)])

    traj_xy: List[Tuple[float, float]] = [(rx0, ry0)]
    rel_peak_hist: List[float] = []
    arrival_reason = "timeout"
    survey_s = 2.0
    verify_s = 0.0
    strafe_phase = 0.0
    goal_xy = (est_x, est_y)
    mode_xy = (est_x, est_y)
    plan_latencies_ms: List[float] = []
    sub_timings: List[Dict[str, float]] = []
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

        # 5.5 Hz RPLIDAR A1 scan + SLAM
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
            traj_xy.append((st.x, st.y))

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

            # Re-score visited safe poses on planning ticks for V3 Terminal Controller
            if term_ctrl is not None and t >= survey_s:
                term_ctrl.rescore_visited_safe_poses(px_p, py_p, w_p)
                # Override planning goal if VERIFY requests lateral parallax or r_best backtrack!
                if term_ctrl.state == "VERIFY" and term_ctrl._parallax_target is not None:
                    goal_xy = term_ctrl._parallax_target

            ta0 = time.perf_counter()
            current_path = navigator.plan_path(occ_mapper, (est_x, est_y), goal_xy)
            astar_ms = (time.perf_counter() - ta0) * 1e3

            if not use_v3_stop:
                # V2 stopping rule (for O0 / O2 / O3 / O4 controlled ablation)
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

            tot_plan_ms = (time.perf_counter() - tp0) * 1e3
            plan_latencies_ms.append(tot_plan_ms)
            if belief_v3 is not None:
                td = dict(belief_v3.last_timing_ms)
                td["astar_ms"] = astar_ms
                td["total_ms"] = tot_plan_ms
                sub_timings.append(td)

        # 15 Hz Mecanum Execution + High-Frequency Bayesian Terminal Stop + OmniSafetyFilter!
        if t >= next_ctrl_t:
            next_ctrl_t += ctrl_period
            if t < survey_s:
                chassis.stop(t)
            else:
                cur_fin = lidar_ranges[np.isfinite(lidar_ranges)]
                cur_min_l = float(np.min(cur_fin)) if len(cur_fin) > 0 else 12.0

                # High-frequency (15 Hz!) Bayesian terminal arrival evaluation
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

    final_dist = math.hypot(chassis.state.x - tx_x, chassis.state.y - tx_y)
    slam_err = math.hypot(est_x - chassis.state.x, est_y - chassis.state.y)
    bs = belief_v3.summary() if belief_v3 is not None else belief_b3.summary()
    est_err = math.hypot(float(bs["mode_x"]) - tx_x, float(bs["mode_y"]) - tx_y)

    # Aggregate submodule timing P95
    timing_p95: Dict[str, float] = {}
    if sub_timings:
        keys = set().union(*[d.keys() for d in sub_timings])
        for k in sorted(keys):
            vals = [d[k] for d in sub_timings if k in d]
            if vals:
                timing_p95[k] = round(float(np.percentile(vals, 95)), 2)

    success = (final_dist <= 1.0) and (collisions == 0)
    return {
        "method": method,
        "room": spec.name,
        "tx_pattern": "iso",
        "p0_shift_db": p0_shift_db,
        "success": success,
        "reason": arrival_reason,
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
        "timing_p95_ms": timing_p95,
        "traj_xy": traj_xy,
    }


def _worker_run_room_methods(args: Tuple[int, List[str], float]) -> Tuple[int, Dict[str, Dict]]:
    rid, methods, p0_shift = args
    spec = generate_procedural_room(rid)
    eng = Sionna3GHzEngine(
        spec, CACHE_DIR, tx_pattern="iso", max_depth=3, samples_per_src=150_000,
        refraction=True, diffraction=False, geom=DualAntennaGeometry(),
    )
    assert_omni_engine(eng)
    need_wm = any(m not in ("O0_B3_Omni_V2Stop", "O1_B3_Omni_V3Stop") for m in methods)
    wm_v3 = ONNXSpatialEMWorldModelV3Omni(DEPLOY_DIR, extent_m=16.0) if need_wm else None
    out: Dict[str, Dict] = {}
    for m in methods:
        r = run_omni_episode(m, eng, spec, wm_v3, p0_shift_db=p0_shift, max_time_s=65.0, seed=100 + rid)
        r["room_id"] = rid
        r["split"] = "train" if rid < 34 else ("val" if rid < 40 else ("test" if rid < 48 else "blind"))
        out[m] = r
        tag = "OK  " if r["success"] else "FAIL"
        print(
            f"  [R{rid:02d} {m:22s}] {tag} | dist={r['final_dist_m']:4.2f}m (min {r['min_dist_m']:4.2f}m, ovs {r['overshoot_m']:4.2f}m) "
            f"| est={r['est_err_m']:4.2f}m | coll={r['collisions']} | p95={r['plan_p95_ms']:4.1f}ms | {r['reason']}",
            flush=True,
        )
    return rid, out


def summarize_rows(rows: List[Dict]) -> Dict[str, float]:
    n = len(rows)
    if n == 0:
        return {}
    dists = np.array([r["final_dist_m"] for r in rows], dtype=np.float64)
    mins = np.array([r["min_dist_m"] for r in rows], dtype=np.float64)
    drifts = np.array([r["drift_m"] for r in rows], dtype=np.float64)
    ovs = np.array([r["overshoot_m"] for r in rows], dtype=np.float64)
    ests = np.array([r["est_err_m"] for r in rows], dtype=np.float64)
    p95s = np.array([r["plan_p95_ms"] for r in rows], dtype=np.float64)
    succ = sum(1 for r in rows if r["success"])
    colls = sum(int(r["collisions"]) for r in rows)
    miss_den = [r for r in rows if r["min_dist_m"] <= 0.50]
    miss_num = [r for r in miss_den if r["final_dist_m"] > 1.0]
    stop_den = [r for r in rows if r["reason"] != "timeout"]
    stop_num = [r for r in stop_den if r["final_dist_m"] > 1.0]
    return {
        "n": n,
        "succ": succ,
        "succ_pct": round(100.0 * succ / n, 1),
        "med_dist_m": round(float(np.median(dists)), 2),
        "p90_dist_m": round(float(np.percentile(dists, 90)), 2),
        "max_dist_m": round(float(np.max(dists)), 2),
        "med_est_m": round(float(np.median(ests)), 2),
        "med_drift_m": round(float(np.median(drifts)), 2),
        "p90_drift_m": round(float(np.percentile(drifts, 90)), 2),
        "med_overshoot_m": round(float(np.median(ovs)), 2),
        "missed_arrival_pct": round(100.0 * len(miss_num) / max(1, len(miss_den)), 1),
        "false_stop_pct": round(100.0 * len(stop_num) / max(1, len(stop_den)), 1),
        "total_collisions": colls,
        "plan_p95_ms": round(float(np.median(p95s)), 1),
    }


def save_16room_omni_figure(room_ids: List[int], by_method: Dict[str, Dict[int, Dict]], methods: List[str], out_path: Path) -> None:
    fig, axes = plt.subplots(4, 4, figsize=(20, 17.5), dpi=135)
    fig.patch.set_facecolor("#fbfaf7")
    colors = {
        "O0_B3_Omni_V2Stop": "#2563eb",
        "O1_B3_Omni_V3Stop": "#6366f1",
        "O2_V3_FixedZ_AStar": "#f59e0b",
        "O3_V3_FullZ_AStar": "#0d9488",
        "O4_V3_FullZ_EIG_V2Stop": "#a855f7",
        "O5_V3_Omni_Full": "#16a34a",
    }
    shorts = {
        "O0_B3_Omni_V2Stop": "O0",
        "O1_B3_Omni_V3Stop": "O1",
        "O2_V3_FixedZ_AStar": "O2",
        "O3_V3_FullZ_AStar": "O3",
        "O4_V3_FullZ_EIG_V2Stop": "O4",
        "O5_V3_Omni_Full": "O5",
    }

    for idx, rid in enumerate(room_ids[:16]):
        spec = generate_procedural_room(rid)
        ax = axes[idx // 4, idx % 4]
        ax.set_facecolor("#f3f4f6")
        for w in spec.walls:
            c = "#f59e0b" if w.material == "itu_metal" else ("#06b6d4" if w.material == "itu_glass" else "#374151")
            ax.plot([w.x0, w.x1], [w.y0, w.y1], color=c, lw=2.1, zorder=3)
        for b in spec.obstacles:
            fc = "#f59e0b" if b.material == "itu_metal" else ("#b45309" if b.material == "itu_wood" else "#6b7280")
            ax.add_patch(Rectangle((b.cx - 0.5 * b.sx, b.cy - 0.5 * b.sy), b.sx, b.sy, fc=fc, ec="#111", alpha=0.8, zorder=3))

        tx_x, tx_y, tx_z, _ = spec.default_tx_pose
        # Omnidirectional TX: isotropic 1.0 m goal ring + star (NO directional wedge!)
        ax.add_patch(Circle((tx_x, tx_y), 1.0, fc="#ef4444", alpha=0.10, ec="#ef4444", ls="--", lw=1.2, zorder=4))
        ax.scatter([tx_x], [tx_y], s=110, marker="*", color="#ef4444", ec="white", zorder=9)
        rx0, ry0, _ = spec.default_robot_start
        ax.scatter([rx0], [ry0], s=48, color="#111827", zorder=8)

        parts = []
        for m in methods:
            r = by_method[m][rid]
            pts = np.asarray(r["traj_xy"])
            is_main = m == "O5_V3_Omni_Full"
            ls = "-" if is_main else ("--" if m.startswith("O0") else "-.")
            lw = 2.4 if is_main else 1.4
            ax.plot(pts[:, 0], pts[:, 1], color=colors.get(m, "#111"), ls=ls, lw=lw, zorder=7 if is_main else 5, label=m if idx == 0 else None)
            ax.scatter([pts[-1, 0]], [pts[-1, 1]], s=34, color=colors.get(m, "#111"), ec="white", zorder=8)
            parts.append(f"{shorts.get(m, m)}:{r['final_dist_m']:.2f}m")

        ax.set_xlim(0, spec.width_x)
        ax.set_ylim(0, spec.height_y)
        ax.set_aspect("equal")
        ax.set_title(f"{spec.name.replace('room_', 'R')} (z={tx_z:.2f}m)\n" + " | ".join(parts), fontsize=7.5, fontweight="bold")
        if idx == 0:
            ax.legend(loc="upper left", fontsize=6.5, framealpha=0.9)

    fig.suptitle(
        "V3-Omni 16 Unseen Rooms (R40..R55, Omni TX iso+H, LiDAR SLAM Only, Unknown P0 +-14 dB, Zero dB Thresholds)",
        fontsize=12.5, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=135)
    plt.close(fig)


def save_48room_v3_mosaic(rows: List[Dict], out_path: Path) -> None:
    rows_sorted = sorted(rows, key=lambda r: r["room_id"])
    fig, axes = plt.subplots(6, 8, figsize=(26, 18.5), dpi=120)
    fig.patch.set_facecolor("#fbfaf7")
    for idx, r in enumerate(rows_sorted[:48]):
        rid = r["room_id"]
        spec = generate_procedural_room(rid)
        ax = axes[idx // 8, idx % 8]
        ax.set_facecolor("#ecfdf5" if r["success"] else "#fef2f2")
        for w in spec.walls:
            c = "#f59e0b" if w.material == "itu_metal" else ("#06b6d4" if w.material == "itu_glass" else "#374151")
            ax.plot([w.x0, w.x1], [w.y0, w.y1], color=c, lw=1.4, zorder=3)
        for b in spec.obstacles:
            ax.add_patch(Rectangle((b.cx - 0.5 * b.sx, b.cy - 0.5 * b.sy), b.sx, b.sy, fc="#9ca3af", ec="#111", alpha=0.7, zorder=3))
        tx_x, tx_y, _, _ = spec.default_tx_pose
        ax.add_patch(Circle((tx_x, tx_y), 1.0, fc="#ef4444", alpha=0.10, ec="#ef4444", ls="--", lw=0.9, zorder=4))
        ax.scatter([tx_x], [tx_y], s=65, marker="*", color="#ef4444", ec="white", zorder=9)
        pts = np.asarray(r["traj_xy"])
        ax.plot(pts[:, 0], pts[:, 1], color="#15803d" if r["success"] else "#b91c1c", lw=1.8, zorder=7)
        ax.scatter([pts[0, 0]], [pts[0, 1]], s=24, color="#111827", zorder=8)
        ax.scatter([pts[-1, 0]], [pts[-1, 1]], s=28, color="#15803d" if r["success"] else "#b91c1c", ec="white", zorder=8)
        ax.set_xlim(0, spec.width_x)
        ax.set_ylim(0, spec.height_y)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        tag = "OK" if r["success"] else "FAIL"
        ax.set_title(f"R{rid:02d} [{r['split'][:2]}] {tag} {r['final_dist_m']:.2f}m (c={r['collisions']})", fontsize=7.2, fontweight="bold")
    s_all = summarize_rows(rows_sorted)
    fig.suptitle(
        f"V3-Omni (O5 Full) Across ALL 48 Omni-TX Rooms: {s_all['succ']}/48 ({s_all['succ_pct']:.1f}%) | "
        f"MedDist={s_all['med_dist_m']}m | P90={s_all['p90_dist_m']}m | Coll={s_all['total_collisions']} | PlanP95={s_all['plan_p95_ms']}ms",
        fontsize=13.5, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["ablations16", "all48"], default="ablations16")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    p0_pattern = [-14.0, +10.0, -8.0, +12.0, -12.0, +6.0, -10.0, +14.0]
    t0 = time.perf_counter()

    if args.mode == "ablations16":
        room_ids = list(range(40, 56))  # R40..R47 + R48..R55
        methods = args.methods or ALL_ABLATION_METHODS
        print(f"=== Running V3-Omni Closed-Loop Ablations ({len(methods)} methods x 16 unseen rooms R40..R55, workers={args.workers}) ===", flush=True)
        jobs = [(rid, methods, p0_pattern[rid % len(p0_pattern)]) for rid in room_ids]
        by_method: Dict[str, Dict[int, Dict]] = {m: {} for m in methods}

        if args.workers <= 1:
            for j in jobs:
                rid, out = _worker_run_room_methods(j)
                for m, r in out.items():
                    by_method[m][rid] = r
        else:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
                futs = [ex.submit(_worker_run_room_methods, j) for j in jobs]
                for fut in as_completed(futs):
                    rid, out = fut.result()
                    for m, r in out.items():
                        by_method[m][rid] = r

        print("\n=== O0-O5 CLOSED-LOOP OMNI SUMMARY (16 UNSEEN ROOMS: R40..R47 + R48..R55) ===", flush=True)
        summary_all: Dict[str, Dict] = {}
        for m in methods:
            r40_47 = [by_method[m][rid] for rid in range(40, 48)]
            r48_55 = [by_method[m][rid] for rid in range(48, 56)]
            r_all = r40_47 + r48_55
            s1, s2, st = summarize_rows(r40_47), summarize_rows(r48_55), summarize_rows(r_all)
            summary_all[m] = {"R40_47": s1, "R48_55": s2, "ALL_16": st}
            print(
                f"  {m:22s} | R40-47={s1['succ']}/8 | R48-55={s2['succ']}/8 | ALL={st['succ']:2d}/16 ({st['succ_pct']:5.1f}%) | "
                f"Med={st['med_dist_m']:.2f}m P90={st['p90_dist_m']:.2f}m Est={st['med_est_m']:.2f}m | "
                f"Drift={st['med_drift_m']:.2f}m Miss={st['missed_arrival_pct']:4.1f}% FStop={st['false_stop_pct']:4.1f}% | "
                f"Coll={st['total_collisions']} | P95={st['plan_p95_ms']:.1f}ms",
                flush=True,
            )

        out_json = OUT_DIR / "v3_omni_16rooms_ablations.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        # Strip heavy traj_xy from JSON summary to keep compact
        compact = {
            "summary": summary_all,
            "per_room": {
                m: [{k: v for k, v in by_method[m][rid].items() if k != "traj_xy"} for rid in room_ids]
                for m in methods
            },
        }
        out_json.write_text(json.dumps(compact, indent=2), encoding="utf-8")
        plot_methods = [m for m in ["O0_B3_Omni_V2Stop", "O3_V3_FullZ_AStar", "O5_V3_Omni_Full"] if m in methods]
        if not plot_methods:
            plot_methods = methods[:3]
        out_png = OUT_DIR / "v3_omni_16rooms_ablations.png"
        save_16room_omni_figure(room_ids, by_method, plot_methods, out_png)
        print(f"Saved 16-room Omni ablation JSON to {out_json} and figure to {out_png} in {time.perf_counter()-t0:.1f}s!")

    else:  # all48
        room_ids = list(range(48))
        methods = args.methods or ["O5_V3_Omni_Full"]
        m0 = methods[0]
        print(f"=== Running {m0} Across ALL 48 Omni-TX Rooms (R00..R47, workers={args.workers}) ===", flush=True)
        jobs = [(rid, [m0], p0_pattern[rid % len(p0_pattern)]) for rid in room_ids]
        rows: List[Dict] = []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(_worker_run_room_methods, j) for j in jobs]
            for fut in as_completed(futs):
                _, out = fut.result()
                rows.append(out[m0])
        rows.sort(key=lambda r: r["room_id"])
        summary = {
            "overall_48": summarize_rows(rows),
            "train_34": summarize_rows([r for r in rows if r["room_id"] < 34]),
            "val_6": summarize_rows([r for r in rows if 34 <= r["room_id"] < 40]),
            "test_8": summarize_rows([r for r in rows if 40 <= r["room_id"] < 48]),
        }
        print("\n=== V3-OMNI (O5 FULL) ON ALL 48 OMNI-TX ROOMS — AGGREGATE SUMMARY ===", flush=True)
        for k, s in summary.items():
            print(
                f"  {k:10s} | Succ={s['succ']:2d}/{s['n']} ({s['succ_pct']:5.1f}%) | "
                f"MedDist={s['med_dist_m']:.2f}m (P90 {s['p90_dist_m']:.2f}m, Max {s['max_dist_m']:.2f}m) | "
                f"MedEst={s['med_est_m']:.2f}m | Drift={s['med_drift_m']:.2f}m | "
                f"MissArr={s['missed_arrival_pct']:4.1f}% | FalseStop={s['false_stop_pct']:4.1f}% | "
                f"Coll={s['total_collisions']} | PlanP95={s['plan_p95_ms']:.1f}ms",
                flush=True,
            )
        out_json = OUT_DIR / "v3_omni_48_rooms.json"
        out_json.write_text(json.dumps({
            "summary": summary,
            "per_room": [{k: v for k, v in r.items() if k != "traj_xy"} for r in rows],
        }, indent=2), encoding="utf-8")
        out_png = OUT_DIR / "v3_omni_48_rooms_mosaic.png"
        save_48room_v3_mosaic(rows, out_png)
        print(f"Saved 48-room V3-Omni results to {out_json} and mosaic to {out_png} in {time.perf_counter()-t0:.1f}s!")


if __name__ == "__main__":
    main()
