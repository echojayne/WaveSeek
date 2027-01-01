"""Open-Loop Replay Evaluation & Strict Power-Shift Invariance Verifier (8 Unseen Rooms).

Records identical closed-loop robot trajectories (RF observations + live SLAM LiDAR maps +
ground-truth TX evaluated strictly outside inference) across the 8 unseen test rooms (40..47),
then feeds the EXACT SAME observation stream to any belief model to cleanly separate:
  - Belief localization accuracy (True-source NLL, P(r < 0.5m / 1.0m), Top-1/Top-3 cluster hit rate, Medoid err)
  - Strict common-offset power invariance across shift in [-20, -14, -7, 0, 7, 14, 20] dB!
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Deque, Dict, List, Tuple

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

CACHE_DIR = ROOT / "data" / "scene_cache"
DEPLOY_DIR = ROOT / "deployment"
REPLAY_PATH = ROOT / "data" / "replays" / "unseen_8rooms_replay.pkl"


def record_open_loop_replays(out_path: Path = REPLAY_PATH, max_time_s: float = 55.0) -> List[Dict]:
    """Generate & cache deterministic 8-unseen-room trajectories using clean B3_GeoBelief + OmniSafetyFilter."""
    test_room_ids = list(range(40, 48))
    p0_shifts = [-14.0, +10.0, -8.0, +12.0, -12.0, +6.0, -10.0, +14.0]
    replays: List[Dict] = []

    print("=== Recording Deterministic Open-Loop Replays on 8 Unseen Test Rooms (E2 Clean B3 + OmniSafety) ===")
    for idx, rid in enumerate(test_room_ids):
        spec = generate_procedural_room(rid)
        p0_sh = p0_shifts[idx]
        eng = Sionna3GHzEngine(
            spec, CACHE_DIR, max_depth=3, samples_per_src=150_000, refraction=True, diffraction=False,
            geom=DualAntennaGeometry(),
        )
        dt = 1.0 / 60.0
        rf_period = 1.0 / 12.0
        ctrl_period = 1.0 / 15.0
        lidar_period = 1.0 / 5.5
        plan_period = 0.45

        rx0, ry0, ryaw0 = spec.default_robot_start
        tx_x, tx_y, tx_z, tx_yaw = spec.default_tx_pose
        seed = 100 + rid

        chassis = MecanumChassisSim(rx0, ry0, ryaw0, collision_fn=spec.is_free, collision_radius_m=0.28, seed=seed)
        gimbal = PanGimbalSim(fast_aim=True, s1_init=97, backlash_deg=1.5)
        lidar = Lidar2DSimulator(spec.lidar_segments(), seed=seed)
        occ_mapper = LocalOccupancyMapper(spec.width_x, spec.height_y, resolution_m=0.15)
        slam = LidarScanMatcher()
        slam.reset(rx0, ry0, ryaw0)
        navigator = LidarGridNavigator(safety_radius_m=0.35)

        receiver = B210PSDReceiver(seed=seed)
        receiver.reset_episode_randomization(randomize=False)
        receiver.ep_p0_db += p0_sh
        normalizer = ScaleInvariantRFNormalizer(window=48)
        sig_freqs_86 = receiver.freqs_offset_hz[receiver.sig_mask]
        sig_freqs_16 = np.linspace(sig_freqs_86[0], sig_freqs_86[-1], 16)

        belief_geo = ScaleInvariantSourceBelief(
            spec.width_x, spec.height_y, num_particles=1536, wall_atten_db=9.0,
            use_invariant_likelihood=True, seed=seed,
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
        current_path = [(est_x, est_y)]
        goal_xy = (est_x, est_y)
        collisions = 0
        verify_s = 0.0
        strafe_phase = 0.0
        rel_peak_hist: List[float] = []

        next_rf_t, next_ctrl_t, next_lidar_t, next_plan_t = 0.0, 0.0, lidar_period, 0.0
        cmd_hist: Deque[Tuple[float, float, float]] = deque([(0.0, gimbal.commanded_body_deg, est_yaw)])

        # Captured open-loop stream: RF records + periodic snapshots of occ_mapper at planning ticks
        rf_records: List[RFObservationRecord] = []
        checkpoints: List[Dict] = []
        t = 0.0

        for _ in range(int(max_time_s / dt)):
            vx_meas, vy_meas, _, _ = chassis.step(dt)
            gimbal.step(dt)
            st = chassis.state
            t = st.t
            if st.collided:
                collisions += 1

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
                belief_geo.add_observation(rec)
                rf_records.append(rec)
                rel_peak_hist.append(float(nf["rel_to_ep_peak_a_db"]))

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

                # Save replay checkpoint every ~2.25 s (5 plan ticks) for fast open-loop evaluation
                if len(rf_records) >= 12 and (len(checkpoints) == 0 or (t - checkpoints[-1]["t"]) >= 2.2):
                    checkpoints.append({
                        "t": float(t),
                        "obs_end_idx": len(rf_records),
                        "log_odds": occ_mapper.log_odds.copy(),
                        "seen": occ_mapper.seen.copy(),
                        "robot_gt_xy": (float(st.x), float(st.y)),
                    })

                w_p = belief_geo.weights()
                p_near = float(np.sum(w_p[np.hypot(belief_geo.px - est_x, belief_geo.py - est_y) < 1.20]))
                rec_rel = max(rel_peak_hist[-18:], default=-99.0)
                if st.wheel_dist_m > 2.5 and dist_g < 0.85 and p_near >= 0.38 and rec_rel >= -5.5:
                    verify_s += plan_period
                    if verify_s >= 1.0:
                        chassis.stop(t)
                        break
                else:
                    verify_s = max(0.0, verify_s - 0.5 * plan_period)

            if t >= next_ctrl_t:
                next_ctrl_t += ctrl_period
                if t < 2.0:
                    chassis.stop(t)
                else:
                    bear_cw = -math.degrees(math.atan2(goal_xy[1] - est_y, goal_xy[0] - est_x))
                    dist_g = math.hypot(est_x - goal_xy[0], est_y - goal_xy[1])
                    strafe_phase += ctrl_period * 1.1
                    strafe_w = (0.0, 0.0)
                    if dist_g > 1.0:
                        ang_ccw = -math.radians(bear_cw) + 0.5 * math.pi
                        amp = 0.10 * math.sin(strafe_phase)
                        strafe_w = (amp * math.cos(ang_ccw), amp * math.sin(ang_ccw))
                    sp_cap = 0.12 if verify_s > 0.0 else (0.24 if dist_g < 1.2 else 0.44)
                    vx, vy, vz, _ = navigator.compute_safe_mecanum_cmd(
                        est_x, est_y, est_yaw, current_path, lidar_ranges, lidar.angles_body_cw_deg,
                        target_look_world_cw_deg=bear_cw, max_speed=sp_cap, strafe_bias_world=strafe_w,
                        vx_now=vx_meas, vy_now=vy_meas, scan_pose_xy_yaw=last_scan_pose,
                    )
                    chassis.set_command(vx, vy, vz, t)

        # Ensure final checkpoint is recorded
        if not checkpoints or checkpoints[-1]["obs_end_idx"] < len(rf_records):
            checkpoints.append({
                "t": float(t),
                "obs_end_idx": len(rf_records),
                "log_odds": occ_mapper.log_odds.copy(),
                "seen": occ_mapper.seen.copy(),
                "robot_gt_xy": (float(chassis.state.x), float(chassis.state.y)),
            })

        final_dist = math.hypot(chassis.state.x - tx_x, chassis.state.y - tx_y)
        print(
            f"  Recorded {spec.name:28s} | dist={final_dist:4.2f}m | coll={collisions} | "
            f"obs={len(rf_records):3d} | ckpts={len(checkpoints):2d} | t={t:4.1f}s",
            flush=True,
        )
        replays.append({
            "room_id": rid,
            "room_name": spec.name,
            "width_x": spec.width_x,
            "height_y": spec.height_y,
            "res": occ_mapper.res,
            "tx_pose": (float(tx_x), float(tx_y), float(tx_z), float(tx_yaw)),
            "p0_shift_db": p0_sh,
            "rf_records": rf_records,
            "checkpoints": checkpoints,
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(replays, f)
    print(f"Saved 8-room open-loop replay bundle to {out_path}")
    return replays


def evaluate_belief_on_replays(
    replays: List[Dict],
    belief_factory,
    name: str,
    verify_shift_invariance: bool = False,
) -> Dict[str, float]:
    """Score a belief class on identical open-loop trajectories (true TX used strictly for metrics)."""
    region_nlls, p_05m, p_10m, top1_hits, top3_hits, medoid_errs, update_ms = [], [], [], [], [], [], []
    final_errs = []

    for ep in replays:
        tx_x, tx_y, _, _ = ep["tx_pose"]
        belief = belief_factory(ep["width_x"], ep["height_y"], ep["room_id"])
        mapper = LocalOccupancyMapper(ep["width_x"], ep["height_y"], resolution_m=ep["res"])
        recs = ep["rf_records"]
        cursor = 0

        for ci, ck in enumerate(ep["checkpoints"]):
            while cursor < ck["obs_end_idx"]:
                belief.add_observation(recs[cursor])
                cursor += 1
            mapper.log_odds = ck["log_odds"].copy()
            mapper.seen = ck["seen"].copy()

            t0 = time.perf_counter()
            if hasattr(belief, "update"):
                belief.update(mapper)
            else:
                belief.update_from_history(mapper)
            update_ms.append((time.perf_counter() - t0) * 1e3)

            w = belief.weights()
            d_tx = np.hypot(belief.px - tx_x, belief.py - tx_y)
            mass_05 = float(np.sum(w[d_tx <= 0.55]))
            mass_10 = float(np.sum(w[d_tx <= 1.05]))
            p_05m.append(mass_05)
            p_10m.append(mass_10)
            region_nlls.append(-math.log(max(1e-6, mass_10)))

            bs = belief.summary()
            err = math.hypot(float(bs["mode_x"]) - tx_x, float(bs["mode_y"]) - tx_y)
            medoid_errs.append(err)
            clusters = bs.get("clusters", [])
            hit1 = len(clusters) >= 1 and math.hypot(clusters[0]["medoid_x"] - tx_x, clusters[0]["medoid_y"] - tx_y) <= 1.25
            hit3 = any(math.hypot(c["medoid_x"] - tx_x, c["medoid_y"] - tx_y) <= 1.25 for c in clusters[:3])
            top1_hits.append(1.0 if hit1 else 0.0)
            top3_hits.append(1.0 if hit3 else 0.0)

            if ci == len(ep["checkpoints"]) - 1:
                final_errs.append(err)

        # Strict common-offset power invariance check on first room (exact full-trajectory replay)!
        if verify_shift_invariance and ep["room_id"] == replays[0]["room_id"]:
            ref_w = belief.weights().copy()
            for shift in [-20.0, -14.0, -7.0, 0.0, 7.0, 14.0, 20.0]:
                b_sh = belief_factory(ep["width_x"], ep["height_y"], ep["room_id"])
                m_sh = LocalOccupancyMapper(ep["width_x"], ep["height_y"], resolution_m=ep["res"])
                cur_sh = 0
                for ck in ep["checkpoints"]:
                    while cur_sh < ck["obs_end_idx"]:
                        r = recs[cur_sh]
                        b_sh.add_observation(
                            RFObservationRecord(
                                t=r.t, x=r.x, y=r.y, yaw_cw_deg=r.yaw_cw_deg,
                                rf_a_world_cw_deg=r.rf_a_world_cw_deg,
                                c_a_db=r.c_a_db + shift, c_b_db=r.c_b_db + shift,
                            )
                        )
                        cur_sh += 1
                    m_sh.log_odds = ck["log_odds"].copy()
                    m_sh.seen = ck["seen"].copy()
                    if hasattr(b_sh, "update"):
                        b_sh.update(m_sh)
                    else:
                        b_sh.update_from_history(m_sh)
                np.testing.assert_allclose(b_sh.weights(), ref_w, atol=1e-5, rtol=1e-5)
            print(f"  [PASS] {name}: strict power-shift invariance verified across [-20..+20] dB (atol=1e-5)!")

    out = {
        "region_nll_1m": round(float(np.mean(region_nlls)), 3),
        "p_within_0.5m": round(float(np.mean(p_05m)), 4),
        "p_within_1.0m": round(float(np.mean(p_10m)), 4),
        "top1_cluster_hit": round(float(np.mean(top1_hits)) * 100.0, 1),
        "top3_cluster_hit": round(float(np.mean(top3_hits)) * 100.0, 1),
        "median_err_m": round(float(np.median(medoid_errs)), 2),
        "final_median_err_m": round(float(np.median(final_errs)), 2),
        "update_p95_ms": round(float(np.percentile(update_ms, 95)), 1),
    }
    print(
        f"  {name:24s} | RegNLL={out['region_nll_1m']:.3f} | P<0.5m={out['p_within_0.5m']*100:4.1f}% | "
        f"P<1.0m={out['p_within_1.0m']*100:4.1f}% | Top1={out['top1_cluster_hit']:4.1f}% | Top3={out['top3_cluster_hit']:4.1f}% | "
        f"MedErr={out['median_err_m']:.2f}m (Final {out['final_median_err_m']:.2f}m) | UpdP95={out['update_p95_ms']:.1f}ms",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true", help="Record fresh 8-room replays")
    args = parser.parse_args()

    if args.record or not REPLAY_PATH.exists():
        replays = record_open_loop_replays(REPLAY_PATH)
    else:
        with open(REPLAY_PATH, "rb") as f:
            replays = pickle.load(f)
        print(f"Loaded {len(replays)} cached unseen-room replays from {REPLAY_PATH}")

    print("\n=== Open-Loop Replay Belief Comparison (Identical 8-Unseen-Room Observation Streams) ===")
    wm_v1 = ONNXSpatialEMWorldModel(DEPLOY_DIR, extent_m=16.0)

    res = {}
    res["E1_B3_Legacy"] = evaluate_belief_on_replays(
        replays,
        lambda wx, hy, rid: ScaleInvariantSourceBelief(wx, hy, num_particles=1536, use_invariant_likelihood=False, seed=100 + rid),
        "E1_B3_LegacyBelief",
        verify_shift_invariance=False,  # Known to fail strict shift invariance!
    )
    res["E2_B3_InvariantT"] = evaluate_belief_on_replays(
        replays,
        lambda wx, hy, rid: ScaleInvariantSourceBelief(wx, hy, num_particles=1536, use_invariant_likelihood=True, likelihood_temp=3.0, seed=100 + rid),
        "E2_B3_InvariantT",
        verify_shift_invariance=True,
    )
    res["E3_OldWM_InvariantT"] = evaluate_belief_on_replays(
        replays,
        lambda wx, hy, rid: WorldModelSourceBelief(wm_v1, wx, hy, num_particles=1536, likelihood_temp=2.0, use_rf_stamp=False, seed=100 + rid),
        "E3_OldWM_InvariantT",
        verify_shift_invariance=True,
    )
    if (DEPLOY_DIR / "observation_model_v2.onnx").exists():
        wm_v2 = ONNXSpatialEMWorldModelV2(DEPLOY_DIR, extent_m=16.0)
        res["E6_V2_WorldModel"] = evaluate_belief_on_replays(
            replays,
            lambda wx, hy, rid: WorldModelV2SourceBelief(
                wm_v2, wx, hy, num_particles=1536, likelihood_temp=2.5, use_active_planner=False, seed=100 + rid
            ),
            "E6_V2_WorldModel",
            verify_shift_invariance=True,
        )
    (REPLAY_PATH.parent / "round1_replay_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
