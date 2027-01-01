"""Omni-TX Open-Loop Replay & Strict Power/Channel-Bias Shift-Invariance Benchmark (8 Unseen Rooms R40..R47).

Records identical closed-loop Omni-TX (`tx_pattern="iso"`) robot trajectories across unseen test rooms
40..47 using fair `B3-Omni` + `OmniSafetyFilter`, then evaluates all belief models on the EXACT SAME
observation streams:
  1. `V2_Dir_on_Omni`    : Directional-trained V2 ONNX model evaluated on Omni stream
  2. `O0_B3_Omni`        : Fair analytical Omni baseline (768 2D XY + 3-node GL TX height)
  3. `O2_V3_Omni_FixedZ` : V3-Omni ONNX model with fixed mid-height (ablation isolating height marginalization)
  4. `O3_V3_Omni_FullZ`  : Full V3-Omni ONNX model (768 global + 256 local + 3-node GL height marginalization)

Verifies strict invariance (`atol=1e-5`) across independent A/B shifts `(da, db) in [-20..+20] dB`!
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
from typing import Deque, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.active_rf_lidar_tracker import (
    LidarGridNavigator,
    RFObservationRecord,
    ScaleInvariantOmniSourceBelief,
    clamp_gimbal_window,
)
from control.world_model_planner_v2 import ONNXSpatialEMWorldModelV2, WorldModelV2SourceBelief
from control.world_model_planner_v3_omni import ONNXSpatialEMWorldModelV3Omni, WorldModelV3OmniBelief
from models.omni_physics import assert_omni_engine
from sim.gimbal_mecanum import MecanumChassisSim, PanGimbalSim, wrap_deg
from sim.lidar_sim import Lidar2DSimulator, LocalOccupancyMapper
from sim.lidar_slam import LidarScanMatcher
from sim.procedural_rooms import generate_procedural_room
from sim.propagation_sionna import DualAntennaGeometry, Sionna3GHzEngine
from sim.receiver_b210 import B210PSDReceiver, ScaleInvariantRFNormalizer

CACHE_DIR = ROOT / "data" / "scene_cache"
DEPLOY_DIR = ROOT / "deployment"
REPLAY_PATH = ROOT / "data" / "replays" / "unseen_8rooms_omni_replay.pkl"


def record_omni_replays(out_path: Path = REPLAY_PATH, max_time_s: float = 55.0) -> List[Dict]:
    """Generate & cache deterministic 8-unseen-room Omni-TX (`tx_pattern='iso'`) trajectories."""
    test_room_ids = list(range(40, 48))
    p0_shifts = [-14.0, +10.0, -8.0, +12.0, -12.0, +6.0, -10.0, +14.0]
    replays: List[Dict] = []

    print("=== Recording Deterministic Omni-TX Open-Loop Replays on Unseen Rooms R40..R47 ===")
    for idx, rid in enumerate(test_room_ids):
        spec = generate_procedural_room(rid)
        p0_sh = p0_shifts[idx]
        eng = Sionna3GHzEngine(
            spec, CACHE_DIR, tx_pattern="iso", max_depth=3, samples_per_src=150_000,
            refraction=True, diffraction=False, geom=DualAntennaGeometry(),
        )
        assert_omni_engine(eng)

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

        belief_omni = ScaleInvariantOmniSourceBelief(
            spec.width_x, spec.height_y, num_sites=768, wall_atten_db=9.0, seed=seed,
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
        cmd_hist: Deque[tuple[float, float, float]] = deque([(0.0, gimbal.commanded_body_deg, est_yaw)])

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
                belief_omni.add_observation(rec)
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
                belief_omni.update_from_history(occ_mapper)
                bsum = belief_omni.summary()
                goal_xy = (float(bsum["mode_x"]), float(bsum["mode_y"]))
                dist_g = math.hypot(est_x - goal_xy[0], est_y - goal_xy[1])
                bear_cw = -math.degrees(math.atan2(goal_xy[1] - est_y, goal_xy[0] - est_x))
                rel_b = wrap_deg(bear_cw - est_yaw)
                sweep_center_body, sweep_half_span = clamp_gimbal_window(
                    rel_b, 110.0 if float(bsum["std_pos_m"]) > 2.2 else 70.0
                )
                current_path = navigator.plan_path(occ_mapper, (est_x, est_y), goal_xy)

                if len(rf_records) >= 12 and (len(checkpoints) == 0 or (t - checkpoints[-1]["t"]) >= 2.2):
                    checkpoints.append({
                        "t": float(t),
                        "obs_end_idx": len(rf_records),
                        "log_odds": occ_mapper.log_odds.copy(),
                        "seen": occ_mapper.seen.copy(),
                        "robot_gt_xy": (float(st.x), float(st.y)),
                    })

                w_p = belief_omni.weights()
                p_near = float(np.sum(w_p[np.hypot(belief_omni.px - est_x, belief_omni.py - est_y) < 1.15]))
                rec_rel = max(rel_peak_hist[-18:], default=-99.0)
                if st.wheel_dist_m > 2.5 and dist_g < 0.65 and p_near >= 0.40 and rec_rel >= -5.5:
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
                    cur_fin = lidar_ranges[np.isfinite(lidar_ranges)]
                    cur_min_l = float(np.min(cur_fin)) if len(cur_fin) > 0 else 12.0
                    if dist_g > 1.0 and cur_min_l > 0.78:
                        ang_ccw = -math.radians(bear_cw) + 0.5 * math.pi
                        amp = 0.10 * math.sin(strafe_phase)
                        strafe_w = (amp * math.cos(ang_ccw), amp * math.sin(ang_ccw))
                    sp_cap = 0.14 if verify_s > 0.0 else (0.24 if dist_g < 1.2 else 0.44)
                    vx, vy, vz, _ = navigator.compute_safe_mecanum_cmd(
                        est_x, est_y, est_yaw, current_path, lidar_ranges, lidar.angles_body_cw_deg,
                        target_look_world_cw_deg=bear_cw, max_speed=sp_cap, strafe_bias_world=strafe_w,
                        vx_now=vx_meas, vy_now=vy_meas, scan_pose_xy_yaw=last_scan_pose,
                    )
                    chassis.set_command(vx, vy, vz, t)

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
            f"  Recorded Omni {spec.name:28s} | dist={final_dist:4.2f}m | coll={collisions} | "
            f"obs={len(rf_records):3d} | ckpts={len(checkpoints):2d} | t={t:4.1f}s",
            flush=True,
        )
        replays.append({
            "tx_pattern": "iso",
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
    print(f"Saved Omni 8-room replay bundle to {out_path}", flush=True)
    return replays


def evaluate_belief_on_omni_replays(
    replays: List[Dict],
    belief_factory,
    name: str,
    verify_shift_invariance: bool = False,
) -> Dict[str, float]:
    """Score any belief model on identical Omni streams using consistent physical 1.0m / 0.5m region metrics."""
    region_nlls, p_05m, p_10m, top1_hits, top3_hits, medoid_errs, update_ms = [], [], [], [], [], [], []
    final_errs, term_errs = [], []

    for ep in replays:
        assert ep.get("tx_pattern") == "iso", "Replay bundle is NOT Omni TX!"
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

            if hasattr(belief, "posterior_2d"):
                px, py, w = belief.posterior_2d()
            else:
                px, py, w = belief.px, belief.py, belief.weights()

            d_tx = np.hypot(px - tx_x, py - tx_y)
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

            r_gt = ck["robot_gt_xy"]
            if math.hypot(r_gt[0] - tx_x, r_gt[1] - tx_y) < 1.5:
                term_errs.append(err)
            if ci == len(ep["checkpoints"]) - 1:
                final_errs.append(err)

    shift_max_diff = float("nan")
    if verify_shift_invariance:
        ep0 = replays[0]
        ck0 = ep0["checkpoints"][min(3, len(ep0["checkpoints"]) - 1)]
        mapper = LocalOccupancyMapper(ep0["width_x"], ep0["height_y"], resolution_m=ep0["res"])
        mapper.log_odds = ck0["log_odds"].copy()
        mapper.seen = ck0["seen"].copy()

        def _post_for_shift(da: float, db: float) -> np.ndarray:
            b = belief_factory(ep0["width_x"], ep0["height_y"], ep0["room_id"])
            for r in ep0["rf_records"][: ck0["obs_end_idx"]]:
                b.add_observation(RFObservationRecord(
                    t=r.t, x=r.x, y=r.y, yaw_cw_deg=r.yaw_cw_deg,
                    rf_a_world_cw_deg=r.rf_a_world_cw_deg,
                    c_a_db=r.c_a_db + da, c_b_db=r.c_b_db + db,
                ))
            if hasattr(b, "update"):
                b.update(mapper)
            else:
                b.update_from_history(mapper)
            return b.posterior_2d()[2] if hasattr(b, "posterior_2d") else b.weights()

        w0 = _post_for_shift(0.0, 0.0)
        shift_max_diff = 0.0
        for da, db in [(-20.0, -20.0), (+20.0, +20.0), (+14.0, -17.0), (-11.0, +18.0)]:
            ws = _post_for_shift(da, db)
            shift_max_diff = max(shift_max_diff, float(np.max(np.abs(ws - w0))))

    res = {
        "name": name,
        "reg_nll_1m": float(np.mean(region_nlls)),
        "p_05m": float(np.mean(p_05m)),
        "p_10m": float(np.mean(p_10m)),
        "top1_hit": float(np.mean(top1_hits)),
        "top3_hit": float(np.mean(top3_hits)),
        "med_err_m": float(np.median(medoid_errs)),
        "final_med_err_m": float(np.median(final_errs)),
        "term_med_err_m": float(np.median(term_errs)) if term_errs else float("nan"),
        "upd_p95_ms": float(np.percentile(update_ms, 95)),
        "shift_max_diff": shift_max_diff,
    }
    print(
        f"  [{name:22s}] RegNLL={res['reg_nll_1m']:.3f} | P<1m={res['p_10m']*100:4.1f}% | "
        f"Top1={res['top1_hit']*100:4.1f}% | Top3={res['top3_hit']*100:4.1f}% | "
        f"MedErr={res['med_err_m']:.2f}m (Fin {res['final_med_err_m']:.2f}m, Term {res['term_med_err_m']:.2f}m) | "
        f"UpdP95={res['upd_p95_ms']:.1f}ms | ShiftDiff={res['shift_max_diff']:.2e}",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true", help="Force re-recording Omni replays")
    args = parser.parse_args()

    if args.record or not REPLAY_PATH.exists():
        replays = record_omni_replays(REPLAY_PATH)
    else:
        with open(REPLAY_PATH, "rb") as f:
            replays = pickle.load(f)
        print(f"Loaded cached Omni replay bundle ({len(replays)} unseen rooms) from {REPLAY_PATH}")

    print("\n=== Open-Loop Replay Comparison on IDENTICAL Omni-TX Streams (Unseen R40..R47) ===", flush=True)
    results = {}

    # 1. Directional-trained V2 ONNX model on Omni stream
    if (DEPLOY_DIR / "observation_model_v2.onnx").exists():
        wm_v2 = ONNXSpatialEMWorldModelV2(DEPLOY_DIR, extent_m=16.0)
        results["V2_Dir_on_Omni"] = evaluate_belief_on_omni_replays(
            replays,
            lambda wx, hy, rid: WorldModelV2SourceBelief(wm_v2, wx, hy, num_particles=1536, seed=100 + rid),
            "V2_Dir_on_Omni",
            verify_shift_invariance=False,
        )

    # 2. Fair analytical B3-Omni (768 2D XY + 3-node GL height)
    results["O0_B3_Omni"] = evaluate_belief_on_omni_replays(
        replays,
        lambda wx, hy, rid: ScaleInvariantOmniSourceBelief(wx, hy, num_sites=768, wall_atten_db=9.0, seed=100 + rid),
        "O0_B3_Omni",
        verify_shift_invariance=True,
    )

    # 3 & 4. V3-Omni ONNX (Fixed mid-height O2 vs Full 3-height GL marginalization O3)
    if (DEPLOY_DIR / "manifest_v3_omni.json").exists():
        wm_v3 = ONNXSpatialEMWorldModelV3Omni(DEPLOY_DIR, extent_m=16.0)
        results["O2_V3_Omni_FixedZ"] = evaluate_belief_on_omni_replays(
            replays,
            lambda wx, hy, rid: WorldModelV3OmniBelief(
                wm_v3, wx, hy, num_global=768, marginalize_height=False, fixed_height_idx=1, seed=100 + rid
            ),
            "O2_V3_Omni_FixedZ",
            verify_shift_invariance=True,
        )
        results["O3_V3_Omni_FullZ"] = evaluate_belief_on_omni_replays(
            replays,
            lambda wx, hy, rid: WorldModelV3OmniBelief(
                wm_v3, wx, hy, num_global=768, marginalize_height=True, seed=100 + rid
            ),
            "O3_V3_Omni_FullZ",
            verify_shift_invariance=True,
        )
        assert results["O3_V3_Omni_FullZ"]["shift_max_diff"] < 1e-5, (
            f"V3-Omni failed strict shift invariance! max_diff={results['O3_V3_Omni_FullZ']['shift_max_diff']}"
        )

    out_json = ROOT / "data" / "demo_outputs" / "omni_replay_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Omni open-loop replay results to {out_json}!")


if __name__ == "__main__":
    main()
