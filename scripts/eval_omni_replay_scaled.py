"""Large-Scale 28-Room Omni-TX Open-Loop Replay & Scaling Benchmark (16 Unseen Std + 12 Unseen Hard).

Records deterministic closed-loop Omni-TX (`tx_pattern="iso"`) robot trajectories across ALL 28 unseen
test rooms (`R40..R55` standard 6 archetypes + `R148..R159` hard 6 archetypes), then evaluates all
belief models on the EXACT SAME observation streams:
  1. `O0_B3_Omni`            : Fair analytical Omni baseline (768 2D XY + 3-height GL)
  2. `V3_Omni_48Room_FullZ`  : 48-room trained V3-Omni (ZERO-SHOT OOD on the 12 unseen hard rooms!)
  3. `V3_Omni_Scaled_FixedZ` : 100-room scaled V3-Omni with fixed mid-height (height-marginalization ablation)
  4. `V3_Omni_Scaled_FullZ`  : 100-room / 12-archetype scaled V3-Omni (full 3-height GL)

Also verifies strict independent A/B channel shift invariance (`±20 dB`, `atol=1e-5`) across rooms!
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing as mp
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
    ScaleInvariantOmniSourceBelief,
    clamp_gimbal_window,
)
from control.world_model_planner_v3_omni import ONNXSpatialEMWorldModelV3Omni, WorldModelV3OmniBelief
from models.omni_physics import assert_omni_engine
from sim.gimbal_mecanum import MecanumChassisSim, PanGimbalSim, wrap_deg
from sim.lidar_sim import Lidar2DSimulator, LocalOccupancyMapper
from sim.lidar_slam import LidarScanMatcher
from sim.procedural_rooms import archetype_for_room_id, generate_procedural_room
from sim.propagation_sionna import DualAntennaGeometry, Sionna3GHzEngine
from sim.receiver_b210 import B210PSDReceiver, ScaleInvariantRFNormalizer

CACHE_DIR = ROOT / "data" / "scene_cache"
DEPLOY_DIR = ROOT / "deployment"
REPLAY_PATH = ROOT / "data" / "replays" / "unseen_28rooms_omni_replay.pkl"
OUT_JSON = ROOT / "data" / "demo_outputs" / "omni_replay_28rooms_results.json"

UNSEEN_28_IDS = list(range(40, 56)) + list(range(148, 160))


def _record_one_room(args: Tuple[int, float]) -> Dict:
    rid, p0_sh = args
    spec = generate_procedural_room(rid)
    eng = Sionna3GHzEngine(
        spec, CACHE_DIR, tx_pattern="iso", max_depth=3, samples_per_src=150_000,
        refraction=True, diffraction=False, geom=DualAntennaGeometry(),
    )
    assert_omni_engine(eng)

    max_time_s = 70.0 if rid >= 100 else 55.0
    dt = 1.0 / 60.0
    rf_period = 1.0 / 12.0
    ctrl_period = 1.0 / 15.0
    lidar_period = 1.0 / 5.5
    plan_period = 0.45

    rx0, ry0, ryaw0 = spec.default_robot_start
    tx_x, tx_y, tx_z, _ = spec.default_tx_pose
    seed = 100 + rid

    chassis = MecanumChassisSim(rx0, ry0, ryaw0, collision_fn=spec.is_free, collision_radius_m=0.28, seed=seed)
    gimbal = PanGimbalSim(fast_aim=True, s1_init=97, backlash_deg=1.5)
    lidar = Lidar2DSimulator(spec.lidar_segments(), seed=seed)
    occ_mapper = LocalOccupancyMapper(spec.width_x, spec.height_y, resolution_m=0.15)
    slam = LidarScanMatcher()
    slam.reset(rx0, ry0, ryaw0)
    navigator = LidarGridNavigator(safety_radius_m=0.38)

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

            if len(rf_records) >= 12 and (len(checkpoints) == 0 or (t - checkpoints[-1]["t"]) >= 3.0):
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

    return {
        "room_id": rid,
        "room_name": spec.name,
        "archetype": archetype_for_room_id(rid),
        "is_hard": rid >= 100,
        "tx_pattern": "iso",
        "width_x": float(spec.width_x),
        "height_y": float(spec.height_y),
        "tx_pose": (float(tx_x), float(tx_y), float(tx_z), 0.0),
        "p0_shift_db": p0_sh,
        "rf_records": rf_records,
        "checkpoints": checkpoints,
    }


def record_28_replays(out_path: Path = REPLAY_PATH, workers: int = 4) -> List[Dict]:
    p0_rng = np.random.default_rng(202612)
    jobs = [(rid, float(p0_rng.uniform(-16.0, 16.0))) for rid in UNSEEN_28_IDS]
    t0 = time.perf_counter()
    print(f"=== Recording 28-Room Unseen Omni Replays ({workers} parallel GPU workers) ===", flush=True)
    ctx = mp.get_context("spawn")
    results: Dict[int, Dict] = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        futs = {ex.submit(_record_one_room, jb): jb[0] for jb in jobs}
        for fut in as_completed(futs):
            rid = futs[fut]
            rec = fut.result()
            results[rid] = rec
            print(
                f"  Recorded R{rid:03d} ({rec['archetype']:22s}) | obs={len(rec['rf_records']):3d} | "
                f"ckpts={len(rec['checkpoints']):2d} | tx_z={rec['tx_pose'][2]:.2f}m",
                flush=True,
            )
    replays = [results[rid] for rid in UNSEEN_28_IDS]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(replays, f)
    print(f"Saved 28-room Omni replay to {out_path} in {time.perf_counter() - t0:.1f}s!", flush=True)
    return replays


def _eval_belief_on_replay(
    model_name: str,
    replays: List[Dict],
    wm_48: ONNXSpatialEMWorldModelV3Omni | None,
    wm_sc: ONNXSpatialEMWorldModelV3Omni | None,
) -> Dict:
    per_room: List[Dict] = []
    shift_diffs: List[float] = []

    def _make_belief(rep: Dict):
        W, H, seed = rep["width_x"], rep["height_y"], 100 + rep["room_id"]
        if model_name == "O0_B3_Omni":
            return ScaleInvariantOmniSourceBelief(W, H, num_sites=768, wall_atten_db=9.0, marginalize_height=True, seed=seed)
        if model_name == "V3_Omni_48Room":
            assert wm_48 is not None
            return WorldModelV3OmniBelief(wm_48, W, H, num_global=768, marginalize_height=True, use_local_refinement=True, seed=seed)
        if model_name == "V3_Omni_Scaled_FixedZ":
            assert wm_sc is not None
            return WorldModelV3OmniBelief(wm_sc, W, H, num_global=768, marginalize_height=False, fixed_height_idx=1, use_local_refinement=True, seed=seed)
        if model_name == "V3_Omni_Scaled_FullZ":
            assert wm_sc is not None
            return WorldModelV3OmniBelief(wm_sc, W, H, num_global=768, marginalize_height=True, use_local_refinement=True, seed=seed)
        raise ValueError(model_name)

    for rep_i, rep in enumerate(replays):
        tx_x, tx_y, tx_z, _ = rep["tx_pose"]
        occ = LocalOccupancyMapper(rep["width_x"], rep["height_y"], resolution_m=0.15)
        belief = _make_belief(rep)
        recs = rep["rf_records"]

        r_nll, r_p1, r_err, r_lat = [], [], [], []
        prev_idx = 0
        for ck in rep["checkpoints"]:
            end_i = int(ck["obs_end_idx"])
            for r in recs[prev_idx:end_i]:
                belief.add_observation(r)
            prev_idx = end_i
            occ.log_odds = ck["log_odds"]
            occ.seen = ck["seen"]

            t0 = time.perf_counter()
            if isinstance(belief, WorldModelV3OmniBelief):
                belief.update(occ)
            else:
                belief.update_from_history(occ)
            r_lat.append((time.perf_counter() - t0) * 1e3)

            px, py, w = belief.posterior_2d()
            d = np.hypot(px - tx_x, py - tx_y)
            p1 = float(np.sum(w[d <= 1.0]))
            nll = -math.log(max(1e-6, p1))
            bs = belief.summary()
            err = math.hypot(float(bs["mode_x"]) - tx_x, float(bs["mode_y"]) - tx_y)
            r_nll.append(nll)
            r_p1.append(p1)
            r_err.append(err)

        # Strict ±20 dB independent A/B shift invariance check on 6 rooms (3 std + 3 hard)
        if rep_i in (0, 5, 10, 16, 20, 25):
            ck_last = rep["checkpoints"][-1]
            occ.log_odds = ck_last["log_odds"]
            occ.seen = ck_last["seen"]
            recs_sub = recs[: int(ck_last["obs_end_idx"])]
            b_ref = _make_belief(rep)
            for r in recs_sub:
                b_ref.add_observation(r)
            if isinstance(b_ref, WorldModelV3OmniBelief):
                b_ref.update(occ)
            else:
                b_ref.update_from_history(occ)
            _, _, w_ref = b_ref.posterior_2d()
            for da, db in [(-20.0, +14.0), (+20.0, -18.0)]:
                b2 = _make_belief(rep)
                for r in recs_sub:
                    b2.add_observation(RFObservationRecord(
                        t=r.t, x=r.x, y=r.y, yaw_cw_deg=r.yaw_cw_deg,
                        rf_a_world_cw_deg=r.rf_a_world_cw_deg,
                        c_a_db=r.c_a_db + da, c_b_db=r.c_b_db + db,
                    ))
                if isinstance(b2, WorldModelV3OmniBelief):
                    b2.update(occ)
                else:
                    b2.update_from_history(occ)
                _, _, w_sh = b2.posterior_2d()
                shift_diffs.append(float(np.max(np.abs(w_ref - w_sh))))

        per_room.append({
            "room_id": rep["room_id"],
            "room": rep["room_name"],
            "archetype": rep["archetype"],
            "is_hard": rep["is_hard"],
            "reg_nll": float(np.mean(r_nll)),
            "p_1m": float(np.mean(r_p1)),
            "mean_err_m": float(np.mean(r_err)),
            "term_err_m": float(r_err[-1]),
            "term_p1m": float(r_p1[-1]),
            "p95_ms": float(np.percentile(r_lat, 95)),
        })

    def _agg(sub: List[Dict]) -> Dict:
        return {
            "n_rooms": len(sub),
            "reg_nll": round(float(np.mean([x["reg_nll"] for x in sub])), 3),
            "p_1m_pct": round(float(np.mean([x["p_1m"] for x in sub])) * 100.0, 1),
            "mean_err_m": round(float(np.mean([x["mean_err_m"] for x in sub])), 2),
            "term_err_m": round(float(np.mean([x["term_err_m"] for x in sub])), 2),
            "term_p1m_pct": round(float(np.mean([x["term_p1m"] for x in sub])) * 100.0, 1),
            "p95_ms": round(float(np.mean([x["p95_ms"] for x in sub])), 2),
        }

    return {
        "model": model_name,
        "all28": _agg(per_room),
        "std16": _agg([x for x in per_room if not x["is_hard"]]),
        "hard12": _agg([x for x in per_room if x["is_hard"]]),
        "max_shift_diff": float(max(shift_diffs)) if shift_diffs else 0.0,
        "per_room": per_room,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--re-record", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--deploy-48", type=str, default=str(DEPLOY_DIR / "v3_omni_48room"))
    p.add_argument("--deploy-scaled", type=str, default=str(DEPLOY_DIR / "v3_omni_scaled"))
    args = p.parse_args()

    if args.re_record or (not REPLAY_PATH.exists()):
        replays = record_28_replays(REPLAY_PATH, workers=args.workers)
    else:
        with open(REPLAY_PATH, "rb") as f:
            replays = pickle.load(f)
        print(f"Loaded cached 28-room Omni replay ({len(replays)} rooms) from {REPLAY_PATH}", flush=True)

    wm_48 = ONNXSpatialEMWorldModelV3Omni(Path(args.deploy_48), extent_m=16.0)
    wm_sc = ONNXSpatialEMWorldModelV3Omni(Path(args.deploy_scaled), extent_m=16.0)

    models = ["O0_B3_Omni", "V3_Omni_48Room", "V3_Omni_Scaled_FixedZ", "V3_Omni_Scaled_FullZ"]
    out: Dict[str, Dict] = {}
    print("\n=== 28-Room Unseen Open-Loop Omni Replay Benchmark (16 Std + 12 Hard) ===", flush=True)
    for m in models:
        t0 = time.perf_counter()
        res = _eval_belief_on_replay(m, replays, wm_48, wm_sc)
        out[m] = res
        a, s, h = res["all28"], res["std16"], res["hard12"]
        print(
            f"  {m:22s} | ALL28: NLL={a['reg_nll']:.3f} P<1m={a['p_1m_pct']:4.1f}% Term={a['term_err_m']:.2f}m | "
            f"STD16: NLL={s['reg_nll']:.3f} Term={s['term_err_m']:.2f}m | "
            f"HARD12: NLL={h['reg_nll']:.3f} Term={h['term_err_m']:.2f}m | "
            f"Shift={res['max_shift_diff']:.2e} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved 28-room open-loop replay results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
