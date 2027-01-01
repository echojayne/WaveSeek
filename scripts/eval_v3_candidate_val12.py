"""Strict Val-12 Only Candidate Gate: Stop-Disabled LORO Calibration + True Closed-Loop Verification.

Evaluates a V3-Omni candidate checkpoint EXCLUSIVELY on the 12 validation rooms (48 eps: 24 Std + 24 Hard),
fits its own Val-12 LORO stopping calibrator (`FalseStop <= 4.5%` empirical cap), and immediately verifies
true closed-loop performance with that calibrator. NEVER touches test or external ICASSP-2025 buildings!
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
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from control.active_rf_lidar_tracker import LidarGridNavigator, RFObservationRecord, clamp_gimbal_window
from control.invariant_likelihood import posterior_hit_metrics
from control.omni_safety_filter import OmniSafetyConfig
from control.terminal_bayes_controller import CalibratedBayesStopController
from control.world_model_planner_v3_omni import ONNXSpatialEMWorldModelV3Omni, WorldModelV3OmniBelief
import scripts.calibrate_stopping_val as cal
import scripts.eval_ieee_cl_benchmark as ev
from sim.gimbal_mecanum import MecanumChassisSim, PanGimbalSim, wrap_deg
from sim.lidar_sim import Lidar2DSimulator, LocalOccupancyMapper
from sim.lidar_slam import LidarScanMatcher
from sim.procedural_rooms import generate_procedural_room, sample_diverse_episodes
from sim.propagation_sionna import Sionna3GHzEngine
from sim.receiver_b210 import B210PSDReceiver, B210ReceiverConfig, ScaleInvariantRFNormalizer

VAL_12_IDS = list(range(34, 40)) + list(range(142, 148))


def _worker_traces(args_tup: Tuple[int, str, Optional[float], float]) -> Tuple[int, List[Dict]]:
    rid, deploy_dir, scale_override, lik_temp = args_tup
    spec = generate_procedural_room(rid)
    is_hard = rid >= 100
    eps = sample_diverse_episodes(
        spec, n_episodes=4, seed=500_000 + rid * 31,
        min_sep_m=5.5 if is_hard else 4.5,
        min_geodesic_m=8.5 if is_hard else 5.5,
        prefer_deep_nlos=True,
    )
    p0_shifts = [float(np.random.default_rng(700_000 + rid * 19).uniform(-16.0, 16.0)) for _ in range(4)]
    eng = Sionna3GHzEngine(
        spec, ev.CACHE_DIR, tx_pose=tuple(eps[0]["tx_pose"]), tx_pattern="iso",
        frequency_hz=3.0e9, max_depth=3, samples_per_src=150_000,
    )
    sc_list = [scale_override] * 4 if scale_override is not None else None
    wm = ONNXSpatialEMWorldModelV3Omni(Path(deploy_dir), frequency_hz=3.0e9, mode_sigma_scales_override=sc_list)

    ep_traces: List[Dict] = []
    dt, rf_period, ctrl_period, lidar_period, plan_period, max_time_s = 1.0 / 60.0, 1.0 / 12.0, 1.0 / 15.0, 1.0 / 5.5, 0.45, 65.0
    for ep in eps:
        ep_i = int(ep["ep_idx"])
        tx_x, tx_y, tx_z, tx_yaw = tuple(ep["tx_pose"])
        rx0, ry0, ryaw0 = tuple(ep["robot_start"])
        eng.set_tx_pose(tx_x, tx_y, tx_z, tx_yaw)
        geo_field, geo_res = ev.compute_tx_geodesic_field(spec, tx_x, tx_y)
        seed = int(zlib.crc32(f"R{rid:03d}::{ep_i}".encode("utf-8")) & 0xFFFFF)

        chassis = MecanumChassisSim(rx0, ry0, ryaw0, collision_fn=spec.is_free, collision_radius_m=0.28, seed=seed)
        gimbal = PanGimbalSim(fast_aim=True, s1_init=97, backlash_deg=1.5)
        lidar = Lidar2DSimulator(spec.lidar_segments(), seed=seed)
        occ_mapper = LocalOccupancyMapper(spec.width_x, spec.height_y, resolution_m=0.15)
        slam = LidarScanMatcher()
        slam.reset(rx0, ry0, ryaw0)
        navigator = LidarGridNavigator(
            safety_radius_m=0.38,
            safety_cfg=OmniSafetyConfig(safety_margin_m=0.115, hard_capsule_margin_m=0.085),
        )
        receiver = B210PSDReceiver(cfg=B210ReceiverConfig(center_freq_hz=3.0e9), seed=seed)
        receiver.reset_episode_randomization(randomize=False)
        receiver.ep_p0_db += p0_shifts[ep_i]
        normalizer = ScaleInvariantRFNormalizer(window=48)
        sf16 = np.linspace(receiver.freqs_offset_hz[receiver.sig_mask][0], receiver.freqs_offset_hz[receiver.sig_mask][-1], 16)

        belief_v3 = WorldModelV3OmniBelief(wm, spec.width_x, spec.height_y, num_global=768, likelihood_temp=lik_temp, seed=seed)
        sweep_dir = +1
        sweep_c, sweep_h = clamp_gimbal_window(0.0, 110.0)
        gimbal.set_target_body_deg(sweep_c - sweep_h)
        cp = eng.cache_paths_at_pose(rx0, ry0)
        last_rt = (rx0, ry0)
        lr, _ = lidar.scan(rx0, ry0, ryaw0)
        ex, ey, eyaw = slam.update(occ_mapper, lr, lidar.angles_body_cw_deg, rx0, ry0, ryaw0)
        lsp = (ex, ey, eyaw)
        cur_p, goal, mode = [(ex, ey)], (ex, ey), (ex, ey)
        mode_hist: deque = deque(maxlen=4)
        view_anchors: List[Tuple[float, float]] = []
        cmd_hist: deque = deque([(0.0, gimbal.commanded_body_deg, eyaw)])

        nrf = nc = nl = npl = 0.0
        vx = vy = 0.0
        rf_count = collisions = 0
        ticks: List[Dict] = []
        for _ in range(int(max_time_s / dt)):
            vx, vy, _, _ = chassis.step(dt)
            gimbal.step(dt)
            st = chassis.state
            t = st.t
            if st.collided:
                collisions += 1
            ex, ey, eyaw = slam.predict_from_odom(st.odom_x, st.odom_y, st.odom_yaw_cw_deg)
            if math.hypot(st.x - last_rt[0], st.y - last_rt[1]) >= 0.07:
                cp = eng.cache_paths_at_pose(st.x, st.y)
                last_rt = (st.x, st.y)
            if t >= nl:
                nl += lidar_period
                lr, _ = lidar.scan(st.x, st.y, st.yaw_cw_deg)
                ex, ey, eyaw = slam.update(occ_mapper, lr, lidar.angles_body_cw_deg, st.odom_x, st.odom_y, st.odom_yaw_cw_deg)
                lsp = (ex, ey, eyaw)
            if t >= nrf:
                nrf += rf_period
                rf_count += 1
                pw = wrap_deg(gimbal.physical_body_deg() + st.yaw_cw_deg)
                ha, hb = eng.eval_gimbal_from_cache(cp, st.x, st.y, pw, sf16)
                nf = normalizer.update(receiver.synthesize_psd_frame(ha, hb, subcarrier_offsets_hz=sf16))
                cmd_hist.append((t, gimbal.commanded_body_deg, eyaw))
                te = t - gimbal.lag_s
                while len(cmd_hist) >= 2 and cmd_hist[1][0] <= te:
                    cmd_hist.popleft()
                if len(cmd_hist) >= 2:
                    a = (te - cmd_hist[0][0]) / max(1e-6, cmd_hist[1][0] - cmd_hist[0][0])
                    ob = cmd_hist[0][1] + a * wrap_deg(cmd_hist[1][1] - cmd_hist[0][1])
                    oy = cmd_hist[0][2] + a * wrap_deg(cmd_hist[1][2] - cmd_hist[0][2])
                else:
                    ob, oy = cmd_hist[0][1], cmd_hist[0][2]
                belief_v3.add_observation(RFObservationRecord(
                    t=t, x=ex, y=ey, yaw_cw_deg=eyaw, rf_a_world_cw_deg=wrap_deg(ob + oy),
                    c_a_db=float(nf["c_a_db"]), c_b_db=float(nf["c_b_db"]),
                ))
                lo, hi = max(-122.0, sweep_c - sweep_h), min(142.0, sweep_c + sweep_h)
                if sweep_dir > 0:
                    if gimbal.commanded_body_deg >= hi - 2.5:
                        sweep_dir = -1
                        gimbal.set_target_body_deg(lo)
                    else:
                        gimbal.set_target_body_deg(hi)
                else:
                    if gimbal.commanded_body_deg <= lo + 2.5:
                        sweep_dir = +1
                        gimbal.set_target_body_deg(hi)
                    else:
                        gimbal.set_target_body_deg(lo)
            if t >= npl:
                npl += plan_period
                if not view_anchors or min(math.hypot(ex - ax, ey - ay) for ax, ay in view_anchors) >= 0.22:
                    view_anchors.append((ex, ey))
                n_near_v = sum(1 for ax, ay in view_anchors if math.hypot(ax - ex, ay - ey) <= 1.8)
                belief_v3.update(occ_mapper, terminal_mode=(math.hypot(ex - mode[0], ey - mode[1]) < 1.2))
                goal, sweep_c, sweep_h, _ = belief_v3.plan_active_waypoint_and_gimbal(ex, ey, eyaw, occ_mapper)
                bs = belief_v3.summary()
                px, py, w = belief_v3.posterior_2d()
                mode = (float(bs["mode_x"]), float(bs["mode_y"]))
                mode_hist.append(mode)
                mode_drift = float(max(math.hypot(mode[0] - mx, mode[1] - my) for mx, my in mode_hist)) if len(mode_hist) >= 2 else 2.0
                pm = posterior_hit_metrics(px, py, w, (ex, ey), goal_radius_m=1.0, precision_radius_m=0.5)
                d_mode = math.hypot(ex - mode[0], ey - mode[1])
                d_geo = ev.query_geodesic_dist(geo_field, geo_res, st.x, st.y, tx_x, tx_y)
                if t >= 2.0:
                    ticks.append({
                        "t": round(t, 2), "rf": rf_count, "d_wheel": round(st.wheel_dist_m, 2),
                        "d_geo": round(d_geo, 3), "hit": int(d_geo <= 1.0),
                        "p_hit": round(float(pm["p_hit"]), 4), "p_05": round(float(pm["p_05"]), 4),
                        "r90": round(float(pm["r90_m"]), 3), "exp_d": round(float(pm["expected_dist_m"]), 3),
                        "d_mode": round(d_mode, 3), "std_pos": round(float(bs["std_pos_m"]), 3),
                        "n_views": int(n_near_v), "drift": round(mode_drift, 3),
                    })
                cur_p = navigator.plan_path(occ_mapper, (ex, ey), goal)
            if t >= nc:
                nc += ctrl_period
                if t < 2.0:
                    chassis.stop(t)
                else:
                    bc = -math.degrees(math.atan2(goal[1] - ey, goal[0] - ex))
                    dg = math.hypot(ex - goal[0], ey - goal[1])
                    sp = 0.16 if dg < 0.7 else (0.26 if dg < 1.3 else 0.44)
                    c_vx, c_vy, c_vz, _ = navigator.compute_safe_mecanum_cmd(
                        ex, ey, eyaw, cur_p, lr, lidar.angles_body_cw_deg, bc, sp, (0.0, 0.0), vx, vy, lsp
                    )
                    chassis.set_command(c_vx, c_vy, c_vz, t)

        ep_traces.append({
            "room_id": rid, "is_hard": is_hard, "ep_idx": ep_i, "method": "V3_Omni",
            "collisions": collisions, "ever_reached": any(tk["hit"] == 1 for tk in ticks), "ticks": ticks,
        })
    return rid, ep_traces


def _worker_closed_loop(args_tup: Tuple[int, str, Optional[float], float, List[float], float, int]) -> Tuple[int, List[Dict]]:
    rid, deploy_dir, scale_override, lik_temp, beta, tau, k_persist = args_tup
    spec = generate_procedural_room(rid)
    is_hard = rid >= 100
    eps = sample_diverse_episodes(
        spec, n_episodes=4, seed=500_000 + rid * 31,
        min_sep_m=5.5 if is_hard else 4.5,
        min_geodesic_m=8.5 if is_hard else 5.5,
        prefer_deep_nlos=True,
    )
    p0_shifts = [float(np.random.default_rng(700_000 + rid * 19).uniform(-16.0, 16.0)) for _ in range(4)]
    eng = Sionna3GHzEngine(
        spec, ev.CACHE_DIR, tx_pose=tuple(eps[0]["tx_pose"]), tx_pattern="iso",
        frequency_hz=3.0e9, max_depth=3, samples_per_src=150_000,
    )
    sc_list = [scale_override] * 4 if scale_override is not None else None
    wm = ONNXSpatialEMWorldModelV3Omni(Path(deploy_dir), frequency_hz=3.0e9, mode_sigma_scales_override=sc_list)

    orig_get_wm = ev.get_world_model
    orig_belief_cls = ev.WorldModelV3OmniBelief
    orig_cal = ev.build_calibrated_stop

    ev.get_world_model = lambda method, freq_hz: wm

    class _PatchBelief(orig_belief_cls):
        def __init__(self, wmod, wx, wy, **kw):
            kw["likelihood_temp"] = lik_temp
            super().__init__(wmod, wx, wy, **kw)

    ev.WorldModelV3OmniBelief = _PatchBelief
    ev.build_calibrated_stop = lambda m: CalibratedBayesStopController(
        beta=tuple(beta), tau=tau, k_persist=k_persist, min_travel_m=1.5, min_views=2
    )

    out: List[Dict] = []
    for ep in eps:
        ei = int(ep["ep_idx"])
        gf, gr = ev.compute_tx_geodesic_field(spec, ep["tx_pose"][0], ep["tx_pose"][1])
        seed = int(zlib.crc32(f"R{rid:03d}::{ei}".encode("utf-8")) & 0xFFFFF)
        r = ev.run_single_episode(
            "V3_Omni", eng, spec, gf, gr, tuple(ep["robot_start"]), tuple(ep["tx_pose"]),
            p0_shifts[ei], 3.0e9,
            {"suite": "val12_cand", "cluster_id": f"R{rid:03d}", "archetype": "hard" if is_hard else "std",
             "ep_idx": ei, "difficulty": "hard" if is_hard else "std", "n_walls_los": ep["n_walls_crossed"]},
            seed=seed,
        )
        out.append(r)

    ev.get_world_model = orig_get_wm
    ev.WorldModelV3OmniBelief = orig_belief_cls
    ev.build_calibrated_stop = orig_cal
    return rid, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deploy-dir", type=str, required=True)
    ap.add_argument("--name", type=str, required=True)
    ap.add_argument("--scale", type=float, default=None, help="Optional uniform mode_sigma_scales override")
    ap.add_argument("--temp", type=float, default=2.5, help="Planner likelihood_temp")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"=== [VAL-12 CANDIDATE GATE: {args.name}] deploy={args.deploy_dir}, scale={args.scale}, T={args.temp} ===", flush=True)

    # Step 1: Stop-disabled traces + Val-12 LORO stopping calibration
    traces: List[Dict] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = {ex.submit(_worker_traces, (rid, args.deploy_dir, args.scale, args.temp)): rid for rid in VAL_12_IDS}
        for i, fut in enumerate(as_completed(futs), 1):
            rid, ts = fut.result()
            traces.extend(ts)
            if i % 4 == 0 or i == 12:
                print(f"  [Traces {i}/12] elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    ever_all = 100.0 * sum(e["ever_reached"] for e in traces) / len(traces)
    ever_std = 100.0 * sum(e["ever_reached"] for e in traces if not e["is_hard"]) / 24.0
    ever_hard = 100.0 * sum(e["ever_reached"] for e in traces if e["is_hard"]) / 24.0
    cal_p = cal.fit_loro_calibrator(traces, use_extra_feats=False)
    cal_full = cal.fit_loro_calibrator(traces, use_extra_feats=True)
    op = cal_full["best_op_fs_le_5pct"]
    print(
        f"\n[Step 1 Stop-Disabled Val-12] ReachAll={ever_all:.1f}% (Std={ever_std:.1f}%, Hard={ever_hard:.1f}%) | "
        f"LORO NLL={cal_full['loro_nll']:.3f} Brier={cal_full['loro_brier']:.4f} | "
        f"LORO SR@FS<=5%={op['val_loro_sr']:.1f}% (FS={op['val_loro_fs_cnt']}/48, tau={op['tau']:.2f}, k={op['k_persist']}, T={op['val_loro_mean_t_s']:.1f}s)",
        flush=True,
    )

    # Step 2: TRUE Closed-Loop Val-12 verification with that exact LORO calibrator!
    t1 = time.perf_counter()
    cl_rows: List[Dict] = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = {
            ex.submit(
                _worker_closed_loop,
                (rid, args.deploy_dir, args.scale, args.temp, cal_full["beta"], float(op["tau"]), int(op["k_persist"])),
            ): rid
            for rid in VAL_12_IDS
        }
        for i, fut in enumerate(as_completed(futs), 1):
            rid, rs = fut.result()
            cl_rows.extend(rs)
            if i % 4 == 0 or i == 12:
                print(f"  [ClosedLoop {i}/12] elapsed={time.perf_counter()-t1:.1f}s", flush=True)

    for r in cl_rows:
        r["method"] = args.name
    ev.print_suite_summary(cl_rows, f"VAL-12 CLOSED-LOOP ALL ({args.name})")
    ev.print_suite_summary([r for r in cl_rows if r["difficulty"] == "std"], f"VAL-12 CLOSED-LOOP STD ({args.name})")
    ev.print_suite_summary([r for r in cl_rows if r["difficulty"] == "hard"], f"VAL-12 CLOSED-LOOP HARD ({args.name})")

    out_p = ev.RESULTS_DIR / f"val12_cand_{args.name}.json"
    out_p.write_text(json.dumps({
        "name": args.name,
        "deploy_dir": args.deploy_dir,
        "scale_override": args.scale,
        "likelihood_temp": args.temp,
        "stop_disabled": {
            "n_val_eps": len(traces),
            "stop_disabled_ever_reach_all_pct": round(ever_all, 2),
            "stop_disabled_ever_reach_std_pct": round(ever_std, 2),
            "stop_disabled_ever_reach_hard_pct": round(ever_hard, 2),
            "collisions": sum(1 for e in traces if e["collisions"] > 0),
            "cal_p_only": cal_p,
            "cal_full": cal_full,
        },
        "closed_loop_rows": cl_rows,
    }, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p} (total elapsed={time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
