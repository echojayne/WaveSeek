"""Fast 4-config scientific diagnostic on Val-12 isolating LOS-logdet ratio vs posterior temperature on TunedA."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.calibrate_stopping_val as cal
import scripts.eval_ieee_cl_benchmark as ev
import scripts.eval_v3_candidate_val12 as cand

DEPLOY = str(ROOT / "deployment" / "v3_omni_tuned_a")
CONFIGS: Dict[str, Tuple[List[float], float]] = {
    "A1_Eq62_T25": ([1.55, 1.05, 1.00, 1.00], 2.5),
    "A2_Eq90_T25": ([2.25, 1.52, 1.40, 1.40], 2.5),
    "A3_Eq75_T30": ([1.88, 1.27, 1.17, 1.17], 3.0),
    "A4_Raw_T50":  ([1.00, 1.00, 1.00, 1.00], 5.0),
}


def _worker_traces_multi(rid: int) -> Tuple[int, Dict[str, List[Dict]]]:
    import math, zlib
    from collections import deque
    import numpy as np
    from control.active_rf_lidar_tracker import LidarGridNavigator, RFObservationRecord, clamp_gimbal_window
    from control.invariant_likelihood import posterior_hit_metrics
    from control.omni_safety_filter import OmniSafetyConfig
    from control.world_model_planner_v3_omni import ONNXSpatialEMWorldModelV3Omni, WorldModelV3OmniBelief
    from sim.gimbal_mecanum import MecanumChassisSim, PanGimbalSim, wrap_deg
    from sim.lidar_sim import Lidar2DSimulator, LocalOccupancyMapper
    from sim.lidar_slam import LidarScanMatcher
    from sim.procedural_rooms import generate_procedural_room, sample_diverse_episodes
    from sim.propagation_sionna import Sionna3GHzEngine
    from sim.receiver_b210 import B210PSDReceiver, B210ReceiverConfig, ScaleInvariantRFNormalizer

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
    wms = {
        cname: ONNXSpatialEMWorldModelV3Omni(Path(DEPLOY), frequency_hz=3.0e9, mode_sigma_scales_override=sc)
        for cname, (sc, _) in CONFIGS.items()
    }
    res: Dict[str, List[Dict]] = {c: [] for c in CONFIGS}
    dt, rf_period, ctrl_period, lidar_period, plan_period, max_time_s = 1.0 / 60.0, 1.0 / 12.0, 1.0 / 15.0, 1.0 / 5.5, 0.45, 65.0

    for ep in eps:
        ep_i = int(ep["ep_idx"])
        tx_x, tx_y, tx_z, tx_yaw = tuple(ep["tx_pose"])
        rx0, ry0, ryaw0 = tuple(ep["robot_start"])
        eng.set_tx_pose(tx_x, tx_y, tx_z, tx_yaw)
        geo_field, geo_res = ev.compute_tx_geodesic_field(spec, tx_x, tx_y)
        seed = int(zlib.crc32(f"R{rid:03d}::{ep_i}".encode("utf-8")) & 0xFFFFF)

        for cname, (_, lik_temp) in CONFIGS.items():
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

            belief_v3 = WorldModelV3OmniBelief(wms[cname], spec.width_x, spec.height_y, num_global=768, likelihood_temp=lik_temp, seed=seed)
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

            res[cname].append({
                "room_id": rid, "is_hard": is_hard, "ep_idx": ep_i, "method": cname,
                "collisions": collisions, "ever_reached": any(tk["hit"] == 1 for tk in ticks), "ticks": ticks,
            })
    return rid, res


def main() -> None:
    t0 = time.perf_counter()
    print(f"[DIAG TUNED_A VAL-12] 4 configs x 48 eps = 192 stop-disabled traces...", flush=True)
    by_cfg: Dict[str, List[Dict]] = {c: [] for c in CONFIGS}
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_worker_traces_multi, rid): rid for rid in cand.VAL_12_IDS}
        for i, fut in enumerate(as_completed(futs), 1):
            rid, d = fut.result()
            for c, rows in d.items():
                by_cfg[c].extend(rows)
            print(f"  [{i:2d}/12] Val R{rid:03d} done (elapsed={time.perf_counter()-t0:.1f}s)", flush=True)

    summary = {}
    print("\n================ TUNED_A VAL-12 DIAGNOSTIC (STOP-DISABLED + LORO) ================")
    for c in CONFIGS:
        trs = by_cfg[c]
        r_all = 100.0 * sum(e["ever_reached"] for e in trs) / len(trs)
        r_std = 100.0 * sum(e["ever_reached"] for e in trs if not e["is_hard"]) / 24.0
        r_hard = 100.0 * sum(e["ever_reached"] for e in trs if e["is_hard"]) / 24.0
        coll = sum(1 for e in trs if e["collisions"] > 0)
        cf = cal.fit_loro_calibrator(trs, use_extra_feats=True)
        op = cf["best_op_fs_le_5pct"] or {}
        summary[c] = {"scales": CONFIGS[c][0], "temp": CONFIGS[c][1], "reach_all": r_all, "reach_std": r_std, "reach_hard": r_hard, "coll": coll, "cal_full": cf}
        print(
            f"{c:13s} | ReachAll={r_all:5.1f}% (Std={r_std:5.1f}% Hard={r_hard:5.1f}%) Coll={coll} | "
            f"LORO NLL={cf['loro_nll']:.3f} SR@FS<=5%={op.get('val_loro_sr',0):5.1f}% (FS={op.get('val_loro_fs_cnt',0)}/48, tau={op.get('tau',0):.2f}, k={op.get('k_persist',0)}, T={op.get('val_loro_mean_t_s',0):.1f}s)"
        )
    out_p = ev.RESULTS_DIR / "val12_diag_tuned_a.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p} (total={time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
