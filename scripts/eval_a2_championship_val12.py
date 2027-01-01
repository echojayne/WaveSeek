"""Exact 4-Draw Val-12 Championship: V3-Omni-Tuned-A2 (EMA 0.995, step 5100 S3-T) vs Tuned-A.

Strictly Val-12 ONLY (48 eps: 24 Std + 24 Hard, exact 4-draw p0_shifts matching benchmark 1:1).
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing as mp
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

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
DEPLOY_A = str(ROOT / "deployment" / "v3_omni_tuned_a")
DEPLOY_A2 = str(ROOT / "deployment" / "v3_omni_tuned_a2")

# (deploy_dir, scales, likelihood_temp)
CONFIGS: Dict[str, Tuple[str, List[float], float]] = {
    "A2_s100_T46": (DEPLOY_A2, [1.00]*4, 4.6),
    "A2_s100_T50": (DEPLOY_A2, [1.00]*4, 5.0),
    "A2_s108_T46": (DEPLOY_A2, [1.08]*4, 4.6),
    "TA_s100_T50": (DEPLOY_A,  [1.00]*4, 5.0),
}


def _worker_traces(rid: int) -> Tuple[int, Dict[str, List[Dict]]]:
    spec = generate_procedural_room(rid)
    is_hard = rid >= 100
    eps = sample_diverse_episodes(
        spec, n_episodes=4, seed=500_000 + rid * 31,
        min_sep_m=5.5 if is_hard else 4.5,
        min_geodesic_m=8.5 if is_hard else 5.5,
        prefer_deep_nlos=True,
    )
    p0_rng = np.random.default_rng(700_000 + rid * 19)
    p0_shifts = [float(p0_rng.uniform(-16.0, 16.0)) for _ in range(4)]
    eng = Sionna3GHzEngine(
        spec, ev.CACHE_DIR, tx_pose=tuple(eps[0]["tx_pose"]), tx_pattern="iso",
        frequency_hz=3.0e9, max_depth=3, samples_per_src=150_000,
    )
    wms = {
        c: ONNXSpatialEMWorldModelV3Omni(Path(dd), frequency_hz=3.0e9, mode_sigma_scales_override=sc)
        for c, (dd, sc, _) in CONFIGS.items()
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

        for cname, (_, _, lik_temp) in CONFIGS.items():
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


def _worker_cl(args_tup: Tuple[int, List[Tuple[str, str, List[float], float, List[float], float, int]]]) -> Tuple[int, List[Dict]]:
    rid, specs_cl = args_tup
    spec = generate_procedural_room(rid)
    is_hard = rid >= 100
    eps = sample_diverse_episodes(
        spec, n_episodes=4, seed=500_000 + rid * 31,
        min_sep_m=5.5 if is_hard else 4.5,
        min_geodesic_m=8.5 if is_hard else 5.5,
        prefer_deep_nlos=True,
    )
    p0_rng = np.random.default_rng(700_000 + rid * 19)
    p0_shifts = [float(p0_rng.uniform(-16.0, 16.0)) for _ in range(4)]
    eng = Sionna3GHzEngine(
        spec, ev.CACHE_DIR, tx_pose=tuple(eps[0]["tx_pose"]), tx_pattern="iso",
        frequency_hz=3.0e9, max_depth=3, samples_per_src=150_000,
    )
    out: List[Dict] = []
    for cname, dd, sc, lik_temp, beta, tau, k_persist in specs_cl:
        wm = ONNXSpatialEMWorldModelV3Omni(Path(dd), frequency_hz=3.0e9, mode_sigma_scales_override=sc)
        orig_get_wm, orig_belief_cls, orig_cal = ev.get_world_model, ev.WorldModelV3OmniBelief, ev.build_calibrated_stop
        ev.get_world_model = lambda method, freq_hz, _w=wm: _w

        class _PatchBelief(orig_belief_cls):
            def __init__(self, wmod, wx, wy, **kw):
                kw["likelihood_temp"] = lik_temp
                super().__init__(wmod, wx, wy, **kw)

        ev.WorldModelV3OmniBelief = _PatchBelief
        ev.build_calibrated_stop = lambda m, _b=tuple(beta), _t=tau, _k=k_persist: CalibratedBayesStopController(
            beta=_b, tau=_t, k_persist=_k, min_travel_m=1.5, min_views=2
        )
        for ep in eps:
            ei = int(ep["ep_idx"])
            gf, gr = ev.compute_tx_geodesic_field(spec, ep["tx_pose"][0], ep["tx_pose"][1])
            seed = int(zlib.crc32(f"R{rid:03d}::{ei}".encode("utf-8")) & 0xFFFFF)
            r = ev.run_single_episode(
                "V3_Omni", eng, spec, gf, gr, tuple(ep["robot_start"]), tuple(ep["tx_pose"]),
                p0_shifts[ei], 3.0e9,
                {"suite": "val12_a2_champ", "cluster_id": f"R{rid:03d}", "archetype": "hard" if is_hard else "std",
                 "ep_idx": ei, "difficulty": "hard" if is_hard else "std", "n_walls_los": ep["n_walls_crossed"]},
                seed=seed,
            )
            r["method"] = cname
            out.append(r)
        ev.get_world_model, ev.WorldModelV3OmniBelief, ev.build_calibrated_stop = orig_get_wm, orig_belief_cls, orig_cal
    return rid, out


def main() -> None:
    t0 = time.perf_counter()
    print(f"[EXACT 4-DRAW VAL-12 CHAMPIONSHIP] {list(CONFIGS.keys())} x 48 eps...", flush=True)
    by_cfg: Dict[str, List[Dict]] = {c: [] for c in CONFIGS}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=6, mp_context=ctx) as ex:
        futs = {ex.submit(_worker_traces, rid): rid for rid in VAL_12_IDS}
        for i, fut in enumerate(as_completed(futs), 1):
            rid, d = fut.result()
            for c, rows in d.items():
                by_cfg[c].extend(rows)
            if i % 4 == 0 or i == 12:
                print(f"  [Traces {i:2d}/12] elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    summary = {}
    print("\n================ EXACT 4-DRAW VAL-12 CHAMPIONSHIP LORO ================")
    for c in CONFIGS:
        trs = by_cfg[c]
        r_all = 100.0 * sum(e["ever_reached"] for e in trs) / len(trs)
        r_std = 100.0 * sum(e["ever_reached"] for e in trs if not e["is_hard"]) / 24.0
        r_hard = 100.0 * sum(e["ever_reached"] for e in trs if e["is_hard"]) / 24.0
        coll = sum(1 for e in trs if e["collisions"] > 0)
        cp = cal.fit_loro_calibrator(trs, use_extra_feats=False)
        cf = cal.fit_loro_calibrator(trs, use_extra_feats=True)
        op = cf["best_op_fs_le_5pct"] or {}
        summary[c] = {
            "deploy_dir": CONFIGS[c][0], "scales": CONFIGS[c][1], "temp": CONFIGS[c][2],
            "n_val_eps": len(trs),
            "stop_disabled_ever_reach_all_pct": round(r_all, 2),
            "stop_disabled_ever_reach_std_pct": round(r_std, 2),
            "stop_disabled_ever_reach_hard_pct": round(r_hard, 2),
            "collisions": coll, "cal_p_only": cp, "cal_full": cf,
        }
        print(
            f"{c:12s} | ReachAll={r_all:5.1f}% (Std={r_std:5.1f}% Hard={r_hard:5.1f}%) Coll={coll} | "
            f"LORO NLL={cf['loro_nll']:.3f} SR@FS<=5%={op.get('val_loro_sr',0):5.1f}% "
            f"(FS={op.get('val_loro_fs_cnt',0)}/48, tau={op.get('tau',0):.2f}, k={op.get('k_persist',0)}, T={op.get('val_loro_mean_t_s',0):.1f}s)",
            flush=True,
        )

    specs_cl = []
    for c in CONFIGS:
        op = summary[c]["cal_full"]["best_op_fs_le_5pct"]
        specs_cl.append((c, CONFIGS[c][0], CONFIGS[c][1], CONFIGS[c][2], summary[c]["cal_full"]["beta"], float(op["tau"]), int(op["k_persist"])))

    t1 = time.perf_counter()
    print(f"\n[EXACT 4-DRAW VAL-12 CHAMPIONSHIP] Step 2: TRUE CLOSED-LOOP x 48 eps...", flush=True)
    cl_rows: List[Dict] = []
    with ProcessPoolExecutor(max_workers=6, mp_context=ctx) as ex:
        futs = {ex.submit(_worker_cl, (rid, specs_cl)): rid for rid in VAL_12_IDS}
        for i, fut in enumerate(as_completed(futs), 1):
            rid, rs = fut.result()
            cl_rows.extend(rs)
            if i % 4 == 0 or i == 12:
                print(f"  [ClosedLoop {i:2d}/12] elapsed={time.perf_counter()-t1:.1f}s", flush=True)

    ev.print_suite_summary(cl_rows, "EXACT 4-DRAW VAL-12 CHAMPIONSHIP ALL (48 eps)")
    ev.print_suite_summary([r for r in cl_rows if r["difficulty"] == "std"], "EXACT 4-DRAW VAL-12 CHAMPIONSHIP STD (24 eps)")
    ev.print_suite_summary([r for r in cl_rows if r["difficulty"] == "hard"], "EXACT 4-DRAW VAL-12 CHAMPIONSHIP HARD (24 eps)")

    out_p = ev.RESULTS_DIR / "val12_a2_championship.json"
    out_p.write_text(json.dumps({"summary": summary, "closed_loop_rows": cl_rows}, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p} (total={time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
