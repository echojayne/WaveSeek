"""Val-12 Stop-Disabled + 12-Fold LORO Sweep for Reliability-Weighted Composite Likelihood (Configs A-D).

Strictly Val-12 ONLY (`R34..39` + `R142..147`, 48 eps, exact `calibrate_stopping_val.py` 4-draw p0_shifts).
Zero test-set access! Compares:
  - Ref_TD   : v3_omni_tuned_d (s=1.00), old concatenated wb, T=2.5
  - OLD_CfgC : v3_omni_scaled  (s=0.95), per-KF gate (tau=2.2), lam=1.0, T=2.5  [isolates belief fix on OLD]
  - Cfg_A    : v3_omni_tuned_d (s=1.00), per-KF gate (tau=2.2), lam=0.0, T=2.5  [isolates Bug A]
  - Cfg_B    : v3_omni_tuned_d (s=1.00), per-KF gate (tau=2.2), lam=0.5, T=2.5  [partial composite norm]
  - Cfg_C    : v3_omni_tuned_d (s=1.00), per-KF gate (tau=2.2), lam=1.0, T=2.5  [full composite norm, Codex default]
  - Cfg_D    : v3_omni_tuned_d (s=1.00), per-KF gate (tau=2.2), lam=1.0, T=2.0  [full norm + sharper T=2.0]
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
from typing import Deque, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from control.active_rf_lidar_tracker import (
    LidarGridNavigator,
    RFObservationRecord,
    clamp_gimbal_window,
)
from control.invariant_likelihood import posterior_hit_metrics
from control.omni_safety_filter import OmniSafetyConfig
from control.world_model_planner_v3_omni import ONNXSpatialEMWorldModelV3Omni, WorldModelV3OmniBelief
from scripts.calibrate_stopping_val import VAL_12_IDS, fit_loro_calibrator
from scripts.eval_ieee_cl_benchmark import (
    CACHE_DIR,
    DEPLOY_DIR,
    RESULTS_DIR,
    compute_tx_geodesic_field,
    query_geodesic_dist,
)
from sim.gimbal_mecanum import MecanumChassisSim, PanGimbalSim, wrap_deg
from sim.lidar_sim import Lidar2DSimulator, LocalOccupancyMapper
from sim.lidar_slam import LidarScanMatcher
from sim.procedural_rooms import generate_procedural_room, sample_diverse_episodes
from sim.propagation_sionna import Sionna3GHzEngine
from sim.receiver_b210 import B210PSDReceiver, B210ReceiverConfig, ScaleInvariantRFNormalizer

CONFIGS = [
    # (name, deploy, scale, use_gate, lam, rfb_w, tau_db, temp)
    ("OLD_A_w10", "v3_omni_scaled",  0.95, True, 0.0, 1.0, 2.2, 2.5),
    ("OLD_A_w05", "v3_omni_scaled",  0.95, True, 0.0, 0.5, 2.2, 2.5),
    ("OLD_A_t30", "v3_omni_scaled",  0.95, True, 0.0, 1.0, 3.0, 2.5),
    ("OLD_A_T22", "v3_omni_scaled",  0.95, True, 0.0, 0.6, 2.2, 2.2),
    ("TD_A_w05",  "v3_omni_tuned_d", 1.00, True, 0.0, 0.5, 2.2, 2.5),
]


def _worker(rid: int) -> Tuple[int, List[Dict]]:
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
        spec, CACHE_DIR, tx_pose=tuple(eps[0]["tx_pose"]), tx_pattern="iso",
        frequency_hz=3.0e9, max_depth=3, samples_per_src=150_000,
    )

    wms = {
        ("v3_omni_tuned_d", 1.00): ONNXSpatialEMWorldModelV3Omni(
            DEPLOY_DIR / "v3_omni_tuned_d", frequency_hz=3.0e9, mode_sigma_scales_override=[1.00] * 4
        ),
        ("v3_omni_scaled", 0.95): ONNXSpatialEMWorldModelV3Omni(
            DEPLOY_DIR / "v3_omni_scaled", frequency_hz=3.0e9, mode_sigma_scales_override=[0.95] * 4
        ),
    }

    dt = 1.0 / 60.0
    rf_period = 1.0 / 12.0
    ctrl_period = 1.0 / 15.0
    lidar_period = 1.0 / 5.5
    plan_period = 0.45
    max_time_s = 65.0

    ep_traces: List[Dict] = []
    for ep in eps:
        ep_i = int(ep["ep_idx"])
        tx_x, tx_y, tx_z, tx_yaw = tuple(ep["tx_pose"])
        rx0, ry0, ryaw0 = tuple(ep["robot_start"])
        p0_sh = p0_shifts[ep_i]
        eng.set_tx_pose(tx_x, tx_y, tx_z, tx_yaw)
        geo_field, geo_res = compute_tx_geodesic_field(spec, tx_x, tx_y)
        seed = int(zlib.crc32(f"R{rid:03d}::{ep_i}".encode("utf-8")) & 0xFFFFF)

        for cname, dname, sc, use_gate, lam, rfb_w, tau_db, temp in CONFIGS:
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
            receiver.ep_p0_db += p0_sh
            normalizer = ScaleInvariantRFNormalizer(window=48)
            sf16 = np.linspace(
                receiver.freqs_offset_hz[receiver.sig_mask][0],
                receiver.freqs_offset_hz[receiver.sig_mask][-1], 16,
            )

            belief = WorldModelV3OmniBelief(
                wms[(dname, sc)],
                spec.width_x,
                spec.height_y,
                num_global=768,
                likelihood_temp=temp,
                per_kf_rfb_gate=use_gate,
                rfb_gate_tau_db=tau_db,
                dual_chan_lambda=lam,
                rfb_weight=rfb_w,
                seed=seed,
            )

            sweep_dir = +1
            sweep_c, sweep_h = clamp_gimbal_window(0.0, 110.0)
            gimbal.set_target_body_deg(sweep_c - sweep_h)
            cp = eng.cache_paths_at_pose(rx0, ry0)
            last_rt = (rx0, ry0)
            lr, _ = lidar.scan(rx0, ry0, ryaw0)
            ex, ey, eyaw = slam.update(occ_mapper, lr, lidar.angles_body_cw_deg, rx0, ry0, ryaw0)
            lsp = (ex, ey, eyaw)
            cur_p = [(ex, ey)]
            goal = (ex, ey)
            mode = (ex, ey)
            mode_hist: Deque[Tuple[float, float]] = deque(maxlen=4)
            view_anchors: List[Tuple[float, float]] = []
            cmd_hist: Deque[Tuple[float, float, float]] = deque([(0.0, gimbal.commanded_body_deg, eyaw)])

            nrf = nc = nl = npl = 0.0
            vx = vy = 0.0
            rf_count = 0
            collisions = 0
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
                    pf = receiver.synthesize_psd_frame(ha, hb, subcarrier_offsets_hz=sf16)
                    nf = normalizer.update(pf)

                    cmd_hist.append((t, gimbal.commanded_body_deg, eyaw))
                    t_eff = t - gimbal.lag_s
                    while len(cmd_hist) >= 2 and cmd_hist[1][0] <= t_eff:
                        cmd_hist.popleft()
                    if len(cmd_hist) >= 2:
                        t0, a0, y0 = cmd_hist[0]
                        t1, a1, y1 = cmd_hist[1]
                        alpha = (t_eff - t0) / max(1e-6, t1 - t0)
                        ob = a0 + alpha * wrap_deg(a1 - a0)
                        oy = y0 + alpha * wrap_deg(y1 - y0)
                    else:
                        ob, oy = cmd_hist[0][1], cmd_hist[0][2]
                    ow = wrap_deg(ob + oy)
                    belief.add_observation(
                        RFObservationRecord(
                            t=t, x=ex, y=ey, yaw_cw_deg=eyaw, rf_a_world_cw_deg=ow,
                            c_a_db=float(nf["c_a_db"]), c_b_db=float(nf["c_b_db"]),
                        )
                    )

                    lo_a = max(-122.0, sweep_c - sweep_h)
                    hi_a = min(142.0, sweep_c + sweep_h)
                    if sweep_dir > 0:
                        if gimbal.commanded_body_deg >= hi_a - 2.5:
                            sweep_dir = -1
                            gimbal.set_target_body_deg(lo_a)
                        else:
                            gimbal.set_target_body_deg(hi_a)
                    else:
                        if gimbal.commanded_body_deg <= lo_a + 2.5:
                            sweep_dir = +1
                            gimbal.set_target_body_deg(hi_a)
                        else:
                            gimbal.set_target_body_deg(lo_a)

                if t >= npl:
                    npl += plan_period
                    if not view_anchors or min(math.hypot(ex - ax, ey - ay) for ax, ay in view_anchors) >= 0.22:
                        view_anchors.append((ex, ey))
                        if len(view_anchors) > 48:
                            view_anchors = view_anchors[-48:]
                    n_near_v = sum(1 for ax, ay in view_anchors if math.hypot(ax - ex, ay - ey) <= 1.8)

                    belief.update(occ_mapper, terminal_mode=False)
                    goal, sweep_c, sweep_h, _ = belief.plan_active_waypoint_and_gimbal(ex, ey, eyaw, occ_mapper)
                    bs = belief.summary()
                    px, py, w = belief.posterior_2d()
                    mode = (float(bs["mode_x"]), float(bs["mode_y"]))
                    mode_hist.append(mode)
                    mode_drift = (
                        float(max(math.hypot(mode[0] - mx, mode[1] - my) for mx, my in mode_hist))
                        if len(mode_hist) >= 2 else 2.0
                    )
                    pm = posterior_hit_metrics(px, py, w, (ex, ey), goal_radius_m=1.0, precision_radius_m=0.5)
                    d_mode = math.hypot(ex - mode[0], ey - mode[1])
                    d_geo = query_geodesic_dist(geo_field, geo_res, st.x, st.y, tx_x, tx_y)
                    if t >= 2.0:
                        ticks.append({
                            "t": round(t, 2),
                            "rf": rf_count,
                            "d_wheel": round(st.wheel_dist_m, 2),
                            "d_geo": round(d_geo, 3),
                            "hit": int(d_geo <= 1.0),
                            "p_hit": round(float(pm["p_hit"]), 4),
                            "p_05": round(float(pm["p_05"]), 4),
                            "r90": round(float(pm["r90_m"]), 3),
                            "exp_d": round(float(pm["expected_dist_m"]), 3),
                            "d_mode": round(d_mode, 3),
                            "std_pos": round(float(bs["std_pos_m"]), 3),
                            "n_views": int(n_near_v),
                            "drift": round(mode_drift, 3),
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
                "room_id": rid,
                "is_hard": is_hard,
                "ep_idx": ep_i,
                "method": cname,
                "p0_shift_db": round(p0_sh, 2),
                "collisions": collisions,
                "ever_reached": any(tk["hit"] == 1 for tk in ticks),
                "ticks": ticks,
            })
    return rid, ep_traces


def main() -> None:
    t0 = time.perf_counter()
    print(f"[VAL-12 COMPOSITE SWEEP] Running 6 configs x 48 Val-12 eps (stop-disabled + LORO)...", flush=True)
    all_traces: List[Dict] = []
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_worker, rid): rid for rid in VAL_12_IDS}
        for i, fut in enumerate(as_completed(futs), 1):
            rid, ts = fut.result()
            all_traces.extend(ts)
            if i % 3 == 0 or i == 12:
                print(f"  [{i:2d}/12] elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    ref_old = json.loads((RESULTS_DIR / "val12_stopping_calibration.json").read_text(encoding="utf-8"))["V3_Omni"]
    summary: Dict[str, Dict] = {}
    print("\n=== VAL-12 STOP-DISABLED & 12-FOLD LORO SUMMARY (FS <= 4.5%) ===")
    print(f"{'Config':10s} | {'RchAll':>6s} | {'RchStd':>6s} | {'RchHrd':>6s} | {'Coll':>4s} | {'Brier':>7s} | {'NLL':>7s} | {'LORO_SR':>7s} | {'LORO_FS':>7s} | {'tau':>5s} | {'K':>1s} | {'meanT':>5s}")
    print("-" * 104)
    op0 = ref_old["cal_full"]["best_op_fs_le_5pct"]
    print(
        f"{'Ref_OLD*':10s} | {ref_old['stop_disabled_ever_reach_all_pct']:5.1f}% | {'--':>6s} | "
        f"{ref_old['stop_disabled_ever_reach_hard_pct']:5.1f}% | {ref_old['collisions']:4d} | "
        f"{ref_old['cal_full']['loro_brier']:7.5f} | {ref_old['cal_full']['loro_nll']:7.5f} | "
        f"{op0['val_loro_sr']:6.2f}% | {op0['val_loro_fs']:6.2f}% | {op0['tau']:5.2f} | {op0['k_persist']:1d} | {op0['val_loro_mean_t_s']:5.1f}"
    )

    for cname, dname, sc, use_gate, lam, rfb_w, tau_db, temp in CONFIGS:
        sub = [e for e in all_traces if e["method"] == cname]
        rch_all = 100.0 * sum(1 for e in sub if e["ever_reached"]) / len(sub)
        sub_s = [e for e in sub if not e["is_hard"]]
        sub_h = [e for e in sub if e["is_hard"]]
        rch_std = 100.0 * sum(1 for e in sub_s if e["ever_reached"]) / len(sub_s)
        rch_hrd = 100.0 * sum(1 for e in sub_h if e["ever_reached"]) / len(sub_h)
        coll = sum(int(e["collisions"]) for e in sub)
        cal = fit_loro_calibrator(sub, use_extra_feats=True)
        op = cal["best_op_fs_le_5pct"]
        summary[cname] = {
            "deploy": dname,
            "scale": sc,
            "per_kf_rfb_gate": use_gate,
            "dual_chan_lambda": lam,
            "rfb_weight": rfb_w,
            "rfb_gate_tau_db": tau_db,
            "likelihood_temp": temp,
            "ever_reach_all_pct": round(rch_all, 2),
            "ever_reach_std_pct": round(rch_std, 2),
            "ever_reach_hard_pct": round(rch_hrd, 2),
            "collisions": coll,
            "cal_full": cal,
        }
        print(
            f"{cname:10s} | {rch_all:5.1f}% | {rch_std:5.1f}% | {rch_hrd:5.1f}% | {coll:4d} | "
            f"{cal['loro_brier']:7.5f} | {cal['loro_nll']:7.5f} | "
            f"{op['val_loro_sr']:6.2f}% | {op['val_loro_fs']:6.2f}% | {op['tau']:5.2f} | {op['k_persist']:1d} | {op['val_loro_mean_t_s']:5.1f}"
        )

    out_p = RESULTS_DIR / "val12_bug_a_sweep.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p} (total={time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
