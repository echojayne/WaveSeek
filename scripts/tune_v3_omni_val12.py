"""Strictly Validation-Only (12 Val Rooms = 48 eps) First-Principles Hyperparameter Sweep for V3-Omni.

Evaluates 7 principled V3-Omni inference/planning configurations on the 12 validation rooms
(`R34..39` [24 Std] + `R142..147` [24 Hard]) WITHOUT touching any test room or external ICASSP building:
  - C0_Base         : Current frozen V3-Omni baseline (`mode_sig=[0.95]*4`, kfs=8, sp=0.65, T=2.5, no reach_guard)
  - C1_ModeSig      : Val-calibrated per-mode uncertainty `[0.65, 1.00, 1.00, 1.00]` from manifest!
  - C2_ReachGuard   : C1 + exact reachable-component goal guard (prevents unreachable-wall freeze!)
  - C3_LongMem16    : C2 + `max_keyframes=16, keyframe_spacing_m=0.80` (12.8 m triangulation memory!)
  - C4_Temp32       : C3 + `likelihood_temp=3.2` (calibrated for 16 keyframes!)
  - C5_Temp18       : C3 + `likelihood_temp=1.8` (sharper posterior!)
  - C6_SharperMix   : `[0.62, 0.92, 0.96, 1.02]` + `kfs=16, sp=0.85` + `T=2.8` + `eig_w=1.35` + `loc_d=4.5`

Reports for every config:
  - Stop-disabled Reach (All / Std-24 / Hard-24)
  - Exact Leave-One-Room-Out (LORO) NLL, Brier, and Matched-Risk `SR_stop @ FalseStop <= 5%`!
  - Exact median `Plan P95 (ms)` & collisions!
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

CONFIGS: Dict[str, Dict] = {
    "E1_RefreshOnly": {
        "mode_sigma_scales": [0.95, 0.95, 0.95, 0.95],
        "max_keyframes": 8,
        "keyframe_spacing_m": 0.65,
        "likelihood_temp": 2.5,
        "lik_nu": 5.0,
        "reachable_goal_guard": False,
        "always_refresh_stale": True,
        "eig_weight": 1.0,
        "local_refine_dist_m": 3.6,
    },
    "E2_Refresh_KF12": {
        "mode_sigma_scales": [0.95, 0.95, 0.95, 0.95],
        "max_keyframes": 12,
        "keyframe_spacing_m": 0.75,
        "likelihood_temp": 2.5,
        "lik_nu": 5.0,
        "reachable_goal_guard": False,
        "always_refresh_stale": True,
        "eig_weight": 1.0,
        "local_refine_dist_m": 4.0,
    },
    "E3_Refresh_KF6_T20": {
        "mode_sigma_scales": [0.95, 0.95, 0.95, 0.95],
        "max_keyframes": 6,
        "keyframe_spacing_m": 0.55,
        "likelihood_temp": 2.0,
        "lik_nu": 4.0,
        "reachable_goal_guard": False,
        "always_refresh_stale": True,
        "eig_weight": 1.25,
        "local_refine_dist_m": 4.0,
    },
    "E4_Refresh_KF10_T22": {
        "mode_sigma_scales": [0.95, 0.95, 0.95, 0.95],
        "max_keyframes": 10,
        "keyframe_spacing_m": 0.70,
        "likelihood_temp": 2.2,
        "lik_nu": 4.5,
        "reachable_goal_guard": False,
        "always_refresh_stale": True,
        "eig_weight": 1.25,
        "local_refine_dist_m": 4.2,
    },
}

OUT_JSON = RESULTS_DIR / "val12_v3_hparam_sweep_e.json"


def _worker_val_room(rid: int) -> Tuple[int, List[Dict]]:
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
    # Reuse ONE ONNX model instance per worker and update `mode_sigma_scales` in-place per config!
    wm = ONNXSpatialEMWorldModelV3Omni(DEPLOY_DIR / "v3_omni_scaled", extent_m=16.0, frequency_hz=3.0e9)

    dt = 1.0 / 60.0
    rf_period = 1.0 / 12.0
    ctrl_period = 1.0 / 15.0
    lidar_period = 1.0 / 5.5
    plan_period = 0.45
    max_time_s = 65.0

    out_traces: List[Dict] = []
    for ep in eps:
        ep_i = int(ep["ep_idx"])
        tx_x, tx_y, tx_z, tx_yaw = tuple(ep["tx_pose"])
        rx0, ry0, ryaw0 = tuple(ep["robot_start"])
        p0_sh = p0_shifts[ep_i]
        eng.set_tx_pose(tx_x, tx_y, tx_z, tx_yaw)
        geo_field, geo_res = compute_tx_geodesic_field(spec, tx_x, tx_y)
        seed = int(zlib.crc32(f"R{rid:03d}::{ep_i}".encode("utf-8")) & 0xFFFFF)

        for cname, cfg in CONFIGS.items():
            wm.mode_sigma_scales = np.asarray(cfg["mode_sigma_scales"], dtype=np.float32)
            belief = WorldModelV3OmniBelief(
                wm, spec.width_x, spec.height_y, num_global=768,
                max_keyframes=cfg["max_keyframes"],
                keyframe_spacing_m=cfg["keyframe_spacing_m"],
                likelihood_temp=cfg["likelihood_temp"],
                lik_nu=cfg["lik_nu"],
                reachable_goal_guard=cfg["reachable_goal_guard"],
                always_refresh_stale=cfg["always_refresh_stale"],
                eig_weight=cfg["eig_weight"],
                local_refine_dist_m=cfg["local_refine_dist_m"],
                seed=seed,
            )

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
                receiver.freqs_offset_hz[receiver.sig_mask][-1], 16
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
            plan_ms: List[float] = []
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
                    belief.add_observation(RFObservationRecord(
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
                    tp0 = time.perf_counter()
                    if not view_anchors or min(math.hypot(ex - ax, ey - ay) for ax, ay in view_anchors) >= 0.22:
                        view_anchors.append((ex, ey))
                    n_near_v = sum(1 for ax, ay in view_anchors if math.hypot(ax - ex, ay - ey) <= 1.8)
                    belief.update(occ_mapper, terminal_mode=(math.hypot(ex - mode[0], ey - mode[1]) < 1.2))
                    goal, sweep_c, sweep_h, _ = belief.plan_active_waypoint_and_gimbal(ex, ey, eyaw, occ_mapper)
                    bs = belief.summary()
                    px, py, w = belief.posterior_2d()
                    cur_p = navigator.plan_path(occ_mapper, (ex, ey), goal)
                    plan_ms.append((time.perf_counter() - tp0) * 1e3)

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
                            "d_wheel": round(st.wheel_dist_m, 2),
                            "d_geo": round(d_geo, 3),
                            "hit": int(d_geo <= 1.0),
                            "p_hit": round(float(pm["p_hit"]), 4),
                            "exp_d": round(float(pm["expected_dist_m"]), 3),
                            "d_mode": round(d_mode, 3),
                            "n_views": int(n_near_v),
                            "drift": round(mode_drift, 3),
                        })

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

            out_traces.append({
                "room_id": rid,
                "is_hard": is_hard,
                "ep_idx": ep_i,
                "config": cname,
                "collisions": collisions,
                "plan_p95_ms": round(float(np.percentile(plan_ms, 95)), 2) if plan_ms else 0.0,
                "ever_reached": any(tk["hit"] == 1 for tk in ticks),
                "first_reach_t": min((tk["t"] for tk in ticks if tk["hit"] == 1), default=65.0),
                "ticks": ticks,
            })
    return rid, out_traces


def _worker_closed_loop_val(rid: int) -> Tuple[int, List[Dict]]:
    import scripts.eval_ieee_cl_benchmark as ev
    from control.terminal_bayes_controller import CalibratedBayesStopController

    sweep_e = json.loads((RESULTS_DIR / "val12_v3_hparam_sweep_e.json").read_text(encoding="utf-8"))
    base_cal = json.loads((RESULTS_DIR / "val12_stopping_calibration.json").read_text(encoding="utf-8"))["V3_Omni"]["cal_full"]
    cands = {
        "V3_Base": (
            {"max_keyframes": 8, "keyframe_spacing_m": 0.65, "likelihood_temp": 2.5, "lik_nu": 5.0, "eig_weight": 1.0, "local_refine_dist_m": 3.6, "always_refresh_stale": False},
            base_cal,
        ),
        "V3_E3_KF6": (sweep_e["E3_Refresh_KF6_T20"]["cfg"], sweep_e["E3_Refresh_KF6_T20"]["cal_full"]),
        "V3_E4_KF10": (sweep_e["E4_Refresh_KF10_T22"]["cfg"], sweep_e["E4_Refresh_KF10_T22"]["cal_full"]),
    }

    spec = generate_procedural_room(rid)
    is_hard = rid >= 100
    eps = sample_diverse_episodes(
        spec, n_episodes=4, seed=500_000 + rid * 31,
        min_sep_m=5.5 if is_hard else 4.5,
        min_geodesic_m=8.5 if is_hard else 5.5,
        prefer_deep_nlos=True,
    )
    p0s = [float(np.random.default_rng(700_000 + rid * 19).uniform(-16.0, 16.0)) for _ in range(4)]
    eng = Sionna3GHzEngine(
        spec, CACHE_DIR, tx_pose=tuple(eps[0]["tx_pose"]), tx_pattern="iso",
        frequency_hz=3.0e9, max_depth=3, samples_per_src=150_000,
    )

    out: List[Dict] = []
    for ep in eps:
        ei = int(ep["ep_idx"])
        gf, gr = compute_tx_geodesic_field(spec, ep["tx_pose"][0], ep["tx_pose"][1])
        seed = int(zlib.crc32(f"R{rid:03d}::{ei}".encode("utf-8")) & 0xFFFFF)
        for cname, (cfg, cal) in cands.items():
            orig_cls = ev.WorldModelV3OmniBelief
            orig_cal = ev.build_calibrated_stop

            class _PatchBelief(orig_cls):
                def __init__(self, wm, wx, wy, **kw):
                    kw["max_keyframes"] = cfg["max_keyframes"]
                    kw["keyframe_spacing_m"] = cfg["keyframe_spacing_m"]
                    kw["likelihood_temp"] = cfg["likelihood_temp"]
                    kw["lik_nu"] = cfg["lik_nu"]
                    kw["eig_weight"] = cfg["eig_weight"]
                    kw["local_refine_dist_m"] = cfg["local_refine_dist_m"]
                    kw["always_refresh_stale"] = cfg["always_refresh_stale"]
                    super().__init__(wm, wx, wy, **kw)

            op = cal["best_op_fs_le_5pct"]
            ev.WorldModelV3OmniBelief = _PatchBelief
            ev.build_calibrated_stop = (
                lambda m, _b=cal["beta"], _t=op["tau"], _k=op["k_persist"]: CalibratedBayesStopController(
                    tuple(_b), float(_t), int(_k), min_travel_m=1.5, min_views=2
                )
            )
            r = ev.run_single_episode(
                "V3_Omni", eng, spec, gf, gr, tuple(ep["robot_start"]), tuple(ep["tx_pose"]),
                p0s[ei], 3.0e9,
                {"suite": "val12_cl", "cluster_id": f"R{rid:03d}", "archetype": "hard" if is_hard else "std",
                 "ep_idx": ei, "difficulty": "hard" if is_hard else "std", "n_walls_los": ep["n_walls_crossed"]},
                seed=seed,
            )
            ev.WorldModelV3OmniBelief = orig_cls
            ev.build_calibrated_stop = orig_cal
            r["method"] = cname
            out.append(r)
    return rid, out


def main() -> None:
    if "--closed-loop-check" in sys.argv:
        from scripts.eval_ieee_cl_benchmark import print_suite_summary
        t0 = time.perf_counter()
        all_r: List[Dict] = []
        with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("spawn")) as ex:
            for i, fut in enumerate(as_completed([ex.submit(_worker_closed_loop_val, r) for r in VAL_12_IDS]), 1):
                rid, rs = fut.result()
                all_r.extend(rs)
                print(f"  [{i}/12] Val R{rid:03d} done (elapsed={time.perf_counter()-t0:.1f}s)", flush=True)
        print_suite_summary(all_r, "VAL-12 CLOSED-LOOP ALL (48 eps)")
        print_suite_summary([r for r in all_r if r["difficulty"] == "std"], "VAL-12 CLOSED-LOOP STD (24 eps)")
        print_suite_summary([r for r in all_r if r["difficulty"] == "hard"], "VAL-12 CLOSED-LOOP HARD (24 eps)")
        return

    t0 = time.perf_counter()
    print(f"[VAL-12 V3-OMNI HPARAM SWEEP] 12 Val rooms x 4 eps x {len(CONFIGS)} configs = {48*len(CONFIGS)} runs...")
    all_tr: List[Dict] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=6, mp_context=ctx) as ex:
        futs = {ex.submit(_worker_val_room, rid): rid for rid in VAL_12_IDS}
        for i, fut in enumerate(as_completed(futs), 1):
            rid, trs = fut.result()
            all_tr.extend(trs)
            print(f"  [{i}/12] Val R{rid:03d} done (elapsed={time.perf_counter()-t0:.1f}s)", flush=True)

    summary = {}
    print("\n================ VAL-12 (48 eps: 24 Std + 24 Hard) V3-OMNI HYPERPARAMETER SWEEP ================")
    hdr = f"{'Config':18s} | {'RchAll':6s} | {'RchStd':6s} | {'RchHrd':6s} | {'NLL':6s} | {'SR@FS<=5%':9s} | {'FS':5s} | {'MeanT':6s} | {'Coll':4s} | {'P95ms':6s}"
    print(hdr)
    print("-" * len(hdr))
    for cname in CONFIGS:
        sub = [e for e in all_tr if e["config"] == cname]
        r_all = 100.0 * sum(e["ever_reached"] for e in sub) / len(sub)
        r_std = 100.0 * sum(e["ever_reached"] for e in sub if not e["is_hard"]) / 24.0
        r_hrd = 100.0 * sum(e["ever_reached"] for e in sub if e["is_hard"]) / 24.0
        col = sum(1 for e in sub if e["collisions"] > 0)
        p95 = float(np.median([e["plan_p95_ms"] for e in sub]))
        cal = fit_loro_calibrator(sub, use_extra_feats=True)
        op = cal["best_op_fs_le_5pct"] or {}
        summary[cname] = {
            "cfg": CONFIGS[cname],
            "reach_all_pct": round(r_all, 2),
            "reach_std_pct": round(r_std, 2),
            "reach_hard_pct": round(r_hrd, 2),
            "collisions": col,
            "plan_p95_ms": round(p95, 2),
            "cal_full": cal,
        }
        print(
            f"{cname:18s} | {r_all:5.1f}% | {r_std:5.1f}% | {r_hrd:5.1f}% | {cal['loro_nll']:6.3f} | "
            f"{op.get('val_loro_sr',0):8.1f}% | {op.get('val_loro_fs_cnt',0):2d}/48 | "
            f"{op.get('val_loro_mean_t_s',0):5.1f}s | {col:4d} | {p95:6.1f}"
        )

    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OUT_JSON} (elapsed={time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
