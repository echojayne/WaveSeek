"""Validation-Only Posterior Calibration & Finite-Horizon Stopping Policy Design (12 Val Rooms).

Strictly follows Codex 6.3 Astra High's first-principles IEEE CL protocol:
  1. Uses EXCLUSIVELY the 12 validation rooms (`R34..39` [6 std] + `R142..147` [6 hard] x 4 eps = 48 Val eps).
     NEVER touches unseen procedural test rooms (`R40..55, R148..159`) or external `ICASSP-2025` buildings!
  2. Runs stop-disabled tracking traces for `V3_Omni`, `IPP_Net`, `RadioUNet_C`, `B3_Omni`, `Ly_RSS`, and
     `TrackerBots`, logging per-tick online observable stopping features `(p_hit, p_05, r90, exp_d, d_mode,
     std_pos, n_views, mode_drift)` alongside ground-truth physical arrival (`geo_dist <= 1.0 m`).
  3. Fits Leave-One-Room-Out (LORO) regularized logistic calibrators `q_t = P(geo_dist <= 1.0 m | H_t)`
     with episode-balanced weighting and selects the exact stopping policy maximizing
     `SR_stop - 0.15 * E[tau/H]` subject to `FalseStop <= 5.0%` on Val!
  4. Computes the exact Val Risk-Coverage (`SR_stop` vs `FalseStop`) curve for BOTH `V3_Omni` and
     `Ly_RSS` / `TrackerBots` to verify matched-risk performance!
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
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from control.active_rf_lidar_tracker import (
    LidarGridNavigator,
    RFObservationRecord,
    ScaleInvariantOmniSourceBelief,
    clamp_gimbal_window,
)
from control.baseline_ly_rss import LyRSSController
from control.baseline_trackerbots import TrackerBotsController
from control.invariant_likelihood import posterior_hit_metrics
from control.omni_safety_filter import OmniSafetyConfig
from control.world_model_planner_v3_omni import WorldModelV3OmniBelief
from scripts.eval_ieee_cl_benchmark import (
    CACHE_DIR,
    RESULTS_DIR,
    compute_tx_geodesic_field,
    get_world_model,
    query_geodesic_dist,
)
from sim.gimbal_mecanum import MecanumChassisSim, PanGimbalSim, wrap_deg
from sim.lidar_sim import Lidar2DSimulator, LocalOccupancyMapper
from sim.lidar_slam import LidarScanMatcher
from sim.procedural_rooms import generate_procedural_room, sample_diverse_episodes
from sim.propagation_sionna import Sionna3GHzEngine
from sim.receiver_b210 import B210PSDReceiver, B210ReceiverConfig, ScaleInvariantRFNormalizer

VAL_12_IDS = list(range(34, 40)) + list(range(142, 148))
CAL_METHODS = ["V3_Omni", "IPP_Net", "RadioUNet_C", "TransPathNet", "B3_Omni", "Ly_RSS", "TrackerBots"]
OUT_TRACE_JSON = RESULTS_DIR / "val12_calibration_traces.json"
OUT_CALIB_JSON = RESULTS_DIR / "val12_stopping_calibration.json"


def _run_val_room_traces(
    rid: int,
    methods: Optional[List[str]] = None,
    rf_b_offset_db: float = -17.5,
    norm_dual_chan: str = "none",
) -> Tuple[int, List[Dict]]:
    """Run stop-disabled 65s tracking on 1 Val room x 4 eps x methods and log per-tick belief traces."""
    use_methods = methods if methods is not None else CAL_METHODS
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

    ep_traces: List[Dict] = []
    dt = 1.0 / 60.0
    rf_period = 1.0 / 12.0
    ctrl_period = 1.0 / 15.0
    lidar_period = 1.0 / 5.5
    plan_period = 0.45
    max_time_s = 65.0

    for ep in eps:
        ep_i = int(ep["ep_idx"])
        tx_x, tx_y, tx_z, tx_yaw = tuple(ep["tx_pose"])
        rx0, ry0, ryaw0 = tuple(ep["robot_start"])
        p0_sh = p0_shifts[ep_i]
        eng.set_tx_pose(tx_x, tx_y, tx_z, tx_yaw)
        geo_field, geo_res = compute_tx_geodesic_field(spec, tx_x, tx_y)
        seed = int(zlib.crc32(f"R{rid:03d}::{ep_i}".encode("utf-8")) & 0xFFFFF)

        for method in use_methods:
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
            receiver = B210PSDReceiver(
                cfg=B210ReceiverConfig(center_freq_hz=3.0e9, rf_b_signal_offset_db=rf_b_offset_db),
                seed=seed,
            )
            receiver.reset_episode_randomization(randomize=False)
            receiver.ep_p0_db += p0_sh
            normalizer = ScaleInvariantRFNormalizer(window=48)
            sf16 = np.linspace(
                receiver.freqs_offset_hz[receiver.sig_mask][0],
                receiver.freqs_offset_hz[receiver.sig_mask][-1], 16
            )

            belief_b3 = None
            belief_v3 = None
            ctrl_smc = None
            if method == "B3_Omni":
                belief_b3 = ScaleInvariantOmniSourceBelief(spec.width_x, spec.height_y, num_sites=768, wall_atten_db=9.0, marginalize_height=True, norm_dual_chan=norm_dual_chan, seed=seed)
            elif method == "Ly_RSS":
                ctrl_smc = LyRSSController(spec.width_x, spec.height_y, n_particles=4096, norm_dual_chan=norm_dual_chan, seed=seed)
            elif method == "TrackerBots":
                ctrl_smc = TrackerBotsController(spec.width_x, spec.height_y, n_particles=4096, norm_dual_chan=norm_dual_chan, seed=seed)
            else:
                wm = get_world_model(method, 3.0e9)
                belief_v3 = WorldModelV3OmniBelief(wm, spec.width_x, spec.height_y, num_global=768, norm_dual_chan=norm_dual_chan, seed=seed)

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
                    rec = RFObservationRecord(
                        t=t, x=ex, y=ey, yaw_cw_deg=eyaw, rf_a_world_cw_deg=wrap_deg(ob + oy),
                        c_a_db=float(nf["c_a_db"]), c_b_db=float(nf["c_b_db"]),
                    )
                    if belief_b3 is not None:
                        belief_b3.add_observation(rec)
                    elif belief_v3 is not None:
                        belief_v3.add_observation(rec)
                    else:
                        ctrl_smc.add_observation(rec)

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

                    if ctrl_smc is not None:
                        ctrl_smc.update(occ_mapper)
                        goal, sweep_c, sweep_h, _ = ctrl_smc.plan_action_and_stop(ex, ey, eyaw, st.wheel_dist_m, occ_mapper)
                        bs = ctrl_smc.summary(occ_mapper)
                        px, py, w = ctrl_smc.posterior_2d()
                    elif belief_b3 is not None:
                        belief_b3.update_from_history(occ_mapper)
                        bs = belief_b3.summary()
                        goal = (float(bs["mode_x"]), float(bs["mode_y"]))
                        bear_cw = -math.degrees(math.atan2(goal[1] - ey, goal[0] - ex))
                        sweep_c, sweep_h = clamp_gimbal_window(wrap_deg(bear_cw - eyaw), 110.0 if float(bs["std_pos_m"]) > 2.2 else 72.0)
                        px, py, w = belief_b3.posterior_2d()
                    else:
                        # Enable local refinement when near posterior mode (matching online behavior)
                        belief_v3.update(occ_mapper, terminal_mode=(math.hypot(ex - mode[0], ey - mode[1]) < 1.2))
                        goal, sweep_c, sweep_h, _ = belief_v3.plan_active_waypoint_and_gimbal(ex, ey, eyaw, occ_mapper)
                        bs = belief_v3.summary()
                        px, py, w = belief_v3.posterior_2d()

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
                "method": method,
                "collisions": collisions,
                "ever_reached": any(tk["hit"] == 1 for tk in ticks),
                "ticks": ticks,
            })
    return rid, ep_traces


def fit_loro_calibrator(traces: List[Dict], use_extra_feats: bool = True) -> Dict:
    """Fit L2-regularized logistic calibrator q_t = P(hit | H_t) via Leave-One-Room-Out CV (episode-balanced!)."""
    rooms = sorted({e["room_id"] for e in traces})

    def feat_vec(tk: Dict) -> np.ndarray:
        p = min(max(tk["p_hit"], 1e-4), 1.0 - 1e-4)
        lp = math.log(p / (1.0 - p))
        if not use_extra_feats:
            return np.array([1.0, lp], dtype=np.float64)
        return np.array([
            1.0,
            lp,
            -min(tk["d_mode"], 4.0),
            math.log(1.0 + tk["n_views"]),
            -min(tk["drift"], 3.0),
            -min(tk["exp_d"], 4.0),
        ], dtype=np.float64)

    def fit_on(subset: List[Dict]) -> np.ndarray:
        X_list, y_list, w_list = [], [], []
        for ep in subset:
            # Episode-balanced tick weights (only evaluate ticks after >= 1.5m travel, matching min_travel)
            tks = [tk for tk in ep["ticks"] if tk["d_wheel"] >= 1.5]
            if not tks:
                continue
            w_ep = 1.0 / len(tks)
            for tk in tks:
                X_list.append(feat_vec(tk))
                y_list.append(float(tk["hit"]))
                w_list.append(w_ep)
        X = np.asarray(X_list, dtype=np.float64)
        y = np.asarray(y_list, dtype=np.float64)
        w = np.asarray(w_list, dtype=np.float64)
        d = X.shape[1]

        def loss_grad(beta: np.ndarray):
            z = np.clip(X @ beta, -30.0, 30.0)
            q = expit(z)
            nll = -np.sum(w * (y * np.log(np.maximum(1e-12, q)) + (1.0 - y) * np.log(np.maximum(1e-12, 1.0 - q))))
            reg = 0.05 * float(np.sum(beta[1:] ** 2))
            grad = X.T @ (w * (q - y))
            grad[1:] += 0.10 * beta[1:]
            return float(nll + reg), grad

        res = minimize(loss_grad, np.zeros(d), jac=True, method="BFGS")
        return res.x

    # Leave-One-Room-Out held-out calibration Brier + NLL + out-of-fold probabilities
    oof_brier, oof_nll = [], []
    oof_eps: List[Tuple[Dict, np.ndarray]] = []
    for hold_r in rooms:
        tr_sub = [e for e in traces if e["room_id"] != hold_r]
        te_sub = [e for e in traces if e["room_id"] == hold_r]
        beta = fit_on(tr_sub)
        for ep in te_sub:
            qs = np.array([float(expit(feat_vec(tk) @ beta)) for tk in ep["ticks"]], dtype=np.float64)
            oof_eps.append((ep, qs))
            ys = np.array([float(tk["hit"]) for tk in ep["ticks"]], dtype=np.float64)
            mask = np.array([tk["d_wheel"] >= 1.5 for tk in ep["ticks"]], dtype=bool)
            if np.any(mask):
                oof_brier.append(float(np.mean((qs[mask] - ys[mask]) ** 2)))
                oof_nll.append(float(-np.mean(ys[mask] * np.log(np.maximum(1e-9, qs[mask])) + (1 - ys[mask]) * np.log(np.maximum(1e-9, 1 - qs[mask])))))

    beta_full = fit_on(traces)
    # Sweep threshold tau on LORO out-of-fold probabilities with persistence K=3 ticks (~1.35s)
    best_op = None
    rc_curve = []
    for tau in np.linspace(0.45, 0.96, 52):
        for k_persist in (2, 3, 4):
            sr_c = fs_c = 0
            tau_sum = 0.0
            for ep, qs in oof_eps:
                streak = 0
                decided = False
                for tk, q in zip(ep["ticks"], qs):
                    if tk["d_wheel"] >= 1.5 and tk["n_views"] >= 2 and q >= tau:
                        streak += 1
                    else:
                        streak = max(0, streak - 1)
                    if streak >= k_persist:
                        decided = True
                        if tk["hit"] == 1:
                            sr_c += 1
                        else:
                            fs_c += 1
                        tau_sum += tk["t"] / 65.0
                        break
                if not decided:
                    tau_sum += 1.0
            n_e = len(oof_eps)
            sr = sr_c / n_e
            fs = fs_c / n_e
            obj = sr - 0.12 * (tau_sum / n_e)
            if k_persist == 3:
                rc_curve.append({"tau": round(float(tau), 3), "sr": round(sr, 4), "fs": round(fs, 4), "mean_t_norm": round(tau_sum / n_e, 4)})
            if fs <= 0.045:  # <= 2/48 (4.17%) strict empirical Val false-stop cap!
                if best_op is None or obj > best_op["obj"]:
                    best_op = {
                        "tau": round(float(tau), 3),
                        "k_persist": int(k_persist),
                        "val_loro_sr": round(sr * 100.0, 2),
                        "val_loro_fs": round(fs * 100.0, 2),
                        "val_loro_fs_cnt": int(fs_c),
                        "val_loro_mean_t_s": round(65.0 * tau_sum / n_e, 2),
                        "obj": round(obj, 4),
                    }

    return {
        "use_extra_feats": use_extra_feats,
        "beta": [round(float(b), 5) for b in beta_full],
        "loro_brier": round(float(np.mean(oof_brier)), 5),
        "loro_nll": round(float(np.mean(oof_nll)), 5),
        "best_op_fs_le_5pct": best_op,
        "rc_curve_k3": rc_curve,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default=str(RESULTS_DIR))
    ap.add_argument("--rf-b-offset-db", type=float, default=-17.5)
    ap.add_argument("--norm-dual-chan", type=str, default="none", choices=["none", "l1", "l2"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_json = out_dir / "val12_calibration_traces.json"
    calib_json = out_dir / "val12_stopping_calibration.json"

    t0 = time.perf_counter()
    if trace_json.exists() and not args.recompute:
        all_traces = json.loads(trace_json.read_text(encoding="utf-8"))
        print(f"[LOADED] {len(all_traces)} Val traces from {trace_json}")
    else:
        print(f"[VAL-12 CALIBRATION] Running stop-disabled traces across 12 Val rooms x 4 eps x {len(CAL_METHODS)} methods (rf_b_offset={args.rf_b_offset_db:+.1f} dB, norm_dual_chan={args.norm_dual_chan}, workers={args.workers})...")
        all_traces = []
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            futs = {ex.submit(_run_val_room_traces, rid, CAL_METHODS, float(args.rf_b_offset_db), str(args.norm_dual_chan)): rid for rid in VAL_12_IDS}
            for i, fut in enumerate(as_completed(futs), 1):
                rid, eps_t = fut.result()
                all_traces.extend(eps_t)
                print(f"  [{i}/12] Val R{rid:03d} done ({len(eps_t)} traces, elapsed={time.perf_counter()-t0:.1f}s)", flush=True)
        trace_json.write_text(json.dumps(all_traces), encoding="utf-8")
        print(f"[SAVED] {trace_json} ({len(all_traces)} traces)")

    calib_summary = {}
    print("\n================ VAL-12 (48 eps: 24 Std + 24 Hard) STOP-DISABLED REACH & LORO CALIBRATION ================")
    for m in CAL_METHODS:
        m_tr = [e for e in all_traces if e["method"] == m]
        if not m_tr:
            continue
        ever_r = 100.0 * sum(e["ever_reached"] for e in m_tr) / len(m_tr)
        ever_hard = 100.0 * sum(e["ever_reached"] for e in m_tr if e["is_hard"]) / max(1, sum(1 for e in m_tr if e["is_hard"]))
        col_cnt = sum(1 for e in m_tr if e["collisions"] > 0)
        cal_p = fit_loro_calibrator(m_tr, use_extra_feats=False)
        cal_full = fit_loro_calibrator(m_tr, use_extra_feats=True)
        calib_summary[m] = {
            "n_val_eps": len(m_tr),
            "stop_disabled_ever_reach_all_pct": round(ever_r, 2),
            "stop_disabled_ever_reach_hard_pct": round(ever_hard, 2),
            "collisions": col_cnt,
            "cal_p_only": cal_p,
            "cal_full": cal_full,
        }
        op = cal_full["best_op_fs_le_5pct"] or {}
        op_p = cal_p["best_op_fs_le_5pct"] or {}
        print(
            f"{m:13s} | ReachAll={ever_r:5.1f}% ReachHard={ever_hard:5.1f}% Coll={col_cnt:2d} | "
            f"p_only: NLL={cal_p['loro_nll']:.3f} SR@FS<=5%={op_p.get('val_loro_sr',0):5.1f}% (FS={op_p.get('val_loro_fs_cnt',0)}/48) | "
            f"full: NLL={cal_full['loro_nll']:.3f} SR@FS<=5%={op.get('val_loro_sr',0):5.1f}% (FS={op.get('val_loro_fs_cnt',0)}/48, tau={op.get('tau',0):.2f}, k={op.get('k_persist',0)}, T={op.get('val_loro_mean_t_s',0):.1f}s)"
        )

    calib_json.write_text(json.dumps(calib_summary, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {calib_json} (total elapsed={time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
