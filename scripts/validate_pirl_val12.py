"""Full-Simulator Val-12 Checkpoint Selection & STOP Threshold Calibration for PIRL-WIN (and NPRL).

Runs exact full-simulator Sionna RT 2.2.1 forced-continue episodes (`stop_threshold = 2.0`, so STOP
never prematurely alters the continuing trajectory) on the 12 Val rooms (`R34..39, R142..147`, 48 eps)
for all saved checkpoints (`actor_0p5M.onnx`, `actor_1p0M.onnx`, `actor_1p5M.onnx`, `actor_final.onnx`),
replays the exact 14 predeclared STOP thresholds `[0.01..0.95]` offline (zero leakage!), computes:
  1. Native STOP (`tau = 0.50`)
  2. Best Val-12 SR_stop (`tau_maxsr`, tie-break: min FS -> max SPL -> nearest 0.5)
  3. Matched-risk Val-12 STOP (`FS <= 4.5%`, identical constraint to calibrated Bayes stoppers!)
  4. Full Val-12 Risk-Coverage curve + diagnostic `P(STOP)` vs true geodesic distance bins
and freezes `selected_ckpt` and `stop_threshold_val12` in `manifest.json`!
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
from control.omni_safety_filter import OmniSafetyConfig
from models.baseline_pirl_win import PIRLWinController
from scripts.calibrate_stopping_val import VAL_12_IDS
from scripts.eval_ieee_cl_benchmark import (
    CACHE_DIR,
    MAX_TIME_S,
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

THRESHOLDS = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]


def _worker(args_tuple: Tuple[int, List[str], str, float]) -> Tuple[int, List[Dict]]:
    rid, ckpt_names, model_dir_str, rf_b_offset_db = args_tuple
    model_dir = Path(model_dir_str)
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

    dt = 1.0 / 60.0
    rf_period = 1.0 / 12.0
    ctrl_period = 1.0 / 15.0
    lidar_period = 1.0 / 5.5
    plan_period = 0.45
    survey_s = 2.0

    traces: List[Dict] = []
    for ep in eps:
        ep_i = int(ep["ep_idx"])
        tx_x, tx_y, tx_z, tx_yaw = tuple(ep["tx_pose"])
        rx0, ry0, ryaw0 = tuple(ep["robot_start"])
        p0_sh = p0_shifts[ep_i]
        eng.set_tx_pose(tx_x, tx_y, tx_z, tx_yaw)
        geo_field, geo_res = compute_tx_geodesic_field(spec, tx_x, tx_y)
        start_geo = query_geodesic_dist(geo_field, geo_res, rx0, ry0, tx_x, tx_y)
        seed = int(zlib.crc32(f"R{rid:03d}::{ep_i}".encode("utf-8")) & 0xFFFFF)

        for cname in ckpt_names:
            onnx_p = model_dir / f"actor_{cname}.onnx"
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
                receiver.freqs_offset_hz[receiver.sig_mask][-1], 16,
            )
            # Forced-continue (stop_threshold=2.0) to replay all STOP thresholds cleanly!
            ctrl = PIRLWinController(
                onnx_p, spec.width_x, spec.height_y, stop_threshold=2.0,
                min_travel_m=1.5, max_time_s=MAX_TIME_S, seed=seed,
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
            cmd_hist: Deque[Tuple[float, float, float]] = deque([(0.0, gimbal.commanded_body_deg, eyaw)])

            nrf = nc = nl = npl = 0.0
            vx = vy = 0.0
            strafe_phase = 0.0
            collisions = 0
            min_geo = start_geo
            ticks: List[Dict] = []

            for _ in range(int(MAX_TIME_S / dt)):
                vx, vy, _, _ = chassis.step(dt)
                gimbal.step(dt)
                st = chassis.state
                t = st.t
                if st.collided:
                    collisions += 1
                d_geo_now = query_geodesic_dist(geo_field, geo_res, st.x, st.y, tx_x, tx_y)
                if d_geo_now < min_geo:
                    min_geo = d_geo_now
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
                    ctrl.add_observation(
                        RFObservationRecord(
                            t=t, x=ex, y=ey, yaw_cw_deg=eyaw, rf_a_world_cw_deg=wrap_deg(ob + oy),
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
                    goal, sweep_c, sweep_h, _ = ctrl.plan_action_and_stop(
                        ex, ey, eyaw, t, st.wheel_dist_m, occ_mapper
                    )
                    cur_p = navigator.plan_path(occ_mapper, (ex, ey), goal)
                    if t >= survey_s:
                        ticks.append({
                            "t": round(t, 2),
                            "d_wheel": round(st.wheel_dist_m, 3),
                            "d_geo": round(d_geo_now, 3),
                            "coll": int(collisions),
                            "p_stop": round(float(ctrl.last_stop_prob), 5),
                        })

                if t >= nc:
                    nc += ctrl_period
                    if t < survey_s:
                        chassis.stop(t)
                    else:
                        bc = -math.degrees(math.atan2(goal[1] - ey, goal[0] - ex))
                        dg = math.hypot(ex - goal[0], ey - goal[1])
                        strafe_phase += ctrl_period * 1.1
                        fin = lr[np.isfinite(lr)]
                        ml = float(np.min(fin)) if len(fin) > 0 else 12.0
                        sw = (0.0, 0.0)
                        if dg > 1.0 and ml > 0.78:
                            ac = -math.radians(bc) + 0.5 * math.pi
                            amp = 0.10 * math.sin(strafe_phase)
                            sw = (amp * math.cos(ac), amp * math.sin(ac))
                        sp = 0.24 if dg < 1.2 else 0.44
                        c_vx, c_vy, c_vz, _ = navigator.compute_safe_mecanum_cmd(
                            ex, ey, eyaw, cur_p, lr, lidar.angles_body_cw_deg, bc, sp, sw, vx, vy, lsp
                        )
                        chassis.set_command(c_vx, c_vy, c_vz, t)

            traces.append({
                "room_id": rid,
                "is_hard": is_hard,
                "ep_idx": ep_i,
                "ckpt": cname,
                "start_geo": round(start_geo, 3),
                "min_geo": round(min_geo, 3),
                "ever_reached": bool(min_geo <= 1.0 and collisions == 0),
                "collisions": collisions,
                "ticks": ticks,
            })
    return rid, traces


def eval_threshold(eps: List[Dict], tau: float, min_travel_m: float = 1.5) -> Dict:
    n = len(eps)
    sr_c = fs_c = to_c = coll_c = 0
    spl_s = 0.0
    t_s = 0.0
    for ep in eps:
        decided = False
        for tk in ep["ticks"]:
            if tk["d_wheel"] >= min_travel_m and tk["p_stop"] >= tau:
                decided = True
                t_s += tk["t"]
                if tk["coll"] > 0:
                    coll_c += 1
                if tk["d_geo"] <= 1.0 and tk["coll"] == 0:
                    sr_c += 1
                    li = max(0.5, ep["start_geo"])
                    spl_s += li / max(li, tk["d_wheel"])
                elif tk["d_geo"] > 1.0:
                    fs_c += 1
                break
        if not decided:
            to_c += 1
            t_s += MAX_TIME_S
            if ep["collisions"] > 0:
                coll_c += 1
    return {
        "tau": tau,
        "sr": round(sr_c / n, 4),
        "fs": round(fs_c / n, 4),
        "fs_cnt": fs_c,
        "to": round(to_c / n, 4),
        "coll": coll_c,
        "spl": round(spl_s / n, 4),
        "mean_t_s": round(t_s / n, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, default="deployment/baselines/pirl_win")
    ap.add_argument("--ckpts", type=str, default="0p5M,1p0M,1p5M,final")
    ap.add_argument("--rf-b-offset-db", type=float, default=-17.5)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--update-manifest", action="store_true")
    args = ap.parse_args()

    model_dir = ROOT / args.model_dir
    ckpts = [c.strip() for c in args.ckpts.split(",") if (model_dir / f"actor_{c.strip()}.onnx").exists()]
    assert ckpts, f"No ONNX checkpoints found in {model_dir}"

    t0 = time.perf_counter()
    print(f"[VAL-12 PIRL] Evaluating {ckpts} from {model_dir} (rf_b_offset={args.rf_b_offset_db:+.1f} dB) on 48 full-simulator Sionna Val-12 eps...", flush=True)
    all_tr: List[Dict] = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_worker, (rid, ckpts, str(model_dir), float(args.rf_b_offset_db))): rid for rid in VAL_12_IDS}
        for i, fut in enumerate(as_completed(futs), 1):
            _, tr = fut.result()
            all_tr.extend(tr)
            if i % 4 == 0 or i == 12:
                print(f"  [{i:2d}/12] elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    summary: Dict[str, Dict] = {}
    best_ckpt = None
    best_key = None

    print("\n=== VAL-12 FULL-SIMULATOR CHECKPOINT & STOP THRESHOLD SUMMARY ===")
    for cname in ckpts:
        sub = [e for e in all_tr if e["ckpt"] == cname]
        sub_s = [e for e in sub if not e["is_hard"]]
        sub_h = [e for e in sub if e["is_hard"]]
        rch_all = 100.0 * sum(e["ever_reached"] for e in sub) / len(sub)
        rch_std = 100.0 * sum(e["ever_reached"] for e in sub_s) / len(sub_s)
        rch_hrd = 100.0 * sum(e["ever_reached"] for e in sub_h) / len(sub_h)
        coll_all = sum(1 for e in sub if e["collisions"] > 0)

        rc = [eval_threshold(sub, tau) for tau in THRESHOLDS]
        native = next(r for r in rc if abs(r["tau"] - 0.50) < 1e-6)
        # Predeclared selection rule: max SR_stop -> min FS -> max SPL -> nearest 0.5
        best_any = max(rc, key=lambda r: (r["sr"], -r["fs"], r["spl"], -abs(r["tau"] - 0.50)))
        safe_cands = [r for r in rc if r["fs"] <= 0.045]
        best_safe = max(safe_cands, key=lambda r: (r["sr"], -r["fs"], r["spl"], -abs(r["tau"] - 0.50))) if safe_cands else best_any

        # Diagnostic P(STOP) vs true geodesic distance bins
        bins = [(0.0, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 99.0)]
        p_by_d = {}
        for lo, hi in bins:
            ps = [tk["p_stop"] for e in sub for tk in e["ticks"] if lo <= tk["d_geo"] < hi]
            p_by_d[f"{lo:.0f}-{hi:.0f}m"] = round(float(np.mean(ps)), 4) if ps else 0.0

        summary[cname] = {
            "ever_reach_all_pct": round(rch_all, 2),
            "ever_reach_std_pct": round(rch_std, 2),
            "ever_reach_hard_pct": round(rch_hrd, 2),
            "coll_eps": coll_all,
            "native_0p50": native,
            "best_unconstrained": best_any,
            "best_fs_le_4p5pct": best_safe,
            "p_stop_by_geod": p_by_d,
            "rc_curve": rc,
        }
        print(
            f"  {cname:6s} | EverRch={rch_all:5.1f}% (Std {rch_std:5.1f}%, Hrd {rch_hrd:5.1f}%, Coll={coll_all}) | "
            f"Native(0.50): SR={native['sr']*100:5.1f}% FS={native['fs']*100:4.1f}% SPL={native['spl']:.3f} | "
            f"BestAny(t={best_any['tau']:.2f}): SR={best_any['sr']*100:5.1f}% FS={best_any['fs']*100:4.1f}% | "
            f"Safe<=4.5%(t={best_safe['tau']:.2f}): SR={best_safe['sr']*100:5.1f}% FS={best_safe['fs']*100:4.1f}%"
        )
        print(f"          p_stop by geod: {p_by_d}")

        # Checkpoint selection by predeclared Val-12 criterion (best_any SR -> -FS -> SPL -> EverRch)
        key = (best_any["sr"], -best_any["fs"], best_any["spl"], rch_all)
        if best_key is None or key > best_key:
            best_key = key
            best_ckpt = cname

    assert best_ckpt is not None
    print(f"\n[SELECTED CKPT] actor_{best_ckpt}.onnx (BestAny tau={summary[best_ckpt]['best_unconstrained']['tau']:.2f}, Safe<=4.5% tau={summary[best_ckpt]['best_fs_le_4p5pct']['tau']:.2f})")

    out_p = model_dir / "val12_validation.json"
    out_p.write_text(json.dumps({"selected_ckpt": best_ckpt, "checkpoints": summary}, indent=2), encoding="utf-8")

    if args.update_manifest:
        man_p = model_dir / "manifest.json"
        man = json.loads(man_p.read_text(encoding="utf-8"))
        man["selected_ckpt"] = f"actor_{best_ckpt}.onnx"
        man["stop_threshold_native"] = 0.50
        # Use best_unconstrained for primary PIRL-WIN (maximizing Val-12 SR_stop; also record safe<=4.5% tau!)
        man["stop_threshold_val12"] = float(summary[best_ckpt]["best_unconstrained"]["tau"])
        man["stop_threshold_safe_4p5pct"] = float(summary[best_ckpt]["best_fs_le_4p5pct"]["tau"])
        man["val12_summary"] = {
            "ever_reach_all_pct": summary[best_ckpt]["ever_reach_all_pct"],
            "ever_reach_hard_pct": summary[best_ckpt]["ever_reach_hard_pct"],
            "native_0p50": summary[best_ckpt]["native_0p50"],
            "best_unconstrained": summary[best_ckpt]["best_unconstrained"],
            "best_fs_le_4p5pct": summary[best_ckpt]["best_fs_le_4p5pct"],
        }
        man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
        print(f"[UPDATED] {man_p}")

    print(f"[SAVED] {out_p} (total={time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
