"""Unified, Resumable IEEE Communications Letters 7-Method Cross-Benchmark & Ablation Suite.

Evaluates 7 methods (1 analytical control + 5 peer-reviewed baselines + Proposed V3-Omni) and 5
mechanism ablations under strictly identical raw RF/LiDAR sensors, 2D LiDAR SLAM, Mecanum kinematics,
`OmniSafetyFilter`, known dual-HT5 antenna patterns, and paired `(room/building, start, TX, P0_shift)`
episodes — ZERO privileged GT pose/map/material access and ZERO absolute RF power thresholds.

Suites (`--suite`):
  - `val_smoke`   : Fast sanity + Val-only SMC check (4 Val rooms R34,R37,R142,R145 + ICASSP B01 @ 3.0 & 3.5 GHz).
  - `proc_std64`  : 16 unseen standard procedural rooms (R40..R55) x 4 eps = 64 paired eps x 7 methods (3.0 GHz).
  - `proc_hard48` : 12 unseen hard complex rooms (R148..R159) x 4 eps = 48 paired eps x 7 methods (3.0 GHz).
  - `icassp_30`   : 20 real ICASSP 2025 buildings x 4 eps = 80 paired eps x 7 methods (3.0 GHz geometry transfer).
  - `icassp_35`   : 20 real ICASSP 2025 buildings x 4 eps = 80 paired eps x 7 methods (3.5 GHz carrier transfer).
  - `ablations`   : 5 V3-Omni Table-II mechanism ablations on Hard-48 (3.0 GHz) + ICASSP-3.5 NLOS-40 (3.5 GHz).

Outputs per-room atomic JSONL checkpoints in `data/ieee_cl_results/<suite>.jsonl` (safe `--resume`!).
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import heapq
import json
import math
import multiprocessing as mp
import os
import sys
import time
import zlib
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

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
from control.omni_safety_filter import OmniSafetyConfig
from control.terminal_bayes_controller import (
    CalibratedBayesStopController,
    TerminalBayesConfig,
    TerminalBayesController,
)
from control.world_model_planner_v3_omni import ONNXSpatialEMWorldModelV3Omni, WorldModelV3OmniBelief
from models.baselines_neural_rm import NeuralRadioMapWorldModelAdapter
from models.baseline_pirl_win import PIRLWinController
from models.omni_physics import assert_omni_engine
from sim.gimbal_mecanum import MecanumChassisSim, PanGimbalSim, wrap_deg
from sim.icassp_external_scenes import ICASSP_MANIFEST_PATH, load_icassp_building_spec
from sim.lidar_sim import Lidar2DSimulator, LocalOccupancyMapper
from sim.lidar_slam import LidarScanMatcher
from sim.procedural_rooms import (
    archetype_for_room_id,
    generate_procedural_room,
    sample_diverse_episodes,
)
from sim.propagation_sionna import Sionna3GHzEngine
from sim.receiver_b210 import B210PSDReceiver, B210ReceiverConfig, ScaleInvariantRFNormalizer
from sim.scene_builder import IndoorSceneSpec

CACHE_DIR = ROOT / "data" / "scene_cache"
DEPLOY_DIR = ROOT / "deployment"
RESULTS_DIR = ROOT / "data" / "ieee_cl_results"

MAIN_7_METHODS = [
    "B3_Omni",
    "TrackerBots",
    "Ly_RSS",
    "RadioUNet_C",
    "IPP_Net",
    "TransPathNet",
    "V3_Omni",
]

ABLATION_5_METHODS = [
    "Abl_UncalStop",
    "Abl_FixedHeight",
    "Abl_GaussianLik",
    "Abl_FixedSigma",
    "Abl_NoEIG",
    "Abl_SingleChanA",
]

VAL_CALIB_PATH = RESULTS_DIR / "val12_stopping_calibration.json"
_CALIB_CACHE: Dict[str, Dict] = {}


def build_calibrated_stop(method: str, calib_path: Optional[Path] = None) -> CalibratedBayesStopController:
    """Load frozen Val-12 LORO calibrated stopping controller for this method (ZERO test peeking!)."""
    p = Path(calib_path) if calib_path is not None else VAL_CALIB_PATH
    pk = str(p.resolve())
    if pk not in _CALIB_CACHE:
        _CALIB_CACHE[pk] = json.loads(p.read_text(encoding="utf-8"))
    key = "V3_Omni" if method.startswith("Abl_") else method
    entry = _CALIB_CACHE[pk][key]["cal_full"]
    op = entry["best_op_fs_le_5pct"]
    return CalibratedBayesStopController(
        beta=tuple(entry["beta"]),
        tau=float(op["tau"]),
        k_persist=int(op["k_persist"]),
        min_travel_m=1.5,
        min_views=2,
    )

STD_16_IDS = list(range(40, 56))
HARD_12_IDS = list(range(148, 160))
VAL_4_IDS = [34, 37, 142, 145]

MAX_TIME_S = 65.0
RF_HZ = 12.0
B_MAX_RF = int(round(MAX_TIME_S * RF_HZ))  # 780 RF acquisitions budget


# ==============================================================================
# Exact Wall-Aware 8-Connected Collision-Free Geodesic Field
# ==============================================================================

def compute_tx_geodesic_field(
    spec: IndoorSceneSpec,
    tx_x: float,
    tx_y: float,
    res_m: float = 0.125,
    clearance_m: float = 0.22,
) -> Tuple[np.ndarray, float]:
    """Compute exact 8-connected collision-free geodesic distance [m] from (tx_x, tx_y) to every cell.

    Prevents wall-piercing false arrivals where Euclidean distance <= 1.0 m across a solid wall!
    """
    nx = int(math.ceil(spec.width_x / res_m))
    ny = int(math.ceil(spec.height_y / res_m))
    free = np.zeros((nx, ny), dtype=bool)
    for ix in range(nx):
        cx = (ix + 0.5) * res_m
        for iy in range(ny):
            cy = (iy + 0.5) * res_m
            if spec.is_free(cx, cy, radius=clearance_m):
                free[ix, iy] = True

    sx = int(np.clip(math.floor(tx_x / res_m), 0, nx - 1))
    sy = int(np.clip(math.floor(tx_y / res_m), 0, ny - 1))
    # Snap seed to nearest free cell if TX sits slightly closer to a wall than robot clearance
    if not free[sx, sy]:
        best_r = 1e9
        bsx, bsy = sx, sy
        for dx in range(-5, 6):
            for dy in range(-5, 6):
                qx, qy = sx + dx, sy + dy
                if 0 <= qx < nx and 0 <= qy < ny and free[qx, qy]:
                    r = dx * dx + dy * dy
                    if r < best_r:
                        best_r = r
                        bsx, bsy = qx, qy
        sx, sy = bsx, bsy
        free[sx, sy] = True

    dist = np.full((nx, ny), np.inf, dtype=np.float64)
    dist[sx, sy] = 0.0
    pq: List[Tuple[float, int, int]] = [(0.0, sx, sy)]
    d_diag = math.sqrt(2.0) * res_m
    nbrs = (
        (-1, 0, res_m), (1, 0, res_m), (0, -1, res_m), (0, 1, res_m),
        (-1, -1, d_diag), (-1, 1, d_diag), (1, -1, d_diag), (1, 1, d_diag),
    )
    while pq:
        d, x, y = heapq.heappop(pq)
        if d > dist[x, y]:
            continue
        for dx, dy, step_d in nbrs:
            nx_i, ny_i = x + dx, y + dy
            if 0 <= nx_i < nx and 0 <= ny_i < ny and free[nx_i, ny_i]:
                # Prevent diagonal corner-cutting through thin walls!
                if dx != 0 and dy != 0 and (not free[x + dx, y] or not free[x, y + dy]):
                    continue
                nd = d + step_d
                if nd < dist[nx_i, ny_i]:
                    dist[nx_i, ny_i] = nd
                    heapq.heappush(pq, (nd, nx_i, ny_i))
    return dist, res_m


def query_geodesic_dist(
    geo_field: np.ndarray,
    res_m: float,
    x: float,
    y: float,
    tx_x: float,
    tx_y: float,
) -> float:
    """Query exact wall-aware geodesic distance at (x, y); snaps within 2 cells if grazing wall margin."""
    nx, ny = geo_field.shape
    ix = int(np.clip(math.floor(x / res_m), 0, nx - 1))
    iy = int(np.clip(math.floor(y / res_m), 0, ny - 1))
    d = float(geo_field[ix, iy])
    if math.isfinite(d):
        # Smooth sub-cell accuracy right next to TX (< 0.4 m)
        euc = math.hypot(x - tx_x, y - tx_y)
        return max(euc, d) if d > 0.35 else euc
    best = float("inf")
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            qx, qy = ix + dx, iy + dy
            if 0 <= qx < nx and 0 <= qy < ny and math.isfinite(geo_field[qx, qy]):
                cand = float(geo_field[qx, qy]) + math.hypot(dx, dy) * res_m
                if cand < best:
                    best = cand
    return best if math.isfinite(best) else max(math.hypot(x - tx_x, y - tx_y), 99.0)


# ==============================================================================
# Model Registry Cache (1 ONNX session per worker process & frequency)
# ==============================================================================

_WM_CACHE: Dict[Tuple[str, float], object] = {}


def get_world_model(method: str, frequency_hz: float) -> Optional[object]:
    """Lazily instantiate & cache the frozen ONNX world model for this worker process."""
    if method in ("B3_Omni", "Ly_RSS", "TrackerBots", "PIRL_WIN", "PIRL_WIN_Native", "NPRL_WIN"):
        return None

    key = (method, round(float(frequency_hz), 1))
    if key in _WM_CACHE:
        return _WM_CACHE[key]

    if method in ("V3_Omni", "Abl_UncalStop", "Abl_FixedHeight", "Abl_GaussianLik", "Abl_NoEIG", "Abl_SingleChanA", "Abl_NoTopoReach"):
        shared_key = ("V3_Omni", round(float(frequency_hz), 1))
        if shared_key not in _WM_CACHE:
            _WM_CACHE[shared_key] = ONNXSpatialEMWorldModelV3Omni(
                DEPLOY_DIR / "v3_omni_scaled", extent_m=16.0, frequency_hz=frequency_hz
            )
        return _WM_CACHE[shared_key]

    if method == "Abl_FixedSigma":
        wm = ONNXSpatialEMWorldModelV3Omni(
            DEPLOY_DIR / "v3_omni_scaled", extent_m=16.0, frequency_hz=frequency_hz, fixed_sigma_db=5.5
        )
        _WM_CACHE[key] = wm
        return wm

    if method == "RadioUNet_C":
        wm = NeuralRadioMapWorldModelAdapter(
            DEPLOY_DIR / "baselines" / "radiounet_c.onnx",
            DEPLOY_DIR / "baselines" / "radiounet_c_manifest.json",
            extent_m=16.0, frequency_hz=frequency_hz,
        )
        _WM_CACHE[key] = wm
        return wm

    if method == "IPP_Net":
        wm = NeuralRadioMapWorldModelAdapter(
            DEPLOY_DIR / "baselines" / "ipp_net.onnx",
            DEPLOY_DIR / "baselines" / "ipp_net_manifest.json",
            extent_m=16.0, frequency_hz=frequency_hz,
        )
        _WM_CACHE[key] = wm
        return wm

    if method == "TransPathNet":
        wm = NeuralRadioMapWorldModelAdapter(
            DEPLOY_DIR / "baselines" / "transpathnet.onnx",
            DEPLOY_DIR / "baselines" / "transpathnet_manifest.json",
            extent_m=16.0, frequency_hz=frequency_hz,
        )
        _WM_CACHE[key] = wm
        return wm

    raise ValueError(f"Unknown method: {method!r}")


# ==============================================================================
# Single Closed-Loop Episode Runner (All 7 Methods + All 5 Ablations!)
# ==============================================================================

def run_single_episode(
    method: str,
    eng: Sionna3GHzEngine,
    spec: IndoorSceneSpec,
    geo_field: np.ndarray,
    geo_res: float,
    robot_start: Tuple[float, float, float],
    tx_pose: Tuple[float, float, float, float],
    p0_shift_db: float,
    frequency_hz: float,
    ep_meta: Dict,
    max_time_s: float = MAX_TIME_S,
    seed: int = 0,
    save_traj: bool = False,
    rf_b_offset_db: float = -17.5,
    calib_path: Optional[Path] = None,
    pirl_dir: Optional[Path] = None,
    norm_dual_chan: str = "none",
) -> Dict:
    """Run one closed-loop episode under identical sensors, SLAM, kinematics, and OmniSafetyFilter."""
    assert_omni_engine(eng)
    tx_x, tx_y, tx_z, tx_yaw = tx_pose
    eng.set_tx_pose(tx_x, tx_y, tx_z, tx_yaw)

    dt = 1.0 / 60.0
    rf_period = 1.0 / RF_HZ
    ctrl_period = 1.0 / 15.0
    lidar_period = 1.0 / 5.5
    plan_period = 0.45

    rx0, ry0, ryaw0 = robot_start
    start_geo_dist_m = query_geodesic_dist(geo_field, geo_res, rx0, ry0, tx_x, tx_y)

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
        cfg=B210ReceiverConfig(center_freq_hz=frequency_hz, rf_b_signal_offset_db=rf_b_offset_db),
        seed=seed,
    )
    receiver.reset_episode_randomization(randomize=False)
    receiver.ep_p0_db += p0_shift_db
    normalizer = ScaleInvariantRFNormalizer(window=48)
    sig_freqs_86 = receiver.freqs_offset_hz[receiver.sig_mask]
    sig_freqs_16 = np.linspace(sig_freqs_86[0], sig_freqs_86[-1], 16)

    # Instantiate method-specific belief / controller
    belief_b3: Optional[ScaleInvariantOmniSourceBelief] = None
    belief_v3: Optional[WorldModelV3OmniBelief] = None
    ctrl_smc: Optional[object] = None
    ctrl_pirl: Optional[PIRLWinController] = None
    term_ctrl: Optional[TerminalBayesController] = None
    cal_stop: Optional[CalibratedBayesStopController] = None
    cal_speed_cap: Optional[float] = None

    if method == "B3_Omni":
        belief_b3 = ScaleInvariantOmniSourceBelief(
            spec.width_x, spec.height_y, num_sites=768, wall_atten_db=9.0, marginalize_height=True, norm_dual_chan=norm_dual_chan, seed=seed
        )
        cal_stop = build_calibrated_stop(method, calib_path=calib_path)
    elif method == "Ly_RSS":
        ctrl_smc = LyRSSController(spec.width_x, spec.height_y, n_particles=4096, norm_dual_chan=norm_dual_chan, seed=seed)
    elif method == "TrackerBots":
        ctrl_smc = TrackerBotsController(spec.width_x, spec.height_y, n_particles=4096, norm_dual_chan=norm_dual_chan, seed=seed)
    elif method in ("PIRL_WIN", "PIRL_WIN_Native", "NPRL_WIN"):
        if pirl_dir is not None and method != "NPRL_WIN":
            p_dir = Path(pirl_dir)
        else:
            p_dir = DEPLOY_DIR / "baselines" / ("nprl_win" if method == "NPRL_WIN" else "pirl_win")
        p_man = json.loads((p_dir / "manifest.json").read_text(encoding="utf-8"))
        onnx_p = p_dir / p_man.get("selected_ckpt", "actor_final.onnx")
        tau_stop = float(p_man.get("stop_threshold_native", 0.50)) if method == "PIRL_WIN_Native" else float(p_man.get("stop_threshold_val12", 0.50))
        ctrl_pirl = PIRLWinController(
            onnx_p, spec.width_x, spec.height_y, stop_threshold=tau_stop,
            min_travel_m=1.5, max_time_s=max_time_s, seed=seed,
        )
    else:
        wm = get_world_model(method, frequency_hz)
        assert wm is not None
        belief_v3 = WorldModelV3OmniBelief(
            wm,
            spec.width_x,
            spec.height_y,
            num_global=768,
            use_active_planner=(method != "Abl_NoEIG"),
            marginalize_height=(method != "Abl_FixedHeight"),
            fixed_height_idx=1,
            use_local_refinement=True,
            lik_nu=(float("inf") if method == "Abl_GaussianLik" else 5.0),
            single_channel_a_only=(method == "Abl_SingleChanA"),
            topo_reachability_guard=(method != "Abl_NoTopoReach"),
            norm_dual_chan=norm_dual_chan,
            seed=seed,
        )
        if method == "Abl_UncalStop":
            term_ctrl = TerminalBayesController(TerminalBayesConfig())
        else:
            cal_stop = build_calibrated_stop(method, calib_path=calib_path)

    sweep_dir = +1
    sweep_center_body, sweep_half_span = clamp_gimbal_window(0.0, 110.0)
    gimbal.set_target_body_deg(sweep_center_body - sweep_half_span)

    cached_paths = eng.cache_paths_at_pose(rx0, ry0)
    last_rt_xy = (rx0, ry0)

    lidar_ranges, _ = lidar.scan(rx0, ry0, ryaw0)
    est_x, est_y, est_yaw = slam.update(occ_mapper, lidar_ranges, lidar.angles_body_cw_deg, rx0, ry0, ryaw0)
    last_scan_pose = (est_x, est_y, est_yaw)
    vx_meas, vy_meas = 0.0, 0.0
    current_path: List[Tuple[float, float]] = [(est_x, est_y)]
    fin0 = lidar_ranges[np.isfinite(lidar_ranges)]
    min_clear = float(np.min(fin0)) if len(fin0) > 0 else 12.0
    collisions = 0
    collision_events = 0
    prev_collided = False

    min_geo_dist = start_geo_dist_m
    first_reach_rf = -1
    first_reach_t = -1.0
    first_reach_dist = -1.0

    next_rf_t, next_ctrl_t, next_lidar_t, next_plan_t = 0.0, 0.0, lidar_period, 0.0
    cmd_hist: Deque[Tuple[float, float, float]] = deque([(0.0, gimbal.commanded_body_deg, est_yaw)])

    traj_xy: List[Tuple[float, float]] = [(round(rx0, 2), round(ry0, 2))] if save_traj else []
    arrival_reason = "timeout"
    stopped_autonomously = False
    survey_s = 2.0
    strafe_phase = 0.0
    goal_xy = (est_x, est_y)
    mode_xy = (est_x, est_y)
    plan_latencies_ms: List[float] = []
    t = 0.0
    rf_count = 0

    for _ in range(int(max_time_s / dt)):
        vx_meas, vy_meas, _, _ = chassis.step(dt)
        gimbal.step(dt)
        st = chassis.state
        t = st.t
        if st.collided:
            collisions += 1
            if not prev_collided:
                collision_events += 1
        prev_collided = st.collided

        d_geo_now = query_geodesic_dist(geo_field, geo_res, st.x, st.y, tx_x, tx_y)
        if d_geo_now < min_geo_dist:
            min_geo_dist = d_geo_now
        if first_reach_rf < 0 and d_geo_now <= 1.0 and collisions == 0:
            first_reach_rf = max(1, rf_count)
            first_reach_t = t
            first_reach_dist = st.wheel_dist_m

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
            fin = lidar_ranges[np.isfinite(lidar_ranges)]
            if len(fin) > 0:
                min_clear = min(min_clear, float(np.min(fin)))

        if t >= next_rf_t:
            next_rf_t += rf_period
            rf_count += 1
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
            if belief_b3 is not None:
                belief_b3.add_observation(rec)
            elif belief_v3 is not None:
                belief_v3.add_observation(rec)
            elif ctrl_smc is not None:
                ctrl_smc.add_observation(rec)
            elif ctrl_pirl is not None:
                ctrl_pirl.add_observation(rec)

            if term_ctrl is not None:
                term_ctrl.record_rf_sample(t, est_x, est_y, rec.c_a_db, rec.c_b_db)

            if save_traj and (rf_count % 3) == 0:
                traj_xy.append((round(st.x, 2), round(st.y, 2)))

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
            tp0 = time.perf_counter()

            if ctrl_smc is not None:
                ctrl_smc.update(occ_mapper)
                goal_xy, sweep_center_body, sweep_half_span, smc_stop = ctrl_smc.plan_action_and_stop(
                    est_x, est_y, est_yaw, st.wheel_dist_m, occ_mapper
                )
                bsum = ctrl_smc.summary(occ_mapper)
                mode_xy = (float(bsum["mode_x"]), float(bsum["mode_y"]))
                current_path = navigator.plan_path(occ_mapper, (est_x, est_y), goal_xy)
                plan_latencies_ms.append((time.perf_counter() - tp0) * 1e3)
                if smc_stop and t >= survey_s:
                    chassis.stop(t)
                    stopped_autonomously = True
                    arrival_reason = f"{method.lower()}_stop"
                    break
            elif ctrl_pirl is not None:
                goal_xy, sweep_center_body, sweep_half_span, pirl_stop = ctrl_pirl.plan_action_and_stop(
                    est_x, est_y, est_yaw, t, st.wheel_dist_m, occ_mapper
                )
                bsum = ctrl_pirl.summary()
                mode_xy = (float(bsum["mode_x"]), float(bsum["mode_y"]))
                current_path = navigator.plan_path(occ_mapper, (est_x, est_y), goal_xy)
                plan_latencies_ms.append((time.perf_counter() - tp0) * 1e3)
                if pirl_stop and t >= survey_s:
                    chassis.stop(t)
                    stopped_autonomously = True
                    arrival_reason = f"{method.lower()}_stop"
                    break
            else:
                is_term = (
                    ((term_ctrl is not None) and (term_ctrl.state in ("VERIFY", "HOLD")))
                    or ((cal_stop is not None) and (cal_stop.state in ("VERIFY", "HOLD")))
                )
                if belief_b3 is not None:
                    belief_b3.update_from_history(occ_mapper)
                    bsum = belief_b3.summary()
                    mode_xy = (float(bsum["mode_x"]), float(bsum["mode_y"]))
                    goal_xy = mode_xy
                    bear_cw = -math.degrees(math.atan2(goal_xy[1] - est_y, goal_xy[0] - est_x))
                    rel_b = wrap_deg(bear_cw - est_yaw)
                    sweep_center_body, sweep_half_span = clamp_gimbal_window(
                        rel_b, 110.0 if float(bsum["std_pos_m"]) > 2.2 else 72.0
                    )
                    px_p, py_p, w_p = belief_b3.posterior_2d()
                else:
                    assert belief_v3 is not None
                    belief_v3.update(occ_mapper, terminal_mode=is_term)
                    goal_xy, sweep_center_body, sweep_half_span, _ = belief_v3.plan_active_waypoint_and_gimbal(
                        est_x, est_y, est_yaw, occ_mapper
                    )
                    bsum = belief_v3.summary()
                    mode_xy = (float(bsum["mode_x"]), float(bsum["mode_y"]))
                    px_p, py_p, w_p = belief_v3.posterior_2d()

                if cal_stop is not None and t >= survey_s:
                    c_dir = cal_stop.update_plan_tick(
                        est_x, est_y, st.wheel_dist_m, px_p, py_p, w_p, mode_xy
                    )
                    cal_speed_cap = c_dir["speed_cap_mps"]
                    if c_dir["complementary_scan"]:
                        sweep_center_body, sweep_half_span = clamp_gimbal_window(0.0, 118.0)
                    if c_dir["state"] == "STOP":
                        chassis.stop(t)
                        stopped_autonomously = True
                        arrival_reason = "v3_cal_bayes_stop"
                        plan_latencies_ms.append((time.perf_counter() - tp0) * 1e3)
                        break

                if term_ctrl is not None and t >= survey_s:
                    term_ctrl.rescore_visited_safe_poses(px_p, py_p, w_p)
                    if term_ctrl.state == "VERIFY" and term_ctrl._parallax_target is not None:
                        goal_xy = term_ctrl._parallax_target

                current_path = navigator.plan_path(occ_mapper, (est_x, est_y), goal_xy)
                plan_latencies_ms.append((time.perf_counter() - tp0) * 1e3)

        if t >= next_ctrl_t:
            next_ctrl_t += ctrl_period
            if t < survey_s:
                chassis.stop(t)
            else:
                cur_fin = lidar_ranges[np.isfinite(lidar_ranges)]
                cur_min_l = float(np.min(cur_fin)) if len(cur_fin) > 0 else 12.0

                term_brake = False
                term_speed_cap: Optional[float] = cal_speed_cap
                exec_path = current_path
                exec_goal = goal_xy

                if term_ctrl is not None:
                    px_p, py_p, w_p = belief_v3.posterior_2d() if belief_v3 is not None else belief_b3.posterior_2d()
                    t_dir = term_ctrl.step(
                        t=t, dt_step=ctrl_period, robot_x=est_x, robot_y=est_y, yaw_cw_deg=est_yaw,
                        vx_body=vx_meas, vy_body=vy_meas, wheel_dist_m=st.wheel_dist_m,
                        xy_x=px_p, xy_y=py_p, xy_w=w_p, mode_xy=mode_xy,
                        next_waypoint_xy=current_path[min(4, len(current_path) - 1)] if current_path else mode_xy,
                        occ_mapper=occ_mapper, min_lidar_m=cur_min_l, rescore_visited=False,
                    )
                    if t_dir["complementary_scan"]:
                        sweep_center_body, sweep_half_span = clamp_gimbal_window(0.0, 118.0)
                    if t_dir["state"] == "STOP":
                        chassis.stop(t)
                        stopped_autonomously = True
                        arrival_reason = "v3_bayes_terminal_stop"
                        break
                    term_brake = bool(t_dir["brake"])
                    term_speed_cap = t_dir["speed_cap_mps"]
                    if t_dir["override_goal_xy"] is not None:
                        exec_goal = t_dir["override_goal_xy"]
                        exec_path = navigator.plan_path(occ_mapper, (est_x, est_y), exec_goal)

                if term_brake:
                    chassis.stop(t)
                else:
                    bear_cw = -math.degrees(math.atan2(exec_goal[1] - est_y, exec_goal[0] - est_x))
                    dist_g = math.hypot(est_x - exec_goal[0], est_y - exec_goal[1])
                    strafe_phase += ctrl_period * 1.1
                    strafe_w = (0.0, 0.0)
                    if (term_speed_cap is None) and dist_g > 1.0 and cur_min_l > 0.78:
                        ang_ccw = -math.radians(bear_cw) + 0.5 * math.pi
                        amp = 0.10 * math.sin(strafe_phase)
                        strafe_w = (amp * math.cos(ang_ccw), amp * math.sin(ang_ccw))

                    if term_speed_cap is not None:
                        sp_cap = float(term_speed_cap)
                    else:
                        sp_cap = 0.24 if dist_g < 1.2 else 0.44

                    vx, vy, vz, _ = navigator.compute_safe_mecanum_cmd(
                        est_x, est_y, est_yaw, exec_path, lidar_ranges, lidar.angles_body_cw_deg,
                        target_look_world_cw_deg=bear_cw, max_speed=sp_cap, strafe_bias_world=strafe_w,
                        vx_now=vx_meas, vy_now=vy_meas, scan_pose_xy_yaw=last_scan_pose,
                    )
                    chassis.set_command(vx, vy, vz, t)

    if save_traj:
        traj_xy.append((round(chassis.state.x, 2), round(chassis.state.y, 2)))

    euc_final = math.hypot(chassis.state.x - tx_x, chassis.state.y - tx_y)
    geo_final = query_geodesic_dist(geo_field, geo_res, chassis.state.x, chassis.state.y, tx_x, tx_y)
    slam_err = math.hypot(est_x - chassis.state.x, est_y - chassis.state.y)
    if belief_v3 is not None:
        bs = belief_v3.summary()
    elif belief_b3 is not None:
        bs = belief_b3.summary()
    elif ctrl_pirl is not None:
        bs = ctrl_pirl.summary()
    else:
        bs = ctrl_smc.summary(occ_mapper)
    est_err = math.hypot(float(bs["mode_x"]) - tx_x, float(bs["mode_y"]) - tx_y)

    # Exact Anderson-2018 & IEEE CL Metrics
    sr_stop = bool(stopped_autonomously and (geo_final <= 1.0) and (collisions == 0))
    sr_reach = bool((geo_final <= 1.0) and (collisions == 0))
    false_stop = bool(stopped_autonomously and (geo_final > 1.0))

    p_i = float(chassis.state.wheel_dist_m)
    l_i = max(0.5, float(start_geo_dist_m))
    spl_ratio = l_i / max(l_i, p_i)
    spl_stop = float(spl_ratio) if sr_stop else 0.0
    spl_reach = float(spl_ratio) if sr_reach else 0.0
    soft_spl = max(0.0, 1.0 - geo_final / l_i) * spl_ratio if collisions == 0 else 0.0

    # Zero-survivor-bias exact RF-AUC contribution in [0, 1]
    rf_auc_stop = max(0.0, float(B_MAX_RF - rf_count + 1) / float(B_MAX_RF)) if sr_stop else 0.0
    rf_auc_reach = (
        max(0.0, float(B_MAX_RF - first_reach_rf + 1) / float(B_MAX_RF))
        if (first_reach_rf > 0 and collisions == 0) else 0.0
    )

    p50_ms = float(np.percentile(plan_latencies_ms, 50)) if plan_latencies_ms else 0.0
    p95_ms = float(np.percentile(plan_latencies_ms, 95)) if plan_latencies_ms else 0.0

    out = {
        "method": method,
        "suite": ep_meta["suite"],
        "cluster_id": ep_meta["cluster_id"],
        "room": spec.name,
        "archetype": ep_meta["archetype"],
        "ep_idx": int(ep_meta["ep_idx"]),
        "difficulty": ep_meta["difficulty"],
        "frequency_ghz": round(frequency_hz * 1e-9, 2),
        "n_walls_los": int(ep_meta.get("n_walls_los", -1)),
        "start_geo_dist_m": round(start_geo_dist_m, 3),
        "p0_shift_db": round(p0_shift_db, 1),
        "robot_start": [round(rx0, 2), round(ry0, 2), round(ryaw0, 1)],
        "tx_pose": [round(tx_x, 2), round(tx_y, 2), round(tx_z, 3)],
        # Strict Anderson-2018 & IEEE CL outcomes
        "sr_stop": sr_stop,
        "sr_reach": sr_reach,
        "stopped": stopped_autonomously,
        "false_stop": false_stop,
        "reason": arrival_reason,
        "spl": round(spl_stop, 4),
        "spl_reach": round(spl_reach, 4),
        "soft_spl": round(soft_spl, 4),
        "rf_auc": round(rf_auc_stop, 4),
        "rf_auc_reach": round(rf_auc_reach, 4),
        "rf_acqs": int(rf_count),
        "first_reach_rf": int(first_reach_rf),
        "first_reach_t_s": round(first_reach_t, 2),
        "first_reach_dist_m": round(first_reach_dist, 2),
        "sim_t_s": round(t, 2),
        "wheel_dist_m": round(p_i, 2),
        "geo_final_dist_m": round(geo_final, 3),
        "euc_final_dist_m": round(euc_final, 3),
        "min_geo_dist_m": round(min_geo_dist, 3),
        "est_err_m": round(est_err, 3),
        "slam_err_m": round(slam_err, 3),
        "min_clear_m": round(min_clear, 3),
        "collisions": int(collisions),
        "collision_events": int(collision_events),
        "plan_p50_ms": round(p50_ms, 2),
        "plan_p95_ms": round(p95_ms, 2),
    }
    if save_traj:
        out["traj_xy"] = traj_xy
    return out


# ==============================================================================
# Task Builders & Parallel Worker
# ==============================================================================

def build_suite_tasks(
    suite: str,
    methods_override: Optional[List[str]] = None,
    save_all_icassp_traj: bool = False,
) -> List[Dict]:
    """Build per-room/building worker tasks so ONE Sionna RT engine is loaded per room/building!"""
    tasks: List[Dict] = []

    def add_procedural_rooms(room_ids: List[int], suite_tag: str, methods: List[str], n_eps: int = 4, save_traj_ids: set = frozenset()) -> None:
        for rid in room_ids:
            spec = generate_procedural_room(rid)
            is_hard = rid >= 100
            eps_raw = sample_diverse_episodes(
                spec,
                n_episodes=n_eps,
                seed=500_000 + rid * 31,
                min_sep_m=5.5 if is_hard else 4.5,
                min_geodesic_m=8.5 if is_hard else 5.5,
                prefer_deep_nlos=True,
            )
            p0_rng = np.random.default_rng(700_000 + rid * 19)
            p0_shifts = [float(p0_rng.uniform(-16.0, 16.0)) for _ in range(n_eps)]
            eps = []
            for k, e in enumerate(eps_raw):
                nw = int(e.get("n_walls_crossed", 0))
                eps.append({
                    "ep_idx": int(e.get("ep_idx", k)),
                    "difficulty": "nlos" if nw >= 1 else "mild",
                    "n_walls_los": nw,
                    "robot_start": list(e["robot_start"]),
                    "tx_pose": list(e["tx_pose"]),
                    "p0_shift_db": p0_shifts[k],
                })
            tasks.append({
                "source": "procedural",
                "suite": suite_tag,
                "cluster_id": f"R{rid:03d}",
                "room_id": rid,
                "archetype": archetype_for_room_id(rid),
                "frequency_hz": 3.0e9,
                "methods": methods,
                "episodes": eps,
                "save_traj": (rid in save_traj_ids),
            })

    def add_icassp_buildings(
        suite_tag: str, frequency_hz: float, methods: List[str],
        b_ids_filter: Optional[set] = None,
        difficulty_filter: Optional[str] = None,
        save_traj_bids: set = frozenset(),
    ) -> None:
        manifest = json.loads(ICASSP_MANIFEST_PATH.read_text(encoding="utf-8"))
        for b in manifest["buildings"]:
            bid = int(b["b_id"])
            if b_ids_filter is not None and bid not in b_ids_filter:
                continue
            eps = []
            for e in b["episodes"]:
                if difficulty_filter is not None and e["difficulty"] != difficulty_filter:
                    continue
                eps.append({
                    "ep_idx": int(e["ep_idx"]),
                    "difficulty": str(e["difficulty"]),
                    "n_walls_los": int(e.get("n_walls_crossed", 0)),
                    "robot_start": list(e["robot_start"]),
                    "tx_pose": list(e["tx_pose"]),
                    "p0_shift_db": float(e["p0_shift_db"]),
                })
            if not eps:
                continue
            tasks.append({
                "source": "icassp",
                "suite": suite_tag,
                "cluster_id": f"B{bid:02d}",
                "b_id": bid,
                "crop_x0": int(b["crop_x0_px"]),
                "crop_y0": int(b["crop_y0_px"]),
                "archetype": "icassp_real_building",
                "frequency_hz": float(frequency_hz),
                "methods": methods,
                "episodes": eps,
                "save_traj": (bid in save_traj_bids),
            })

    if suite == "val_smoke":
        m = methods_override or MAIN_7_METHODS
        add_procedural_rooms(VAL_4_IDS, "val_smoke_proc", m, n_eps=1)
        add_icassp_buildings("val_smoke_ic30", 3.0e9, m, b_ids_filter={1}, difficulty_filter="nlos")
        add_icassp_buildings("val_smoke_ic35", 3.5e9, m, b_ids_filter={1}, difficulty_filter="nlos")
        # Keep only 1 NLOS ep on B01 for ultra-fast smoke test
        for t in tasks:
            if t["source"] == "icassp":
                t["episodes"] = t["episodes"][:1]
    elif suite == "proc_std64":
        m = methods_override or MAIN_7_METHODS
        add_procedural_rooms(STD_16_IDS, "proc_std64", m, n_eps=4)
    elif suite == "proc_hard48":
        m = methods_override or MAIN_7_METHODS
        # Pre-select 2 representative hard rooms for trajectory visualization before seeing results
        add_procedural_rooms(HARD_12_IDS, "proc_hard48", m, n_eps=4, save_traj_ids={149, 152, 154, 158})
    elif suite == "icassp_30":
        m = methods_override or MAIN_7_METHODS
        add_icassp_buildings("icassp_30", 3.0e9, m, save_traj_bids=(set(range(1, 26)) if save_all_icassp_traj else frozenset()))
    elif suite == "icassp_35":
        m = methods_override or MAIN_7_METHODS
        # Pre-register median-difficulty external buildings (before running!) for Figure 2(c) & mosaic!
        # All 20 buildings save compact 4 Hz trajectory (~1.5 KB each -> tiny!) so mosaic has full coverage
        add_icassp_buildings("icassp_35", 3.5e9, m, save_traj_bids=set(range(1, 26)))
    elif suite == "ablations":
        m = methods_override or ABLATION_5_METHODS
        add_procedural_rooms(HARD_12_IDS, "abl_hard48", m, n_eps=4)
        add_icassp_buildings("abl_icassp35_nlos", 3.5e9, m, difficulty_filter="nlos")
    elif suite == "ablations_30":
        m = methods_override or (["Abl_NoTopoReach"] + ABLATION_5_METHODS)
        add_procedural_rooms(HARD_12_IDS, "abl_hard48", m, n_eps=4)
        add_icassp_buildings("abl_icassp30_nlos", 3.0e9, m, difficulty_filter="nlos")
    else:
        raise ValueError(f"Unknown suite: {suite!r}")

    return tasks


def _worker_run_room_task(task: Dict) -> Tuple[str, List[Dict]]:
    """Run all requested episodes x methods for ONE room/building sharing ONE loaded Sionna RT engine."""
    if task["source"] == "procedural":
        spec = generate_procedural_room(int(task["room_id"]))
    else:
        spec = load_icassp_building_spec(int(task["b_id"]), int(task["crop_x0"]), int(task["crop_y0"]))

    freq_hz = float(task["frequency_hz"])
    eng = Sionna3GHzEngine(
        spec,
        CACHE_DIR,
        tx_pose=tuple(task["episodes"][0]["tx_pose"]),
        tx_pattern="iso",
        frequency_hz=freq_hz,
        max_depth=3,
        samples_per_src=150_000,
    )

    records: List[Dict] = []
    for ep in task["episodes"]:
        tx_pose = tuple(ep["tx_pose"])
        geo_field, geo_res = compute_tx_geodesic_field(spec, tx_pose[0], tx_pose[1])
        ep_meta = {
            "suite": task["suite"],
            "cluster_id": task["cluster_id"],
            "archetype": task["archetype"],
            "ep_idx": ep["ep_idx"],
            "difficulty": ep["difficulty"],
            "n_walls_los": ep.get("n_walls_los", -1),
        }
        # Strictly deterministic paired seed across suites, processes, and frequencies!
        seed_key = f"{task['cluster_id']}::{int(ep['ep_idx'])}".encode("utf-8")
        base_seed = int(zlib.crc32(seed_key) & 0xFFFFF)
        for method in task["methods"]:
            rec = run_single_episode(
                method=method,
                eng=eng,
                spec=spec,
                geo_field=geo_field,
                geo_res=geo_res,
                robot_start=tuple(ep["robot_start"]),
                tx_pose=tx_pose,
                p0_shift_db=float(ep["p0_shift_db"]),
                frequency_hz=freq_hz,
                ep_meta=ep_meta,
                seed=base_seed,
                save_traj=bool(task.get("save_traj", False)),
                rf_b_offset_db=float(task.get("rf_b_offset_db", -17.5)),
                calib_path=Path(task["calib_path"]) if task.get("calib_path") else None,
                pirl_dir=Path(task["pirl_dir"]) if task.get("pirl_dir") else None,
                norm_dual_chan=str(task.get("norm_dual_chan", "none")),
            )
            records.append(rec)

    task_key = f"{task['suite']}::{task['cluster_id']}"
    return task_key, records


def print_suite_summary(records: List[Dict], title: str) -> None:
    if not records:
        return
    methods = sorted({r["method"] for r in records}, key=lambda m: (
        MAIN_7_METHODS.index(m) if m in MAIN_7_METHODS else (
            10 + ABLATION_5_METHODS.index(m) if m in ABLATION_5_METHODS else 99
        )
    ))
    print(f"\n=== {title} ({len(records)} episode-runs) ===")
    hdr = f"{'Method':16s} | {'N':3s} | {'SR_stop':7s} | {'SR_rch':7s} | {'SPL':6s} | {'SoftSPL':7s} | {'RF-AUC':6s} | {'FStop':6s} | {'Coll':4s} | {'TTS':5s} | {'P95ms':6s}"
    print(hdr)
    print("-" * len(hdr))
    for m in methods:
        rs = [r for r in records if r["method"] == m]
        n = len(rs)
        sr_s = 100.0 * sum(r["sr_stop"] for r in rs) / n
        sr_r = 100.0 * sum(r["sr_reach"] for r in rs) / n
        spl = float(np.mean([r["spl"] for r in rs]))
        sspl = float(np.mean([r["soft_spl"] for r in rs]))
        auc = float(np.mean([r["rf_auc"] for r in rs]))
        fs = sum(r["false_stop"] for r in rs)
        col = sum(1 for r in rs if r["collisions"] > 0)
        succ_t = [r["sim_t_s"] for r in rs if r["sr_stop"]]
        tts = float(np.mean(succ_t)) if succ_t else float("nan")
        p95 = float(np.median([r["plan_p95_ms"] for r in rs]))
        print(
            f"{m:16s} | {n:3d} | {sr_s:6.1f}% | {sr_r:6.1f}% | {spl:6.3f} | {sspl:7.3f} | "
            f"{auc:6.3f} | {fs:2d}/{n:<3d} | {col:4d} | {tts:5.1f} | {p95:6.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="IEEE CL 8-Method Cross-Benchmark & Ablation Runner")
    parser.add_argument("--suite", required=True, choices=["val_smoke", "proc_std64", "proc_hard48", "icassp_30", "icassp_35", "ablations", "ablations_30"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--rf-b-offset-db", type=float, default=-17.5)
    parser.add_argument("--calib-path", type=str, default=None)
    parser.add_argument("--pirl-dir", type=str, default=None)
    parser.add_argument("--save-traj", action="store_true")
    parser.add_argument("--norm-dual-chan", type=str, default="none", choices=["none", "l1", "l2"])
    args = parser.parse_args()

    out_jsonl = Path(args.out) if args.out else (RESULTS_DIR / f"{args.suite}.jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # Load completed `(suite, cluster_id, ep_idx, method)` keys if resuming
    done_keys = set()
    existing_records: List[Dict] = []
    if args.resume and out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            existing_records.append(r)
            done_keys.add((r["suite"], r["cluster_id"], int(r["ep_idx"]), r["method"]))
        print(f"[RESUME] Loaded {len(existing_records)} existing records from {out_jsonl}")
    elif out_jsonl.exists() and not args.resume:
        out_jsonl.unlink()

    all_tasks = build_suite_tasks(args.suite, methods_override=args.methods, save_all_icassp_traj=bool(args.save_traj))
    for task in all_tasks:
        task["rf_b_offset_db"] = float(args.rf_b_offset_db)
        task["norm_dual_chan"] = str(args.norm_dual_chan)
        if args.calib_path:
            task["calib_path"] = str(Path(args.calib_path).resolve())
        if args.pirl_dir:
            task["pirl_dir"] = str(Path(args.pirl_dir).resolve())
    # Filter out already completed `(ep, method)` pairs at task level
    pending_tasks: List[Dict] = []
    for task in all_tasks:
        # Check if ALL (ep, method) in this task are done
        rem_eps = []
        for ep in task["episodes"]:
            if any((task["suite"], task["cluster_id"], int(ep["ep_idx"]), m) not in done_keys for m in task["methods"]):
                rem_eps.append(ep)
        if rem_eps:
            t_copy = dict(task)
            t_copy["episodes"] = rem_eps
            # Also narrow methods if all remaining eps share the same missing subset
            rem_methods = [
                m for m in task["methods"]
                if any((task["suite"], task["cluster_id"], int(ep["ep_idx"]), m) not in done_keys for ep in rem_eps)
            ]
            t_copy["methods"] = rem_methods
            pending_tasks.append(t_copy)

    total_eps_todo = sum(len(t["episodes"]) * len(t["methods"]) for t in pending_tasks)
    print(f"[SUITE={args.suite}] {len(pending_tasks)} room/building tasks ({total_eps_todo} episode-runs) with {args.workers} workers -> {out_jsonl}")

    t0 = time.perf_counter()
    new_records: List[Dict] = []

    if pending_tasks:
        if args.workers <= 1:
            for idx, task in enumerate(pending_tasks, 1):
                tkey, recs = _worker_run_room_task(task)
                with out_jsonl.open("a", encoding="utf-8") as f:
                    for r in recs:
                        k = (r["suite"], r["cluster_id"], int(r["ep_idx"]), r["method"])
                        if k not in done_keys:
                            f.write(json.dumps(r) + "\n")
                            done_keys.add(k)
                            new_records.append(r)
                dt_s = time.perf_counter() - t0
                print(f"  [{idx}/{len(pending_tasks)}] {tkey} done (+{len(recs)} runs, elapsed={dt_s:.1f}s)", flush=True)
        else:
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
                futs = {ex.submit(_worker_run_room_task, t): t for t in pending_tasks}
                done_cnt = 0
                for fut in as_completed(futs):
                    tkey, recs = fut.result()
                    done_cnt += 1
                    with out_jsonl.open("a", encoding="utf-8") as f:
                        for r in recs:
                            k = (r["suite"], r["cluster_id"], int(r["ep_idx"]), r["method"])
                            if k not in done_keys:
                                f.write(json.dumps(r) + "\n")
                                done_keys.add(k)
                                new_records.append(r)
                    dt_s = time.perf_counter() - t0
                    print(f"  [{done_cnt}/{len(pending_tasks)}] {tkey} done (+{len(recs)} runs, elapsed={dt_s:.1f}s)", flush=True)

    all_records = existing_records + new_records
    # Print summary grouped by sub-suite if multiple sub-suites exist
    sub_suites = sorted({r["suite"] for r in all_records})
    for ss in sub_suites:
        print_suite_summary([r for r in all_records if r["suite"] == ss], f"Suite {ss}")
    print(f"\n[DONE] Suite {args.suite} finished in {time.perf_counter() - t0:.1f}s -> {out_jsonl}")


if __name__ == "__main__":
    main()
