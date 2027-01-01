"""100% Real-Robot-Isomorphic Mock 8080 HTTP + WebSocket v2 Server backed by Sionna RT 2.2.1.

Strictly satisfies all 8 invariants required for zero-modification drop-in execution of the live
robot client (`homing.py`, `console_scan.py`, `motion.py`, `rftrace.py`) AND cleanly exposes
an auxiliary `/api/sim/lidar` endpoint for our RF + 2D LiDAR World Model clients.

Usage:
    .venv-rt/bin/python interfaces/mock_8080_server.py --port 8080 --mode mock --scene complex_indoor_nlos
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import tornado.ioloop
import tornado.web
import tornado.websocket

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim.gimbal_mecanum import MecanumChassisSim, PanGimbalSim, s1_to_body_deg, wrap_deg
from sim.lidar_sim import Lidar2DSimulator
from sim.procedural_rooms import generate_procedural_room
from sim.propagation_sionna import DualAntennaGeometry, Sionna3GHzEngine
from sim.receiver_b210 import B210PSDReceiver
from sim.scene_builder import (
    IndoorSceneSpec,
    build_complex_indoor_nlos_scene,
    build_corridor_los_scene,
)

CACHE_DIR = ROOT / "data" / "scene_cache"

# Rosmaster X3 Mecanum encoder calibration (~3400 ticks/m, wheelbase half-sum Lx+Ly ~ 0.19 m)
TICKS_PER_METER = 3400.0
MECANUM_GEOM_SUM_M = 0.19


class Sim8080Core:
    """Thread/event-loop stateful digital twin matching real Jetson `rf_radar_console` v2 + live deltas."""

    def __init__(
        self,
        spec: IndoorSceneSpec,
        mode: str = "mock",
        p0_shift_db: float = 0.0,
        seed: int = 42,
    ):
        self.mode = mode  # "mock" (default for `python3 homing.py`) or "live" (`--live`)
        self.spec = spec
        self.seed = seed
        self.p0_shift_db = float(p0_shift_db)

        self.eng = Sionna3GHzEngine(
            spec,
            CACHE_DIR,
            max_depth=3,
            samples_per_src=200_000,
            refraction=True,
            diffraction=False,
            geom=DualAntennaGeometry(),
        )
        self.receiver = B210PSDReceiver(seed=seed)
        self.sig_freqs_86 = self.receiver.freqs_offset_hz[self.receiver.sig_mask]
        self.sig_freqs_16 = np.linspace(self.sig_freqs_86[0], self.sig_freqs_86[-1], 16)

        # Control lease & safety state
        self.owner_session_id: Optional[str] = None
        self.seen_requests: Set[Tuple[str, str]] = set()
        self.estop_latched: bool = False
        self.stop_status: str = "idle"
        self.ws_clients: Set["ConsoleWSHandler"] = set()
        self.sweeps_archive: List[Dict[str, Any]] = []

        self.reset_episode(spec=spec, p0_shift_db=p0_shift_db, seed=seed)

    def reset_episode(
        self,
        spec: Optional[IndoorSceneSpec] = None,
        tx_pose: Optional[Tuple[float, float, float, float]] = None,
        robot_start: Optional[Tuple[float, float, float]] = None,
        p0_shift_db: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        if spec is not None and spec.name != self.spec.name:
            self.spec = spec
            self.eng = Sionna3GHzEngine(
                spec, CACHE_DIR, max_depth=3, samples_per_src=200_000,
                refraction=True, diffraction=False, geom=DualAntennaGeometry(),
            )
        if tx_pose is not None:
            self.eng.set_tx_pose(*tx_pose)
        else:
            self.eng.set_tx_pose(*self.spec.default_tx_pose)

        if p0_shift_db is not None:
            self.p0_shift_db = float(p0_shift_db)
        if seed is not None:
            self.seed = int(seed)

        rx0, ry0, ryaw0 = robot_start if robot_start is not None else self.spec.default_robot_start
        self.chassis = MecanumChassisSim(
            rx0, ry0, ryaw0,
            collision_fn=self.spec.is_free,
            collision_radius_m=0.28,
            ttl_s=0.320,
            seed=self.seed,
        )
        self.gimbal = PanGimbalSim(fast_aim=False, s1_init=97, backlash_deg=1.5)
        self.s2_commanded = 45
        self.s2_target = 45
        self.gimbal_moving = False

        # Invariant #4: heading_offset_deg stays CONSTANT during `chassis/drive`!
        # Only modified by explicit `POST /api/chassis/turn`.
        self.heading_offset_deg_const: float = 0.0

        # Active sweep/monitor state
        self.state: str = "IDLE"
        self.rf_state: str = "idle"
        self.gain_db: float = 40.0
        self.gain_b_db: float = 40.0
        self.active_sweep_id: Optional[str] = None
        self.active_sweep_mode: Optional[str] = None
        self.active_config: Optional[Dict[str, Any]] = None
        self.sweep_start_mono: float = 0.0

        # Turn operation state
        self.turn_active: bool = False
        self.turn_target_deg: float = 0.0
        self.turn_progress_deg: float = 0.0
        self.turn_direction: int = 1

        # Telemetry freshness & encoder cumulative counts
        now_m = time.monotonic()
        self.last_imu_mono = now_m
        self.last_gyro_z = 0.0
        self.last_speed_report = {"stamp": now_m, "values": [0.0, 0.0, 0.0]}
        self.encoder_ticks_f = np.zeros(4, dtype=np.float64)
        self.last_encoder_report = {"stamp": now_m, "values": [0, 0, 0, 0]}

        # Receiver calibration & L1 Sionna path cache
        self.receiver.reset_episode_randomization(randomize=False)
        self.receiver.ep_p0_db += self.p0_shift_db
        self.cached_paths = self.eng.cache_paths_at_pose(rx0, ry0)
        self.last_rt_xy = (rx0, ry0)

        # Auxiliary LiDAR simulator (NOT placed into real 8080 telemetry!)
        self.lidar = Lidar2DSimulator(self.spec.lidar_segments(), seed=self.seed)
        self.last_lidar_ranges, self.last_lidar_pts = self.lidar.scan(rx0, ry0, ryaw0)
        self.last_lidar_mono = now_m

        self.estop_latched = False
        self.stop_status = "idle"
        self.drive_deadline_mono = 0.0
        return {
            "scene": self.spec.name,
            "robot_start": [rx0, ry0, ryaw0],
            "tx_pose": list(self.eng.tx_pose),
            "p0_shift_db": self.p0_shift_db,
        }

    # --- Invariant #4 exact az_deg formula ---
    def current_az_deg(self) -> float:
        return (0.0 + (-1.5) * (self.gimbal.s1_commanded - 97) + self.heading_offset_deg_const) % 360.0

    def target_az_deg(self) -> float:
        return (0.0 + (-1.5) * (self.gimbal.s1_target - 97) + self.heading_offset_deg_const) % 360.0

    def is_active_telemetry(self) -> bool:
        st = self.chassis.state
        moving_chassis = (abs(st.vx) > 1e-4) or (abs(st.vy) > 1e-4) or (abs(st.vz) > 1e-4)
        return (
            self.active_sweep_id is not None
            or self.gimbal_moving
            or moving_chassis
            or self.turn_active
            or self.state != "IDLE"
        )

    def build_telemetry(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        now_m = time.monotonic()
        st = self.chassis.state
        wd_rem_ms = max(0, int(round((self.drive_deadline_mono - now_m) * 1000.0))) if self.drive_deadline_mono > now_m else 0
        imu_age_ms = max(0, int(round((now_m - self.last_imu_mono) * 1000.0)))
        owned = (self.owner_session_id is not None) and (
            session_id is None or self.owner_session_id == session_id
        )
        observers = max(0, len(self.ws_clients) - (1 if self.owner_session_id else 0))

        return {
            "state": self.state,
            "mode": self.mode,
            "battery_v": 11.82,
            "safety": {
                "owner_session_id": self.owner_session_id,
                "control_owned": owned,
                "observer_count": observers,
                "estop_latched": self.estop_latched,
                "watchdog_remaining_ms": wd_rem_ms,
                "stop_status": self.stop_status,
            },
            "hardware": {
                "usrp_ready": True,
                "chassis_ready": True,
                "gimbal_ready": True,
            },
            "gimbal": {
                "s1_commanded": int(self.gimbal.s1_commanded),
                "s2_commanded": int(self.s2_commanded),
                "s1_target": int(self.gimbal.s1_target),
                "s2_target": int(self.s2_target),
                "az_deg": round(self.current_az_deg(), 2),
                "moving": bool(self.gimbal_moving),
                "position_verified": False,
            },
            "chassis": {
                "vx": round(float(st.vx), 4),
                "vy": round(float(st.vy), 4),
                "vz": round(float(st.vz), 4),
                "gyro_z_rad_s": round(float(self.last_gyro_z), 5),
                "imu_age_ms": imu_age_ms,
                "heading_offset_deg": round(float(self.heading_offset_deg_const), 3),
                "turn_active": bool(self.turn_active),
                "turn_target_deg": round(float(self.turn_target_deg), 2),
                "turn_progress_deg": round(float(self.turn_progress_deg), 2),
                "turn_residual_deg": round(float(max(0.0, abs(self.turn_target_deg) - abs(self.turn_progress_deg))), 2),
                "speed_report": dict(self.last_speed_report),
                "encoder_report": dict(self.last_encoder_report),
            },
            "rf": {
                "state": self.rf_state,
                "center_hz": int(self.receiver.cfg.center_freq_hz),
                "actual_sample_rate_hz": int(self.receiver.cfg.sample_rate_hz),
                "usable_span_mhz": round(216.0 * (self.receiver.cfg.sample_rate_hz / 256.0) * 1e-6, 4),
                "gain_db": int(self.gain_db),
                "gain_b_db": int(self.gain_b_db),
                "dual_channel": True,
                "antenna_port": "RX2",
                "overflow_count": 0,
            },
            "sweep": {
                "active": self.active_sweep_id is not None,
                "sweep_id": self.active_sweep_id,
                "mode": self.active_sweep_mode,
                "phase": self.state,
                "band_id": self.active_config["band_id"] if self.active_config else None,
                "band_label": self.active_config["label"] if self.active_config else None,
                "band_index": 1 if self.active_config else 0,
                "band_total": 1 if self.active_config else 0,
                "progress": 0.0,
                "eta_s": 0.0,
                "message": "monitoring" if self.active_sweep_id else "",
            },
        }

    def build_snapshot(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        return {
            "telemetry": self.build_telemetry(session_id),
            "calib": {
                "s1_ref": 97,
                "s2_horiz": 45,
                "rf_a_at_ref_deg_cw": 0.0,
                "rf_b_offset_deg_cw": 180.0,
                "deg_per_unit_cw": -1.5,
                "s1_safe_min": 0,
                "s1_safe_max": 180,
                "s2_safe_min": 15,
                "s2_safe_max": 120,
                "rf_a_port": "RX2",
            },
            "presets": [
                {"id": "d1_3ghz", "label": "D1 3GHz", "center_hz": 3000000000, "default": True},
                {"id": "b24_ch11", "label": "2.4G Wi-Fi Ch11", "center_hz": 2462000000, "default": False},
            ],
            "active_spectrum_config": self.active_config,
            "latest_radar": None,
            "faults": [],
        }

    def step_physics(self, dt: float) -> None:
        """Advance chassis, watchdog, gimbal stepper, encoders, IMU, and LiDAR at ~100 Hz."""
        now_m = time.monotonic()

        # Check drive watchdog
        if self.drive_deadline_mono > 0.0 and now_m > self.drive_deadline_mono:
            self.chassis.stop(self.chassis.state.t)
            self.drive_deadline_mono = 0.0
            self.stop_status = "watchdog_stopped"

        # Handle explicit `POST /api/chassis/turn`
        if self.turn_active:
            rem = abs(self.turn_target_deg) - abs(self.turn_progress_deg)
            if rem <= 1.5:
                self.chassis.stop(self.chassis.state.t)
                self.turn_active = False
                if self.state == "TURNING_MANUAL":
                    self.state = "IDLE"
            else:
                # direction=+1 means CW -> vz < 0; direction=-1 means CCW -> vz > 0
                vz_cmd = -self.turn_direction * min(0.85, max(0.30, 0.03 * rem))
                self.chassis.set_command(0.0, 0.0, vz_cmd, self.chassis.state.t)

        vx_m, vy_m, vz_m, gyro_z = self.chassis.step(dt)
        self.gimbal.step(dt)
        self.gimbal_moving = (self.gimbal.s1_commanded != self.gimbal.s1_target) or (self.s2_commanded != self.s2_target)

        if self.turn_active:
            dyaw_cw = -math.degrees(gyro_z * dt)
            self.turn_progress_deg += dyaw_cw
            self.heading_offset_deg_const = wrap_deg(self.heading_offset_deg_const + dyaw_cw)

        # Realistic 4-wheel Mecanum cumulative encoder ticks (forward increments all 4; turn increments opposing pairs!)
        # Wheel linear speeds: FL = vx - vy - L*vz, FR = vx + vy + L*vz, RL = vx + vy - L*vz, RR = vx - vy + L*vz
        L = MECANUM_GEOM_SUM_M
        w_vel = np.array([
            vx_m - vy_m - L * vz_m,
            vx_m + vy_m + L * vz_m,
            vx_m + vy_m - L * vz_m,
            vx_m - vy_m + L * vz_m,
        ], dtype=np.float64)
        self.encoder_ticks_f += w_vel * dt * TICKS_PER_METER

        self.last_imu_mono = now_m
        self.last_gyro_z = gyro_z
        self.last_speed_report = {
            "stamp": now_m,
            "values": [round(vx_m, 4), round(vy_m, 4), round(vz_m, 4)],
        }
        self.last_encoder_report = {
            "stamp": now_m,
            "values": [int(round(v)) for v in self.encoder_ticks_f],
        }

        # Refresh L1 Sionna RT path cache when chassis moves >= 6 cm
        st = self.chassis.state
        if math.hypot(st.x - self.last_rt_xy[0], st.y - self.last_rt_xy[1]) >= 0.06:
            self.cached_paths = self.eng.cache_paths_at_pose(st.x, st.y)
            self.last_rt_xy = (st.x, st.y)

        # Refresh auxiliary RPLIDAR A1 scan at ~5.5 Hz
        if now_m - self.last_lidar_mono >= (1.0 / 5.5):
            self.last_lidar_ranges, self.last_lidar_pts = self.lidar.scan(st.x, st.y, st.yaw_cw_deg)
            self.last_lidar_mono = now_m

    def synthesize_ws_spectrum_frame(self) -> Dict[str, Any]:
        """Produce a real-car-identical 12 Hz `spectrum_frame` data payload using lagged physical angle."""
        st = self.chassis.state
        phys_body = self.gimbal.physical_body_deg()
        phys_world_cw = wrap_deg(phys_body + st.yaw_cw_deg)
        h_a, h_b = self.eng.eval_gimbal_from_cache(self.cached_paths, st.x, st.y, phys_world_cw, self.sig_freqs_16)
        psd = self.receiver.synthesize_psd_frame(h_a, h_b, subcarrier_offsets_hz=self.sig_freqs_16)

        psd_a = psd["psd_a_db"]
        psd_b = psd["psd_b_db"]
        nf_a = round(float(psd["ref_a_db"]), 1)
        nf_b = round(float(psd["ref_b_db"]), 1)
        pk_idx_a = int(np.argmax(psd_a))
        pk_a = round(float(psd_a[pk_idx_a]), 1)
        pk_b = round(float(np.max(psd_b)), 1)
        pk_freq_mhz = round(float(self.receiver.freqs_mhz[pk_idx_a]), 7)

        return {
            "config_id": self.active_config["config_id"] if self.active_config else "cfg_none",
            "band_id": self.active_config["band_id"] if self.active_config else "d1",
            "pass": "monitor",
            "az_deg": round(self.current_az_deg(), 2),  # Invariant #4: live commanded S1 + const heading_offset!
            "psd_db": [round(float(x), 1) for x in psd_a],
            "noise_floor_db": nf_a,
            "peak_db": pk_a,
            "peak_snr_db": round(pk_a - nf_a, 1),
            "peak_freq_mhz": pk_freq_mhz,
            "psd_b_db": [round(float(x), 1) for x in psd_b],
            "noise_floor_b_db": nf_b,
            "peak_b_db": pk_b,
            "peak_b_snr_db": round(pk_b - nf_b, 1),
        }

    def start_sweep(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        if self.estop_latched:
            return 409, {"code": "ESTOP_LATCHED", "message": "E-stop latched", "retryable": False}
        if self.active_sweep_id is not None:
            return 409, {"code": "SWEEP_BUSY", "message": "Sweep already active", "retryable": True}

        mode = str(payload.get("mode", "monitor"))
        fs = int(payload.get("sample_rate_hz", 10_000_000))
        gain_a = float(payload.get("gain_db", 40.0))
        gain_b = float(payload.get("gain_b_db", gain_a))
        bands = payload.get("bands", [])
        if mode not in ("monitor", "front_180", "dual_360", "full_360"):
            return 400, {"code": "INVALID_ARGUMENT", "message": f"Unsupported mode {mode}", "retryable": False}
        if fs not in (10_000_000, 20_000_000, 28_000_000):
            return 422, {"code": "UNSUPPORTED_RF_CONFIG", "message": f"Unsupported fs {fs}", "retryable": False}
        if not (20.0 <= gain_a <= 70.0 and 20.0 <= gain_b <= 70.0):
            return 422, {"code": "UNSUPPORTED_RF_CONFIG", "message": "gain must be in [20, 70]", "retryable": False}
        if not isinstance(bands, list) or len(bands) == 0 or (mode == "monitor" and len(bands) != 1):
            return 400, {"code": "INVALID_ARGUMENT", "message": "monitor mode requires exactly 1 band", "retryable": False}

        band = bands[0]
        center_hz = float(band.get("center_hz", 3_000_000_000))
        band_id = str(band.get("id", "d1"))
        label = str(band.get("label", "D1 3GHz"))

        sweep_id = f"sw_{uuid.uuid4().hex[:10]}"
        cfg_id = f"cfg_{uuid.uuid4().hex[:8]}"

        # Exact 216-bin frequency axis formula: (fc + (k - 108) * (fs / 256)) / 1e6, k=0..215
        ks = np.arange(216, dtype=np.float64)
        freqs_mhz = ((center_hz + (ks - 108.0) * (fs / 256.0)) * 1e-6).tolist()
        ppi_freqs_mhz = [0.5 * (freqs_mhz[2 * i] + freqs_mhz[2 * i + 1]) for i in range(108)]

        self.active_sweep_id = sweep_id
        self.active_sweep_mode = mode
        self.gain_db = gain_a
        self.gain_b_db = gain_b
        self.state = "MONITORING" if mode == "monitor" else "SWEEPING_FRONT"
        self.rf_state = "streaming"
        self.sweep_start_mono = time.monotonic()
        self.active_config = {
            "config_id": cfg_id,
            "band_id": band_id,
            "label": label,
            "center_hz": center_hz,
            "actual_sample_rate_hz": float(fs),
            "gain_db": gain_a,
            "gain_b_db": gain_b,
            "dual_channel": True,
            "usable_span_mhz": round(216.0 * (fs / 256.0) * 1e-6, 4),
            "freqs_mhz": freqs_mhz,
            "ppi_freqs_mhz": ppi_freqs_mhz,
        }
        self.broadcast("spectrum_config", self.active_config)
        return 202, {"op_id": sweep_id, "sweep_id": sweep_id}

    def stop_sweep(self, status: str = "aborted", message: str = "stopped") -> None:
        if self.active_sweep_id is None:
            return
        sid = self.active_sweep_id
        mode = self.active_sweep_mode or "monitor"
        dur = max(0.0, time.monotonic() - self.sweep_start_mono)
        complete_data = {
            "sweep_id": sid,
            "status": status,
            "mode": mode,
            "turn_measured_deg": 0.0,
            "return_residual_deg": 0.0,
            "bands_completed": 1 if status == "completed" else 0,
            "duration_s": round(dur, 3),
            "archive_available": False,
            "message": message,
        }
        self.broadcast("sweep_complete", complete_data, override_sweep_id=sid)
        self.sweeps_archive.append(complete_data)
        self.active_sweep_id = None
        self.active_sweep_mode = None
        self.active_config = None
        self.rf_state = "idle"
        if not self.estop_latched:
            self.state = "IDLE"

    def broadcast(self, msg_type: str, data: Dict[str, Any], override_sweep_id: Optional[str] = None) -> None:
        sw_id = override_sweep_id if override_sweep_id is not None else self.active_sweep_id
        for client in list(self.ws_clients):
            client.send_envelope(msg_type, data, sweep_id=sw_id)

    def broadcast_telemetry(self) -> None:
        for client in list(self.ws_clients):
            client.send_envelope(
                "telemetry",
                self.build_telemetry(session_id=client.session_id),
                sweep_id=self.active_sweep_id,
            )

    def handle_session_disconnect(self, sid: str) -> None:
        if self.owner_session_id == sid:
            self.owner_session_id = None
            self.chassis.stop(self.chassis.state.t)
            self.drive_deadline_mono = 0.0
            self.gimbal.set_target_s1(self.gimbal.s1_commanded)
            self.gimbal_moving = False
            self.stop_sweep(status="aborted", message="owner_ws_disconnected")


# ---------------------------------------------------------------------------
# Tornado HTTP & WebSocket Handlers
# ---------------------------------------------------------------------------

class BaseAPIHandler(tornado.web.RequestHandler):
    def initialize(self, core: Sim8080Core) -> None:
        self.core = core

    def _req_id(self) -> str:
        return self.request.headers.get("X-Request-Id") or f"req_{uuid.uuid4().hex[:10]}"

    def _session_id(self) -> Optional[str]:
        sid = self.request.headers.get("X-Session-Id")
        if sid is None:
            return None
        sid = sid.strip()
        if not (1 <= len(sid) <= 128) or not sid.isprintable():
            return None
        return sid

    def _json_body(self) -> Dict[str, Any]:
        if not self.request.body:
            return {}
        try:
            data = json.loads(self.request.body.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def ok_json(self, extra: Dict[str, Any], status: int = 200, req_id: Optional[str] = None) -> None:
        self.set_status(status)
        self.set_header("Content-Type", "application/json")
        out = {"ok": True, "request_id": req_id or self._req_id()}
        out.update(extra)
        self.finish(json.dumps(out))

    def err_json(self, status: int, code: str, message: str, retryable: bool = False, req_id: Optional[str] = None) -> None:
        self.set_status(status)
        self.set_header("Content-Type", "application/json")
        self.finish(json.dumps({
            "ok": False,
            "request_id": req_id or self._req_id(),
            "error": {"code": code, "message": message, "retryable": retryable},
        }))

    def check_session_and_dedup(self, require_owner: bool = True) -> Optional[Tuple[str, str]]:
        req_id = self._req_id()
        sid = self._session_id()
        if sid is None:
            self.err_json(400, "INVALID_ARGUMENT", "Missing or invalid X-Session-Id header", req_id=req_id)
            return None
        raw_req_id = self.request.headers.get("X-Request-Id")
        if raw_req_id:
            key = (sid, raw_req_id)
            if key in self.core.seen_requests:
                self.err_json(409, "DUPLICATE_REQUEST", "Duplicate X-Request-Id", req_id=req_id)
                return None
            self.core.seen_requests.add(key)
        if require_owner and self.core.owner_session_id != sid:
            self.err_json(403, "CONTROL_NOT_OWNED", "Control lease not owned by session", req_id=req_id)
            return None
        return sid, req_id


class HealthHandler(BaseAPIHandler):
    def get(self) -> None:
        self.set_header("Content-Type", "application/json")
        self.finish(json.dumps({"ok": True, "v": 2, "mode": self.core.mode, "python": sys.version.split()[0]}))


class StatusHandler(BaseAPIHandler):
    def get(self) -> None:
        sid = self._session_id()
        self.set_header("Content-Type", "application/json")
        # Exact snapshot object (NO outer ok/request_id wrapper per spec 2.2!)
        self.finish(json.dumps(self.core.build_snapshot(session_id=sid)))


class ControlClaimHandler(BaseAPIHandler):
    def post(self) -> None:
        res = self.check_session_and_dedup(require_owner=False)
        if res is None:
            return
        sid, req_id = res
        body = self._json_body()
        force = bool(body.get("force", False))
        if self.core.owner_session_id is not None and self.core.owner_session_id != sid and not force:
            self.err_json(403, "CONTROL_NOT_OWNED", "Control owned by another session", req_id=req_id)
            return
        self.core.owner_session_id = sid
        self.ok_json({"control_owned": True, "owner_session_id": sid}, req_id=req_id)


class ControlReleaseHandler(BaseAPIHandler):
    def post(self) -> None:
        res = self.check_session_and_dedup(require_owner=False)
        if res is None:
            return
        sid, req_id = res
        if self.core.owner_session_id == sid:
            self.core.owner_session_id = None
        self.ok_json({"control_owned": False}, req_id=req_id)


class SweepStartHandler(BaseAPIHandler):
    def post(self) -> None:
        res = self.check_session_and_dedup(require_owner=True)
        if res is None:
            return
        _, req_id = res
        code, data = self.core.start_sweep(self._json_body())
        if code == 202:
            self.ok_json(data, status=202, req_id=req_id)
        else:
            self.err_json(code, data["code"], data["message"], data.get("retryable", False), req_id=req_id)


class SweepStopHandler(BaseAPIHandler):
    def post(self) -> None:
        res = self.check_session_and_dedup(require_owner=True)
        if res is None:
            return
        _, req_id = res
        self.core.stop_sweep(status="aborted", message="client_stop")
        self.ok_json({}, req_id=req_id)


class GimbalSetHandler(BaseAPIHandler):
    def post(self) -> None:
        res = self.check_session_and_dedup(require_owner=True)
        if res is None:
            return
        _, req_id = res
        body = self._json_body()
        if "s1" not in body and "s2" not in body:
            self.err_json(400, "INVALID_ARGUMENT", "Must specify s1 or s2", req_id=req_id)
            return
        smooth = bool(body.get("smooth", True))
        fast_aim = bool(body.get("fast_aim", False))  # [live delta] default False

        if "s1" in body:
            s1 = int(body["s1"])
            if not (0 <= s1 <= 180):
                self.err_json(422, "GIMBAL_LIMIT", f"s1={s1} outside [0, 180]", req_id=req_id)
                return
            self.core.gimbal.fast_aim = fast_aim
            self.core.gimbal.step_delay_s = 0.010 if fast_aim else 0.022
            self.core.gimbal.lag_s = 0.110 if fast_aim else 0.120
            if smooth:
                self.core.gimbal.set_target_s1(s1)
            else:
                self.core.gimbal.s1_target = s1
                self.core.gimbal.s1_commanded = s1

        if "s2" in body:
            s2 = int(body["s2"])
            if not (15 <= s2 <= 120):
                self.err_json(422, "GIMBAL_LIMIT", f"s2={s2} outside [15, 120]", req_id=req_id)
                return
            self.core.s2_target = s2
            self.core.s2_commanded = s2

        self.core.gimbal_moving = self.core.gimbal.s1_commanded != self.core.gimbal.s1_target
        self.ok_json({
            "s1_target": int(self.core.gimbal.s1_target),
            "s2_target": int(self.core.s2_target),
            "az_target_deg": round(self.core.target_az_deg(), 2),
        }, req_id=req_id)


class GimbalStopHandler(BaseAPIHandler):
    def post(self) -> None:
        res = self.check_session_and_dedup(require_owner=True)
        if res is None:
            return
        _, req_id = res
        self.core.gimbal.set_target_s1(self.core.gimbal.s1_commanded)
        self.core.gimbal_moving = False
        self.ok_json({}, req_id=req_id)


class GimbalHomeHandler(BaseAPIHandler):
    def post(self) -> None:
        res = self.check_session_and_dedup(require_owner=True)
        if res is None:
            return
        _, req_id = res
        self.core.gimbal.set_target_s1(97)
        self.core.s2_target = 45
        self.core.s2_commanded = 45
        self.core.gimbal_moving = self.core.gimbal.s1_commanded != 97
        self.ok_json({"s1_target": 97, "s2_target": 45, "az_target_deg": round(self.core.target_az_deg(), 2)}, req_id=req_id)


class ChassisDriveHandler(BaseAPIHandler):
    def post(self) -> None:
        res = self.check_session_and_dedup(require_owner=True)
        if res is None:
            return
        _, req_id = res
        if self.core.estop_latched:
            self.err_json(409, "ESTOP_LATCHED", "E-stop latched", req_id=req_id)
            return
        if self.core.turn_active:
            self.err_json(409, "TURN_BUSY", "Chassis turn active", req_id=req_id)
            return
        body = self._json_body()
        vx = float(body.get("vx", 0.0))
        vy = float(body.get("vy", 0.0))
        vz = float(body.get("vz", 0.0))
        ttl_ms = int(body.get("ttl_ms", 320))
        if not (1 <= ttl_ms <= 400):
            self.err_json(400, "INVALID_ARGUMENT", "ttl_ms must be in [1, 400]", req_id=req_id)
            return
        self.core.chassis.ttl_s = ttl_ms / 1000.0
        self.core.chassis.set_command(vx, vy, vz, self.core.chassis.state.t)
        self.core.drive_deadline_mono = time.monotonic() + ttl_ms / 1000.0
        self.core.stop_status = "driving"
        self.ok_json({
            "vx": round(self.core.chassis.cmd_vx, 4),
            "vy": round(self.core.chassis.cmd_vy, 4),
            "vz": round(self.core.chassis.cmd_vz, 4),
            "ttl_ms": ttl_ms,
        }, req_id=req_id)


class ChassisStopHandler(BaseAPIHandler):
    def post(self) -> None:
        res = self.check_session_and_dedup(require_owner=True)
        if res is None:
            return
        _, req_id = res
        self.core.chassis.stop(self.core.chassis.state.t)
        self.core.drive_deadline_mono = 0.0
        self.core.turn_active = False
        self.core.stop_status = "stopped"
        self.ok_json({}, req_id=req_id)


class ChassisTurnHandler(BaseAPIHandler):
    def post(self) -> None:
        res = self.check_session_and_dedup(require_owner=True)
        if res is None:
            return
        _, req_id = res
        body = self._json_body()
        if not bool(body.get("confirm_turn", False)):
            self.err_json(400, "CONFIRMATION_REQUIRED", "confirm_turn=true required", req_id=req_id)
            return
        direction = int(body.get("direction", 1))
        deg = float(body.get("degrees", 180.0))
        if direction not in (-1, 1) or not (15.0 <= deg <= 360.0):
            self.err_json(400, "INVALID_ARGUMENT", "Invalid direction or degrees", req_id=req_id)
            return
        self.core.turn_active = True
        self.core.turn_direction = direction
        self.core.turn_target_deg = direction * deg
        self.core.turn_progress_deg = 0.0
        self.core.state = "TURNING_MANUAL"
        op_id = f"turn_{uuid.uuid4().hex[:8]}"
        self.ok_json({"op_id": op_id, "direction": direction, "target_deg": self.core.turn_target_deg}, status=202, req_id=req_id)


class EstopHandler(BaseAPIHandler):
    def post(self) -> None:
        self.core.estop_latched = True
        self.core.chassis.stop(self.core.chassis.state.t)
        self.core.drive_deadline_mono = 0.0
        self.core.gimbal.set_target_s1(self.core.gimbal.s1_commanded)
        self.core.stop_sweep(status="faulted", message="estop")
        self.core.state = "ESTOP_LATCHED"
        self.ok_json({"estop_latched": True})


class EstopResetHandler(BaseAPIHandler):
    def post(self) -> None:
        res = self.check_session_and_dedup(require_owner=False)
        if res is None:
            return
        _, req_id = res
        self.core.estop_latched = False
        self.core.state = "IDLE"
        self.ok_json({"estop_latched": False}, req_id=req_id)


class SweepsListHandler(BaseAPIHandler):
    def get(self) -> None:
        self.ok_json({"items": self.core.sweeps_archive})


# --- Auxiliary Simulation-Only Endpoints (cleanly separated from live 8080 protocol) ---

class SimLidarHandler(BaseAPIHandler):
    def get(self) -> None:
        self.set_header("Content-Type", "application/json")
        ranges = [None if not np.isfinite(r) else round(float(r), 4) for r in self.core.last_lidar_ranges]
        self.finish(json.dumps({
            "stamp": self.core.last_lidar_mono,
            "num_rays": len(ranges),
            "angles_body_cw_deg": [round(float(a), 2) for a in self.core.lidar.angles_body_cw_deg],
            "ranges_m": ranges,
        }))


class SimResetHandler(BaseAPIHandler):
    def post(self) -> None:
        body = self._json_body()
        room_id = body.get("room_id")
        scene_name = body.get("scene")
        spec = None
        if room_id is not None:
            spec = generate_procedural_room(int(room_id))
        elif scene_name == "corridor_los":
            spec = build_corridor_los_scene()
        elif scene_name == "complex_indoor_nlos":
            spec = build_complex_indoor_nlos_scene()
        info = self.core.reset_episode(
            spec=spec,
            tx_pose=tuple(body["tx_pose"]) if "tx_pose" in body else None,
            robot_start=tuple(body["robot_start"]) if "robot_start" in body else None,
            p0_shift_db=body.get("p0_shift_db"),
            seed=body.get("seed"),
        )
        self.ok_json(info)


class ConsoleWSHandler(tornado.websocket.WebSocketHandler):
    def initialize(self, core: Sim8080Core) -> None:
        self.core = core
        self.session_id: str = ""
        self.seq: int = 0

    def check_origin(self, origin: str) -> bool:
        return True

    def open(self) -> None:
        self.session_id = self.get_query_argument("session_id", default=f"anon_{uuid.uuid4().hex[:6]}")
        if self.core.owner_session_id is None:
            self.core.owner_session_id = self.session_id
        self.core.ws_clients.add(self)
        # Immediately push initial snapshot (seq = 1)
        self.send_envelope("snapshot", self.core.build_snapshot(session_id=self.session_id), sweep_id=self.core.active_sweep_id)

    def send_envelope(self, msg_type: str, data: Dict[str, Any], sweep_id: Optional[str]) -> None:
        self.seq += 1
        env = {
            "v": 2,
            "type": msg_type,
            "seq": self.seq,
            "ts_ms": int(time.time() * 1000),
            "sweep_id": sweep_id,
            "data": data,
        }
        try:
            self.write_message(json.dumps(env))
        except Exception:
            pass

    def on_close(self) -> None:
        self.core.ws_clients.discard(self)
        self.core.handle_session_disconnect(self.session_id)


def make_app(core: Sim8080Core) -> tornado.web.Application:
    return tornado.web.Application([
        (r"/api/health", HealthHandler, {"core": core}),
        (r"/api/status", StatusHandler, {"core": core}),
        (r"/api/control/claim", ControlClaimHandler, {"core": core}),
        (r"/api/control/release", ControlReleaseHandler, {"core": core}),
        (r"/api/sweep/start", SweepStartHandler, {"core": core}),
        (r"/api/sweep/stop", SweepStopHandler, {"core": core}),
        (r"/api/gimbal/set", GimbalSetHandler, {"core": core}),
        (r"/api/gimbal/stop", GimbalStopHandler, {"core": core}),
        (r"/api/gimbal/home", GimbalHomeHandler, {"core": core}),
        (r"/api/chassis/drive", ChassisDriveHandler, {"core": core}),
        (r"/api/chassis/stop", ChassisStopHandler, {"core": core}),
        (r"/api/chassis/turn", ChassisTurnHandler, {"core": core}),
        (r"/api/estop", EstopHandler, {"core": core}),
        (r"/api/estop/reset", EstopResetHandler, {"core": core}),
        (r"/api/sweeps", SweepsListHandler, {"core": core}),
        (r"/api/sim/lidar", SimLidarHandler, {"core": core}),
        (r"/api/sim/reset", SimResetHandler, {"core": core}),
        (r"/ws", ConsoleWSHandler, {"core": core}),
    ])


def run_server(port: int = 8080, mode: str = "mock", scene: str = "complex_indoor_nlos", room_id: Optional[int] = None) -> None:
    if room_id is not None:
        spec = generate_procedural_room(room_id)
    elif scene == "corridor_los":
        spec = build_corridor_los_scene()
    else:
        spec = build_complex_indoor_nlos_scene()

    core = Sim8080Core(spec=spec, mode=mode)
    app = make_app(core)
    app.listen(port, address="127.0.0.1")

    # Background timers: 100 Hz physics, 15/4 Hz telemetry, 12 Hz spectrum_frame
    last_phys = [time.monotonic()]
    last_telem = [0.0]

    def phys_tick() -> None:
        now = time.monotonic()
        dt = min(0.05, max(0.002, now - last_phys[0]))
        last_phys[0] = now
        core.step_physics(dt)
        period = (1.0 / 15.0) if core.is_active_telemetry() else 0.245
        if now - last_telem[0] >= period:
            last_telem[0] = now
            core.broadcast_telemetry()

    def rf_tick() -> None:
        if core.active_sweep_id is not None and core.ws_clients:
            frame = core.synthesize_ws_spectrum_frame()
            core.broadcast("spectrum_frame", frame)

    tornado.ioloop.PeriodicCallback(phys_tick, 10.0).start()       # 100 Hz physics + adaptive 15/4 Hz telemetry
    tornado.ioloop.PeriodicCallback(rf_tick, 1000.0 / 12.0).start()  # exact 12 Hz spectrum_frame

    print(f"[Mock 8080] Listening on http://127.0.0.1:{port} (mode={mode}, scene={spec.name})", flush=True)
    tornado.ioloop.IOLoop.current().start()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--mode", choices=["mock", "live"], default="mock")
    p.add_argument("--scene", default="complex_indoor_nlos")
    p.add_argument("--room-id", type=int, default=None)
    args = p.parse_args()
    run_server(port=args.port, mode=args.mode, scene=args.scene, room_id=args.room_id)
