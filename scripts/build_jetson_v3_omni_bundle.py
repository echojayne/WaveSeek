"""Build a clean, self-contained, Python-3.6.9-compatible Jetson Xavier NX deployment bundle for V3-Omni.

Outputs:
  - deployment/jetson_v3_omni_bundle/  (staging tree)
  - deployment/v3_omni_robot_deploy.tar.gz  (ready to extract into ~/v3_omni_robot/ on Jetson)
"""
from __future__ import annotations

import ast
import json
import re
import shutil
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "deployment" / "jetson_v3_omni_bundle"
TAR_PATH = ROOT / "deployment" / "v3_omni_robot_deploy.tar.gz"


def adapt_to_py36(src: str, rel_path: str) -> str:
    """Make a Python 3.10+ module strictly valid on Jetson Python 3.6.9."""
    src = re.sub(r"(?m)^from __future__ import annotations\s*\n", "", src)
    src = src.replace("Dict[str, np.ndarray | float]", "Dict[str, object]")
    src = src.replace("np.ndarray | float", "object")
    src = re.sub(r"\btuple\[", "Tuple[", src)
    src = re.sub(r"\blist\[", "List[", src)
    src = re.sub(r"\bdict\[", "Dict[", src)
    if "from typing import " in src:
        first_line = src.split("from typing import ", 1)[1].split("\n", 1)[0]
        if "Dict" not in first_line:
            src = src.replace("from typing import ", "from typing import Any, Dict, List, Optional, Sequence, Tuple, ", 1)
    if rel_path == "control/active_rf_lidar_tracker.py":
        src = src.replace("-> OmniSafetyFilter:", "-> 'OmniSafetyFilter':")
    if rel_path == "sim/lidar_slam.py":
        src = src.replace("-> LidarScanMatcher:", "-> 'LidarScanMatcher':")
    try:
        ast.parse(src, filename=rel_path, feature_version=(3, 6))
    except SyntaxError as e:
        raise RuntimeError(f"Python 3.6 syntax check failed for {rel_path}: {e}") from e
    return src


SIM_PROPAGATION_SHIM = '''"""Pure-NumPy Jetson runtime shim for DualAntennaGeometry & compute_dual_rx_poses (ZERO Sionna dependency)."""

from dataclasses import dataclass
import math
from typing import Tuple
import numpy as np

C_LIGHT = 299792458.0


@dataclass
class DualAntennaGeometry:
    """Physical mounting offsets of RF-A and RF-B relative to robot chassis center (body frame)."""
    rf_a_height_m: float = 0.40
    rf_b_height_m: float = 0.45
    phase_center_radial_m: float = 0.07
    lateral_half_sep_m: float = 0.028


def compute_dual_rx_poses(
    robot_x: float,
    robot_y: float,
    rf_a_world_cw_deg: float,
    geom: DualAntennaGeometry,
) -> Tuple[np.ndarray, float, np.ndarray, float]:
    """Compute 3D phase-center positions and world CCW yaw radians for RF-A and RF-B."""
    yaw_a_ccw = -math.radians(rf_a_world_cw_deg)
    yaw_b_ccw = yaw_a_ccw + math.pi

    fa_x, fa_y = math.cos(yaw_a_ccw), math.sin(yaw_a_ccw)
    la_x, la_y = -fa_y, fa_x

    pos_a = np.array([
        robot_x + geom.phase_center_radial_m * fa_x - geom.lateral_half_sep_m * la_x,
        robot_y + geom.phase_center_radial_m * fa_y - geom.lateral_half_sep_m * la_y,
        geom.rf_a_height_m,
    ], dtype=np.float32)

    pos_b = np.array([
        robot_x - geom.phase_center_radial_m * fa_x + geom.lateral_half_sep_m * la_x,
        robot_y - geom.phase_center_radial_m * fa_y + geom.lateral_half_sep_m * la_y,
        geom.rf_b_height_m,
    ], dtype=np.float32)

    return pos_a, yaw_a_ccw, pos_b, yaw_b_ccw
'''

SIM_ANTENNA_SHIM = '''"""Pure-NumPy HTOOL HT5 PCB Log-Periodic Antenna gain model for Jetson runtime (ZERO Sionna dependency)."""

import math
import numpy as np

HT5_PHI_3DB_DEG = 73.0
HT5_THETA_3DB_DEG = 65.0
HT5_A_MAX_DB = 17.0
HT5_G_MAX_DBI = 7.5


def ht5_gain_db_numpy(
    theta_rad: np.ndarray,
    phi_rad: np.ndarray,
    phi_3db_deg: float = HT5_PHI_3DB_DEG,
    theta_3db_deg: float = HT5_THETA_3DB_DEG,
    a_max_db: float = HT5_A_MAX_DB,
    g_max_dbi: float = HT5_G_MAX_DBI,
) -> np.ndarray:
    """HT5 directional power gain G(theta, phi) in dBi."""
    phi = ((phi_rad + math.pi) % (2.0 * math.pi)) - math.pi
    phi_3db = math.radians(phi_3db_deg)
    theta_3db = math.radians(theta_3db_deg)
    a_h = -np.minimum(12.0 * (phi / phi_3db) ** 2, a_max_db)
    a_v = -np.minimum(12.0 * ((theta_rad - 0.5 * math.pi) / theta_3db) ** 2, a_max_db)
    return -np.minimum(-(a_v + a_h), a_max_db) + g_max_dbi


def ht5_field_amp_numpy(theta_rad: np.ndarray, phi_rad: np.ndarray) -> np.ndarray:
    return np.power(10.0, ht5_gain_db_numpy(theta_rad, phi_rad) / 20.0)
'''

TRT_WRAPPER = '''"""Jetson Xavier NX TensorRT 8.0 FP16 + ONNXRuntime Dual-Backend Wrapper for V3-Omni.

Drop-in replacement for `ONNXSpatialEMWorldModelV3Omni` supporting:
  - `backend="trt"`  : Native TensorRT 8.0.1 FP16 Volta GPU execution via `tensorrt` + `pycuda`
  - `backend="onnx"` : ONNXRuntime 1.8.0 CPU execution
  - `backend="auto"` : Prefer TensorRT FP16 if `.engine` files exist, else ONNXRuntime CPU
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from models.em_features_v3_omni import (
    combine_physics_skeleton_omni_numpy,
    extract_multiangle_features_v3_omni,
)
from models.omni_physics import (
    OMNI_HEIGHT_NODES,
    OMNI_INPUT_DIM,
    OMNI_OUT_PER_HEIGHT,
    Z_NODES_OMNI,
    Z_PRIOR_OMNI,
    assert_omni_model_manifest,
)


class _TRTSingleIOEngine(object):
    """Minimal zero-copy TensorRT 8.0 explicit-batch single-input single-output GPU runner."""

    _SHARED_CTX = None
    _SHARED_LOGGER = None
    _SHARED_RUNTIME = None

    @classmethod
    def _ensure_cuda_and_trt(cls):
        import atexit
        import pycuda.driver as cuda
        import tensorrt as trt

        if cls._SHARED_CTX is None:
            cuda.init()
            ctx = cuda.Device(0).make_context()
            cls._SHARED_CTX = ctx
            def _pop_ctx():
                try:
                    ctx.pop()
                except Exception:
                    pass
            atexit.register(_pop_ctx)
        if cls._SHARED_LOGGER is None:
            cls._SHARED_LOGGER = trt.Logger(trt.Logger.ERROR)
        if cls._SHARED_RUNTIME is None:
            cls._SHARED_RUNTIME = trt.Runtime(cls._SHARED_LOGGER)
            def _free_rt():
                cls._SHARED_RUNTIME = None
            atexit.register(_free_rt)
        return cuda, trt, cls._SHARED_RUNTIME

    def __init__(self, engine_path: Path):
        import atexit
        cuda, trt, runtime = self._ensure_cuda_and_trt()

        self.cuda = cuda
        self.trt = trt
        with open(str(engine_path), "rb") as f:
            engine_bytes = f.read()
        self.engine = runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError("Failed to deserialize TensorRT engine: {}".format(engine_path))
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        if self.engine.num_bindings != 2:
            raise RuntimeError("Expected 2 bindings, got {}".format(self.engine.num_bindings))
        in_idx = 0 if self.engine.binding_is_input(0) else 1
        out_idx = 1 - in_idx
        self.in_idx = in_idx
        self.out_idx = out_idx
        self.in_shape = tuple(self.engine.get_binding_shape(in_idx))
        self.out_shape = tuple(self.engine.get_binding_shape(out_idx))
        self.in_dtype = trt.nptype(self.engine.get_binding_dtype(in_idx))
        self.out_dtype = trt.nptype(self.engine.get_binding_dtype(out_idx))

        self.h_in = cuda.pagelocked_empty(int(np.prod(self.in_shape)), dtype=self.in_dtype)
        self.h_out = cuda.pagelocked_empty(int(np.prod(self.out_shape)), dtype=self.out_dtype)
        self.d_in = cuda.mem_alloc(self.h_in.nbytes)
        self.d_out = cuda.mem_alloc(self.h_out.nbytes)
        self.bindings = [0, 0]
        self.bindings[in_idx] = int(self.d_in)
        self.bindings[out_idx] = int(self.d_out)
        atexit.register(self.close)

    @classmethod
    def pop_shared_context(cls) -> None:
        if cls._SHARED_RUNTIME is not None:
            cls._SHARED_RUNTIME = None
        if cls._SHARED_CTX is not None:
            try:
                cls._SHARED_CTX.pop()
            except Exception:
                pass
            cls._SHARED_CTX = None

    def close(self) -> None:
        for attr in ("context", "engine", "d_in", "d_out", "stream"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    if hasattr(obj, "free"):
                        obj.free()
                except Exception:
                    pass
                setattr(self, attr, None)

    def infer(self, x: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(x, dtype=self.in_dtype).ravel()
        np.copyto(self.h_in, arr)
        self.cuda.memcpy_htod_async(self.d_in, self.h_in, self.stream)
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
        self.cuda.memcpy_dtoh_async(self.h_out, self.d_out, self.stream)
        self.stream.synchronize()
        return self.h_out.reshape(self.out_shape).astype(np.float32, copy=True)


class JetsonSpatialEMWorldModelV3Omni(object):
    """Drop-in V3-Omni World Model supporting TensorRT FP16 GPU and ONNXRuntime CPU on Jetson Xavier NX."""

    def __init__(
        self,
        onnx_dir: Path,
        trt_dir: Optional[Path] = None,
        backend: str = "auto",
        extent_m: float = 16.0,
        frequency_hz: float = 3.0e9,
        fixed_sigma_db: Optional[float] = None,
    ):
        self.onnx_dir = Path(onnx_dir)
        self.trt_dir = Path(trt_dir) if trt_dir is not None else (self.onnx_dir.parent / "engines_trt")
        self.extent_m = float(extent_m)
        self.frequency_hz = float(frequency_hz)
        self.fixed_sigma_db = float(fixed_sigma_db) if fixed_sigma_db is not None else None

        manifest_p = self.onnx_dir / "manifest_v3_omni.json"
        if not manifest_p.exists():
            raise FileNotFoundError("Missing manifest_v3_omni.json at {}".format(manifest_p))
        self.manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        assert_omni_model_manifest(self.manifest)

        self.mode_sigma_scales = np.asarray(
            self.manifest.get("mode_sigma_scales", [1.0, 1.0, 1.0, 1.0]), dtype=np.float32
        )
        self.z_nodes = np.asarray(self.manifest.get("z_nodes_m", Z_NODES_OMNI.tolist()), dtype=np.float32)
        self.z_prior = np.asarray(self.manifest.get("z_prior_weights", Z_PRIOR_OMNI.tolist()), dtype=np.float32)

        geo_eng_p = self.trt_dir / "geometry_encoder_v3_omni_fp16.engine"
        obs_eng_p = self.trt_dir / "observation_model_v3_omni_fp16.engine"
        want_trt = (backend == "trt") or (backend == "auto" and geo_eng_p.exists() and obs_eng_p.exists())

        self.active_backend = "onnx"
        self.trt_geo = None
        self.trt_obs = None
        self.sess_geo = None
        self.sess_obs = None

        if want_trt:
            try:
                self.trt_geo = _TRTSingleIOEngine(geo_eng_p)
                self.trt_obs = _TRTSingleIOEngine(obs_eng_p)
                self.active_backend = "trt_fp16"
            except Exception as exc:
                if backend == "trt":
                    raise
                print("[V3-Omni] TensorRT init fallback to ONNXRuntime CPU:", exc)
                want_trt = False

        if not want_trt:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            prov = ["CPUExecutionProvider"]
            geo_name = self.manifest.get("onnx_files", {}).get("geometry_encoder", "geometry_encoder_v3_omni.onnx")
            obs_name = self.manifest.get("onnx_files", {}).get("observation_model", "observation_model_v3_omni.onnx")
            self.sess_geo = ort.InferenceSession(str(self.onnx_dir / geo_name), opts, providers=prov)
            self.sess_obs = ort.InferenceSession(str(self.onnx_dir / obs_name), opts, providers=prov)
            self.active_backend = "onnx_cpu"

    def close(self) -> None:
        if self.trt_geo is not None:
            self.trt_geo.close()
            self.trt_geo = None
        if self.trt_obs is not None:
            self.trt_obs.close()
            self.trt_obs = None
        if self.active_backend == "trt_fp16":
            _TRTSingleIOEngine.pop_shared_context()

    def encode_geometry(self, geo_map: np.ndarray) -> np.ndarray:
        x = geo_map[None, ...].astype(np.float32)
        if self.trt_geo is not None:
            return self.trt_geo.infer(x)[0]
        return self.sess_geo.run(None, {"geo_map": x})[0][0]

    def run_obs_chunks(self, cand_feat: np.ndarray) -> np.ndarray:
        N = len(cand_feat)
        out_all = np.empty((N, OMNI_HEIGHT_NODES, OMNI_OUT_PER_HEIGHT), dtype=np.float32)
        chunk = 256
        for i0 in range(0, N, chunk):
            sub = cand_feat[i0 : i0 + chunk]
            m = len(sub)
            if m < chunk:
                pad = np.zeros((chunk, OMNI_INPUT_DIM), dtype=np.float32)
                pad[:m] = sub
                raw = self.trt_obs.infer(pad) if self.trt_obs is not None else self.sess_obs.run(None, {"cand_feat": pad})[0]
                out_all[i0 : i0 + m] = raw[:m]
            else:
                raw = self.trt_obs.infer(sub) if self.trt_obs is not None else self.sess_obs.run(None, {"cand_feat": sub})[0]
                out_all[i0 : i0 + chunk] = raw
        return out_all

    def predict_keyframe(
        self,
        geo_feat_map: np.ndarray,
        geo_map: np.ndarray,
        segments: np.ndarray,
        prop_graphs,
        rx_xy: Tuple[float, float],
        scan_angles_cw: np.ndarray,
        angle_mask: np.ndarray,
        tx_xy: np.ndarray,
        rx_delta_xy: Optional[np.ndarray] = None,
        geod_precomp: Optional[Dict[str, np.ndarray]] = None,
        timing_accum: Optional[Dict[str, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        tf0 = time.perf_counter()
        pack = extract_multiangle_features_v3_omni(
            geo_feat_map=geo_feat_map,
            geo_map=geo_map,
            rx_xy=rx_xy,
            scan_angles_cw=scan_angles_cw,
            angle_mask=angle_mask,
            tx_xy=tx_xy,
            rx_delta_xy=rx_delta_xy,
            extent_m=self.extent_m,
            segments=segments,
            prop_graphs=prop_graphs,
            geod_precomp=geod_precomp,
            z_nodes=self.z_nodes,
        )
        tf1 = time.perf_counter()
        raw_out = self.run_obs_chunks(pack["cand_feat"])
        tf2 = time.perf_counter()
        mu_a, mu_b, sig_a, sig_b, mlog = combine_physics_skeleton_omni_numpy(
            raw_out, pack, frequency_hz=self.frequency_hz
        )
        if self.fixed_sigma_db is not None:
            sig_a = np.full_like(sig_a, self.fixed_sigma_db, dtype=np.float32)
            sig_b = np.full_like(sig_b, self.fixed_sigma_db + 0.5, dtype=np.float32)
        else:
            pred_mode = np.argmax(mlog, axis=-1)
            mult = self.mode_sigma_scales[pred_mode]
            sig_a = np.clip(sig_a * mult, 1.8, 18.0)
            sig_b = np.clip(sig_b * mult, 2.0, 18.0)
        if timing_accum is not None:
            timing_accum["feature_ms"] = timing_accum.get("feature_ms", 0.0) + (tf1 - tf0) * 1e3
            timing_accum["onnx_obs_ms"] = timing_accum.get("onnx_obs_ms", 0.0) + (tf2 - tf1) * 1e3
        return mu_a, mu_b, sig_a, sig_b, mlog
'''

ROS_SCAN_HELPER_PY2 = '''#!/usr/bin/env python2
"""Lightweight ROS Melodic /scan subscriber streaming compact JSON lines to Python 3 V3-Omni runner."""
from __future__ import print_function
import json
import math
import sys
import time

import rospy
from sensor_msgs.msg import LaserScan


class ScanStreamer(object):
    def __init__(self, max_hz=6.0):
        self.min_dt = 1.0 / max(0.5, float(max_hz))
        self.last_t = 0.0
        self.sub = rospy.Subscriber("/scan", LaserScan, self.cb, queue_size=1)

    def cb(self, msg):
        now = time.time()
        if now - self.last_t < self.min_dt:
            return
        self.last_t = now
        # Min-pool adjacent pairs (720 -> 360 rays, 1.0 deg step) so ZERO sparse RPLIDAR hits are dropped!
        n = len(msg.ranges)
        step = 2 if n >= 720 else 1
        ranges = []
        angles_cw_deg = []
        a0 = float(msg.angle_min)
        da = float(msg.angle_increment)
        for i in range(0, n, step):
            best_r = 999.0
            best_ang = 0.0
            for j in range(i, min(n, i + step)):
                r = float(msg.ranges[j])
                ang_ccw_deg = math.degrees(a0 + j * da)
                ang_cw_deg = ((-ang_ccw_deg + 180.0) % 360.0) - 180.0
                if j == i:
                    best_ang = ang_cw_deg
                raw_cw_360 = ang_cw_deg % 360.0
                if (155.0 <= raw_cw_360 <= 215.0) and r < 0.45:
                    continue
                if math.isnan(r) or math.isinf(r) or r < 0.12 or r > 12.0:
                    continue
                if r < best_r:
                    best_r = r
                    best_ang = ang_cw_deg
            ranges.append(round(best_r, 3) if best_r < 100.0 else -1.0)
            angles_cw_deg.append(round(best_ang, 2))
        payload = json.dumps({"t": now, "ranges": ranges, "angles_cw_deg": angles_cw_deg})
        try:
            sys.stdout.write(payload + "\\n")
            sys.stdout.flush()
        except Exception:
            rospy.signal_shutdown("pipe_closed")


if __name__ == "__main__":
    rospy.init_node("v3_omni_scan_bridge", anonymous=True, disable_signals=True)
    ScanStreamer(max_hz=6.0)
    rospy.spin()
'''

LIVE_RUNNER = '''#!/usr/bin/env python3
"""V3-Omni Real-Robot Runner for Jetson Xavier NX (Rosmaster X3 + USRP B210 Dual-HT5 + RPLIDAR A1).

Modes:
  --self-test  : Offline TensorRT FP16 vs ONNXRuntime parity + full belief/EIG/CBF latency benchmark (ZERO hardware motion)
  --probe      : Read-only check of 8080 RF/chassis/gimbal status + ROS /scan live LiDAR reception (ZERO hardware motion)
  --dry-run    : Connect to 8080 + /scan, sweep gimbal & run live V3-Omni belief/EIG/stopping, NEVER move wheels (default!)
  --live       : Full closed-loop autonomous RF tracking with OmniSafetyFilter CBF-QP (explicit opt-in required!)
"""

import argparse
from collections import deque
import http.client
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import urllib.error
import uuid
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from control.active_rf_lidar_tracker import (
    LidarGridNavigator,
    RFObservationRecord,
    clamp_gimbal_window,
)
from control.omni_safety_filter import OmniSafetyConfig
from control.terminal_bayes_controller import CalibratedBayesStopController
from control.trt_world_model_v3_omni import JetsonSpatialEMWorldModelV3Omni
from control.world_model_planner_v3_omni import WorldModelV3OmniBelief
from sim.gimbal_mecanum import wrap_deg
from sim.lidar_sim import LocalOccupancyMapper
from sim.lidar_slam import LidarScanMatcher


def load_calibrated_stop(calib_path: Path) -> CalibratedBayesStopController:
    data = json.loads(calib_path.read_text(encoding="utf-8"))
    entry = data["V3_Omni"]["cal_full"]
    op = entry["best_op_fs_le_5pct"]
    return CalibratedBayesStopController(
        beta=tuple(entry["beta"]),
        tau=float(op["tau"]),
        k_persist=int(op["k_persist"]),
        min_travel_m=1.5,
        min_views=2,
    )


def band_power_db(psd_db: np.ndarray, mask: np.ndarray) -> float:
    lin = float(np.mean(np.power(10.0, psd_db[mask].astype(np.float64) / 10.0)))
    return 10.0 * math.log10(max(1e-15, lin))


class RosScanReceiver(object):
    """Non-blocking reader for ROS Melodic /scan via Python 2.7 bridge subprocess."""

    def __init__(self):
        self.lock = threading.Lock()
        self.ranges: Optional[np.ndarray] = None
        self.angles_cw_deg: Optional[np.ndarray] = None
        self.last_mono: float = 0.0
        self.count: int = 0
        self._proc: Optional[subprocess.Popen] = None
        self._stop = threading.Event()
        self._thr: Optional[threading.Thread] = None

    def start(self) -> None:
        helper = str(ROOT / "ros_scan_subscriber_py2.py")
        cmd = (
            "unset ROS_IP ROS_HOSTNAME ROS_MASTER_URI PYTHONPATH; "
            "source /opt/ros/melodic/setup.bash; "
            "export ROS_MASTER_URI=http://127.0.0.1:11311 ROS_IP=127.0.0.1 ROS_HOSTNAME=127.0.0.1; "
            "exec python2 -u {}"
        ).format(helper)
        self._proc = subprocess.Popen(
            ["bash", "-c", cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=1,
            universal_newlines=True,
        )
        self._thr = threading.Thread(target=self._reader, daemon=True)
        self._thr.start()

    def _reader(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                msg = json.loads(line)
                r = np.asarray(msg["ranges"], dtype=np.float32)
                r = np.where(r > 0.0, r, np.nan)
                a = np.asarray(msg["angles_cw_deg"], dtype=np.float32)
                with self.lock:
                    self.ranges = r
                    self.angles_cw_deg = a
                    self.last_mono = time.monotonic()
                    self.count += 1
            except Exception:
                continue

    def latest(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float, int]:
        with self.lock:
            if self.ranges is None or self.angles_cw_deg is None:
                return None, None, 999.0, 0
            return self.ranges.copy(), self.angles_cw_deg.copy(), (time.monotonic() - self.last_mono), self.count

    def stop(self) -> None:
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass


class Console8080Client(object):
    """Hardware-isomorphic HTTP keep-alive + Dedicated WS Reader Thread client for rf_radar_console (127.0.0.1:8080).

    The dedicated WS reader thread ONLY drains ws.recv() into a bounded queue so Tornado's strict
    websocket_ping_timeout=3s is always answered in <1 ms even during 15 Hz HTTP chassis POSTs.
    """

    def __init__(self, port: int = 8080):
        self.port = int(port)
        self.base = "http://127.0.0.1:{}".format(self.port)
        self.sid = "v3omni_" + uuid.uuid4().hex[:16]
        self.ws = None
        self.heading_offset_deg = 0.0
        self._http_lock = threading.Lock()
        self._http_conn: Optional[http.client.HTTPConnection] = None
        self._ws_queue: "queue.Queue[Tuple[float, Dict]]" = queue.Queue(maxsize=256)
        self._ws_stop = threading.Event()
        self._ws_thread: Optional[threading.Thread] = None
        self._ws_err: Optional[Exception] = None

    def _http_request(self, method: str, route: str, body: Optional[Dict] = None) -> Dict:
        payload = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Connection": "keep-alive"}
        if body is not None:
            headers["Content-Type"] = "application/json"
            headers["X-Session-Id"] = self.sid
        with self._http_lock:
            last_exc: Optional[Exception] = None
            for attempt in range(2):
                try:
                    if self._http_conn is None:
                        self._http_conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3.0)
                    self._http_conn.request(method, route, body=payload, headers=headers)
                    resp = self._http_conn.getresponse()
                    raw = resp.read()
                    if resp.status >= 400:
                        raise RuntimeError("HTTP {} {} -> {}: {}".format(
                            method, route, resp.status, raw.decode("utf-8", errors="replace")[:200]
                        ))
                    return json.loads(raw.decode("utf-8")) if raw else {}
                except (http.client.HTTPException, OSError) as exc:
                    last_exc = exc
                    try:
                        if self._http_conn is not None:
                            self._http_conn.close()
                    except Exception:
                        pass
                    self._http_conn = None
                    if attempt == 1:
                        raise
            raise RuntimeError("HTTP request failed: {!r}".format(last_exc))

    def get_status(self) -> Dict:
        return self._http_request("GET", "/api/status", None)

    def post(self, route: str, body: Dict) -> Dict:
        return self._http_request("POST", route, body)

    def connect_ws(self) -> None:
        import websocket
        url = "ws://127.0.0.1:{}/ws?session_id={}".format(self.port, self.sid)
        self.ws = websocket.create_connection(url, origin=self.base, timeout=0.5)
        self._ws_stop.clear()
        self._ws_err = None
        while not self._ws_queue.empty():
            try:
                self._ws_queue.get_nowait()
            except queue.Empty:
                break
        self._ws_thread = threading.Thread(target=self._ws_reader_loop, name="ws8080_rx", daemon=True)
        self._ws_thread.start()

    def _ws_reader_loop(self) -> None:
        import websocket
        while not self._ws_stop.is_set():
            ws = self.ws
            if ws is None:
                break
            try:
                raw = ws.recv()
                if not raw:
                    continue
                msg = json.loads(raw)
                rx_t = time.monotonic()
                if self._ws_queue.full():
                    try:
                        self._ws_queue.get_nowait()
                    except queue.Empty:
                        pass
                self._ws_queue.put_nowait((rx_t, msg))
            except websocket.WebSocketTimeoutException:
                continue
            except Exception as exc:
                if not self._ws_stop.is_set():
                    self._ws_err = exc
                break

    def recv_ws(self, timeout: float = 0.05) -> Tuple[float, Optional[Dict]]:
        try:
            return self._ws_queue.get(timeout=timeout)
        except queue.Empty:
            if self._ws_err is not None:
                raise RuntimeError("8080 WebSocket reader error: {!r}".format(self._ws_err))
            return time.monotonic(), None

    def close(self) -> None:
        self._ws_stop.set()
        if self.ws is not None:
            try:
                self.ws.close()
            except Exception:
                pass
            self.ws = None
        if self._ws_thread is not None:
            self._ws_thread.join(timeout=1.5)
            self._ws_thread = None
        with self._http_lock:
            if self._http_conn is not None:
                try:
                    self._http_conn.close()
                except Exception:
                    pass
                self._http_conn = None


def run_self_test(backend: str) -> int:
    print("=== V3-Omni Jetson Self-Test (backend={}) ===".format(backend))
    onnx_dir = ROOT / "models_onnx"
    trt_dir = ROOT / "engines_trt"
    calib_p = onnx_dir / "val12_stopping_calibration.json"

    wm_onnx = JetsonSpatialEMWorldModelV3Omni(onnx_dir, trt_dir, backend="onnx")
    print("[1/4] ONNXRuntime CPU loaded:", wm_onnx.active_backend)

    rng = np.random.default_rng(42)
    geo_in = np.zeros((4, 64, 64), dtype=np.float32)
    geo_in[1, 6:58, 6:58] = 1.0
    geo_in[0, :6, :] = 1.0; geo_in[0, 58:, :] = 1.0; geo_in[0, :, :6] = 1.0; geo_in[0, :, 58:] = 1.0
    geo_in[2] = 0.5
    feat_in = rng.normal(0.0, 0.5, size=(256, 134)).astype(np.float32)

    # Warmup & benchmark ONNX CPU
    for _ in range(3):
        g_onnx = wm_onnx.encode_geometry(geo_in)
        o_onnx = wm_onnx.run_obs_chunks(feat_in)
    t0 = time.perf_counter()
    for _ in range(10):
        g_onnx = wm_onnx.encode_geometry(geo_in)
    t_geo_onnx = (time.perf_counter() - t0) * 100.0
    t0 = time.perf_counter()
    for _ in range(20):
        o_onnx = wm_onnx.run_obs_chunks(feat_in)
    t_obs_onnx = (time.perf_counter() - t0) * 50.0
    print("  ONNX CPU latency: GeoEnc = {:.2f} ms, ObsModel[256] = {:.2f} ms".format(t_geo_onnx, t_obs_onnx))

    wm_active = wm_onnx
    geo_eng = trt_dir / "geometry_encoder_v3_omni_fp16.engine"
    obs_eng = trt_dir / "observation_model_v3_omni_fp16.engine"
    if geo_eng.exists() and obs_eng.exists() and backend != "onnx":
        wm_trt = JetsonSpatialEMWorldModelV3Omni(onnx_dir, trt_dir, backend="trt")
        print("[2/4] TensorRT FP16 GPU loaded:", wm_trt.active_backend)
        for _ in range(5):
            g_trt = wm_trt.encode_geometry(geo_in)
            o_trt = wm_trt.run_obs_chunks(feat_in)
        t0 = time.perf_counter()
        for _ in range(30):
            g_trt = wm_trt.encode_geometry(geo_in)
        t_geo_trt = (time.perf_counter() - t0) * 1000.0 / 30.0
        t0 = time.perf_counter()
        for _ in range(50):
            o_trt = wm_trt.run_obs_chunks(feat_in)
        t_obs_trt = (time.perf_counter() - t0) * 1000.0 / 50.0
        diff_g = float(np.max(np.abs(g_trt - g_onnx)))
        diff_o = float(np.max(np.abs(o_trt - o_onnx)))
        print("  TRT FP16 GPU latency: GeoEnc = {:.2f} ms ({:.1f}x), ObsModel[256] = {:.2f} ms ({:.1f}x)".format(
            t_geo_trt, t_geo_onnx / max(1e-6, t_geo_trt), t_obs_trt, t_obs_onnx / max(1e-6, t_obs_trt)
        ))
        print("  FP16 vs FP32 parity: GeoEnc max_abs_diff = {:.5f}, ObsModel max_abs_diff = {:.5f}".format(diff_g, diff_o))
        assert diff_g < 0.05 and diff_o < 0.05, "TRT FP16 parity check failed!"
        wm_active = wm_trt
    else:
        print("[2/4] TensorRT engines not found or --backend onnx selected; skipping TRT check.")

    # Full end-to-end Belief + EIG + CalibratedStop + OmniSafetyFilter synthetic tick
    print("[3/4] Running full V3-Omni Belief + 1-Batch EIG + CalibratedStop + CBF-QP tick...")
    occ = LocalOccupancyMapper(16.0, 16.0, resolution_m=0.15)
    angles_cw = np.linspace(-180.0, 179.0, 360, dtype=np.float32)
    ranges = np.full(360, 4.5, dtype=np.float32)
    occ.update(8.0, 8.0, 0.0, ranges, angles_cw)

    belief = WorldModelV3OmniBelief(wm_active, 16.0, 16.0, num_global=768, topo_reachability_guard=True, seed=0)
    cal_stop = load_calibrated_stop(calib_p)
    nav = LidarGridNavigator(
        safety_radius_m=0.38,
        safety_cfg=OmniSafetyConfig(safety_margin_m=0.115, hard_capsule_margin_m=0.085),
    )

    for k, ang in enumerate(np.linspace(-110.0, 110.0, 12)):
        belief.add_observation(RFObservationRecord(
            t=0.1 * k, x=8.0, y=8.0, yaw_cw_deg=0.0, rf_a_world_cw_deg=float(ang),
            c_a_db=22.0 + 10.0 * math.cos(math.radians(ang - 30.0)),
            c_b_db=10.0 + 6.0 * math.cos(math.radians(ang + 150.0)),
        ))

    # Warmup + measure full planning tick!
    belief.update(occ, terminal_mode=False)
    belief.plan_active_waypoint_and_gimbal(8.0, 8.0, 0.0, occ)

    t0 = time.perf_counter()
    belief.add_observation(RFObservationRecord(
        t=2.0, x=8.6, y=8.2, yaw_cw_deg=0.0, rf_a_world_cw_deg=25.0, c_a_db=31.0, c_b_db=14.0
    ))
    belief.update(occ, terminal_mode=False)
    goal_xy, g_c, g_s, eig_val = belief.plan_active_waypoint_and_gimbal(8.6, 8.2, 0.0, occ)
    px_p, py_p, w_p = belief.posterior_2d()
    bsum = belief.summary()
    c_dir = cal_stop.update_plan_tick(8.6, 8.2, 2.0, px_p, py_p, w_p, (float(bsum["mode_x"]), float(bsum["mode_y"])))
    path = nav.plan_path(occ, (8.6, 8.2), goal_xy)
    vx, vy, vz, _ = nav.compute_safe_mecanum_cmd(8.6, 8.2, 0.0, path, ranges, angles_cw, 30.0, max_speed=0.30)
    tick_ms = (time.perf_counter() - t0) * 1e3

    print("  End-to-End Plan+CBF tick = {:.2f} ms (budget 450 ms)".format(tick_ms))
    print("  Timing breakdown:", {k: round(v, 2) for k, v in belief.last_timing_ms.items()})
    print("  Output check: goal=({:.2f},{:.2f}) q_t={:.3f} state={} cmd=({:.2f},{:.2f},{:.2f})".format(
        goal_xy[0], goal_xy[1], c_dir["q_t"], c_dir["state"], vx, vy, vz
    ))
    print("[4/4] SELF-TEST PASSED! Ready for real-robot --probe / --dry-run / --live.")
    return 0


def _diagnose_8090_lidar() -> str:
    try:
        req = urllib.request.Request("http://127.0.0.1:8090/api/state", method="GET")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            d = json.loads(resp.read().decode("utf-8")).get("data", {})
            lid = (d.get("sensors") or {}).get("lidar") or {}
            return "8090 lidar: connected={} fresh={} rate={}Hz err={}".format(
                lid.get("connected"), lid.get("fresh"), lid.get("scan_rate_hz"), lid.get("error")
            )
    except Exception as exc:
        return "8090 unreachable ({})".format(exc)


def run_probe(port: int) -> int:
    print("=== V3-Omni Hardware Read-Only Probe (ZERO motion) ===")
    c = Console8080Client(port=port)
    st = c.get_status()
    tel = st["telemetry"]
    hw = tel["hardware"]
    saf = tel["safety"]
    ch = tel["chassis"]
    gm = tel["gimbal"]
    print("8080 status: mode={} state={} battery={}V estop={} hw={}".format(
        tel["mode"], tel["state"], tel.get("battery_v"), saf["estop_latched"], hw
    ))
    print("8080 gimbal: s1={} s2={} moving={} | imu_age={}ms gyro_z={:.4f}".format(
        gm["s1_commanded"], gm["s2_commanded"], gm["moving"], ch["imu_age_ms"], ch["gyro_z_rad_s"]
    ))

    scan_rx = RosScanReceiver()
    scan_rx.start()
    try:
        t0 = time.monotonic()
        got = False
        while time.monotonic() - t0 < 4.0:
            r, a, age, _ = scan_rx.latest()
            if r is not None and age < 1.0:
                valid = r[np.isfinite(r)]
                print("ROS /scan OK: rays={} valid={} min_m={:.2f} max_m={:.2f} age_ms={:.0f}".format(
                    len(r), len(valid), float(np.min(valid)) if len(valid) else -1.0,
                    float(np.max(valid)) if len(valid) else -1.0, age * 1e3
                ))
                got = True
                break
            time.sleep(0.1)
        if not got:
            print("WARNING: No ROS /scan received within 4.0s! {}".format(_diagnose_8090_lidar()))
            return 2
    finally:
        scan_rx.stop()
    print("PROBE PASSED! Both 8080 RF/Chassis and ROS /scan LiDAR are live and healthy.")
    return 0


def fast_update_occ(
    occ: LocalOccupancyMapper,
    robot_x: float,
    robot_y: float,
    yaw_cw_deg: float,
    ranges_m: np.ndarray,
    angles_body_cw_deg: np.ndarray,
) -> None:
    """Vectorized (<1.5 ms on Jetson) LiDAR ray carving on valid hits only (never erases glass/black walls with NaN)."""
    fin = np.isfinite(ranges_m) & (ranges_m >= 0.12) & (ranges_m <= 12.0)
    if not np.any(fin):
        return
    r_v = ranges_m[fin].astype(np.float32)
    a_ccw = -np.deg2rad(angles_body_cw_deg[fin].astype(np.float32) + float(yaw_cw_deg))
    ca = np.cos(a_ccw)
    sa = np.sin(a_ccw)

    step = 0.75 * occ.res
    max_r = float(np.max(r_v))
    n_max = int(max_r / step)
    if n_max >= 2:
        ds = np.arange(1, n_max, dtype=np.float32)[None, :] * step
        valid_s = ds < (r_v[:, None] - 0.5 * occ.res)
        if np.any(valid_s):
            ki, si = np.nonzero(valid_s)
            d_sel = ds[0, si]
            xs = robot_x + d_sel * ca[ki]
            ys = robot_y + d_sel * sa[ki]
            ixs = np.floor(xs / occ.res).astype(np.int32)
            iys = np.floor(ys / occ.res).astype(np.int32)
            inb = (ixs >= 0) & (ixs < occ.nx) & (iys >= 0) & (iys < occ.ny)
            if np.any(inb):
                flat = np.unique(ixs[inb] * occ.ny + iys[inb])
                ux, uy = flat // occ.ny, flat % occ.ny
                occ.log_odds[ux, uy] = np.clip(occ.log_odds[ux, uy] - 0.35, -4.0, 5.0)
                occ.seen[ux, uy] = True

    hxs = np.floor((robot_x + r_v * ca) / occ.res).astype(np.int32)
    hys = np.floor((robot_y + r_v * sa) / occ.res).astype(np.int32)
    inb_h = (hxs >= 0) & (hxs < occ.nx) & (hys >= 0) & (hys < occ.ny)
    if np.any(inb_h):
        flat_h = np.unique(hxs[inb_h] * occ.ny + hys[inb_h])
        hx, hy = flat_h // occ.ny, flat_h % occ.ny
        occ.log_odds[hx, hy] = np.clip(occ.log_odds[hx, hy] + 1.2, -4.0, 5.0)
        occ.seen[hx, hy] = True


def shift_local_window(
    occ: LocalOccupancyMapper,
    belief: WorldModelV3OmniBelief,
    cal_stop: CalibratedBayesStopController,
    dsx: float,
    dsy: float,
) -> int:
    """Shift local 16m x 16m window origin by exact 0.75m multiples (lcm(0.15m occ, 0.25m CNN) -> ZERO blur!)."""
    di = int(round(dsx / occ.res))
    dj = int(round(dsy / occ.res))
    nx, ny = occ.nx, occ.ny

    new_lo = np.zeros_like(occ.log_odds)
    new_seen = np.zeros_like(occ.seen)
    src_x0, src_x1 = max(0, di), min(nx, nx + di)
    src_y0, src_y1 = max(0, dj), min(ny, ny + dj)
    dst_x0, dst_x1 = max(0, -di), min(nx, nx - di)
    dst_y0, dst_y1 = max(0, -dj), min(ny, ny - dj)
    if src_x1 > src_x0 and src_y1 > src_y0:
        new_lo[dst_x0:dst_x1, dst_y0:dst_y1] = occ.log_odds[src_x0:src_x1, src_y0:src_y1]
        new_seen[dst_x0:dst_x1, dst_y0:dst_y1] = occ.seen[src_x0:src_x1, src_y0:src_y1]
    occ.log_odds = new_lo
    occ.seen = new_seen

    ext_x, ext_y = float(belief.width_x), float(belief.height_y)
    margin_keep = 0.40
    kept_kfs = []
    for kf in belief.keyframes:
        kf.anchor_x -= dsx
        kf.anchor_y -= dsy
        for r in kf.records:
            r.x -= dsx
            r.y -= dsy
        if (margin_keep <= kf.anchor_x <= ext_x - margin_keep) and (margin_keep <= kf.anchor_y <= ext_y - margin_keep):
            kf.dirty_obs = True
            kf.mu_a = None
            kf.mu_b = None
            kf.sig_a = None
            kf.sig_b = None
            kf.s0 = None
            kf.s1 = None
            kf.s2 = None
            kf.s_logvar = None
            kf.cache_map_version = -1
            kf.local_grid_id = -1
            kf.local_map_version = -1
            kf.loc_mu_a = None
            kf.loc_mu_b = None
            kf.loc_sig_a = None
            kf.loc_sig_b = None
            kept_kfs.append(kf)
    belief.keyframes = kept_kfs
    belief.visited_xy = [
        (vx - dsx, vy - dsy) for (vx, vy) in belief.visited_xy
        if (0.2 <= vx - dsx <= ext_x - 0.2) and (0.2 <= vy - dsy <= ext_y - 0.2)
    ]
    if belief._last_rx_xy is not None:
        belief._last_rx_xy = (belief._last_rx_xy[0] - dsx, belief._last_rx_xy[1] - dsy)
    if belief._prev_committed_goal is not None:
        gx, gy = belief._prev_committed_goal[0] - dsx, belief._prev_committed_goal[1] - dsy
        if (0.4 <= gx <= ext_x - 0.4) and (0.4 <= gy <= ext_y - 0.4):
            belief._prev_committed_goal = (gx, gy)
        else:
            belief._prev_committed_goal = None

    belief.prop_graphs = None
    belief.last_geo_map = np.zeros_like(belief.last_geo_map)
    belief._nav_graph_64 = None
    belief._nav_blk_64 = None
    belief._nav_graph_map_ver = -1
    belief._last_reach_tx_mask = None
    belief._local_center_xy = None
    belief._local_xy = None
    belief._local_w = None
    belief._local_covered_global_mask = None
    belief._refined_mode_xy = None
    belief._local_grid_id += 1
    belief._last_active_result = None
    belief.map_version += 1

    cal_stop._view_anchors = [(ax - dsx, ay - dsy) for (ax, ay) in cal_stop._view_anchors]
    cal_stop._mode_hist = [(mx - dsx, my - dsy) for (mx, my) in cal_stop._mode_hist]
    return len(kept_kfs)


def _planner_process_main(
    conn,
    onnx_dir_str: str,
    trt_dir_str: str,
    backend: str,
    extent_m: float,
    freq_mhz: float,
    dry_run: bool,
    survey_s: float,
    log_path_str: str,
) -> None:
    """Isolated OS process owning TensorRT FP16 GPU context + V3-Omni Belief/EIG/CalibratedStop (ZERO GIL contention!)."""
    wm = None
    log_fp = None
    try:
        try:
            os.nice(5)  # Yield CPU priority to USRP B210 USB RX worker & 8080 Tornado server
        except Exception:
            pass
        onnx_dir = Path(onnx_dir_str)
        trt_dir = Path(trt_dir_str)
        wm = JetsonSpatialEMWorldModelV3Omni(
            onnx_dir, trt_dir, backend=backend, extent_m=extent_m, frequency_hz=freq_mhz * 1e6
        )
        cal_stop = load_calibrated_stop(onnx_dir / "val12_stopping_calibration.json")
        belief = WorldModelV3OmniBelief(wm, extent_m, extent_m, num_global=768, topo_reachability_guard=True, seed=0)
        nav_plan = LidarGridNavigator(
            safety_radius_m=0.38,
            safety_cfg=OmniSafetyConfig(safety_margin_m=0.115, hard_capsule_margin_m=0.085),
        )
        occ_snap = LocalOccupancyMapper(extent_m, extent_m, resolution_m=0.15)
        win_ox, win_oy = 0.0, 0.0
        roll_margin = 2.5
        roll_step = 0.75  # Exact lcm(0.15m occ grid, 0.25m 64x64 CNN grid)
        last_p_hit = 0.0
        last_dm = 99.0
        log_fp = open(log_path_str, "w", encoding="utf-8")
        conn.send({"kind": "ready", "backend": wm.active_backend})

        while True:
            if not conn.poll(0.25):
                continue
            msg = conn.recv()
            if msg is None or msg.get("kind") == "stop":
                break
            if msg.get("kind") != "tick":
                continue

            gx_rob, gy_rob, pyaw = msg["pose"]
            rx_pre = gx_rob - win_ox
            ry_pre = gy_rob - win_oy
            near_edge = (
                rx_pre < roll_margin or rx_pre > extent_m - roll_margin
                or ry_pre < roll_margin or ry_pre > extent_m - roll_margin
            )
            hard_edge = (
                rx_pre < 1.3 or rx_pre > extent_m - 1.3
                or ry_pre < 1.3 or ry_pre > extent_m - 1.3
            )
            near_converging = (last_p_hit >= 0.15) or (last_dm < 2.5) or (cal_stop.state != "TRACK")
            if hard_edge or (near_edge and (not near_converging)):
                raw_dx = rx_pre - 0.5 * extent_m
                raw_dy = ry_pre - 0.5 * extent_m
                dsx = round(raw_dx / roll_step) * roll_step if abs(raw_dx) >= 2.25 else 0.0
                dsy = round(raw_dy / roll_step) * roll_step if abs(raw_dy) >= 2.25 else 0.0
                if abs(dsx) >= 0.5 or abs(dsy) >= 0.5:
                    n_kept = shift_local_window(occ_snap, belief, cal_stop, dsx, dsy)
                    win_ox += dsx
                    win_oy += dsy
                    print(
                        "[ROLLING MAP] Re-centered ({:+.2f},{:+.2f})m -> win_origin=({:+.2f},{:+.2f})m | kept_kf={}".format(
                            dsx, dsy, win_ox, win_oy, n_kept
                        ),
                        flush=True,
                    )

            px, py = gx_rob - win_ox, gy_rob - win_oy
            for rec in msg["recs"]:
                rec.x = float(rec.x) - win_ox
                rec.y = float(rec.y) - win_oy
                belief.add_observation(rec)
            wm_m = float(msg["wheel_m"])
            el_s = float(msg["elapsed"])
            l_ca, l_cb = float(msg["c_a"]), float(msg["c_b"])
            l_cmd = tuple(msg["cmd"])
            l_enc = list(msg["enc_d"])
            for lx, ly, lyaw, lr_s, la_s in msg.get("lidar_scans", []):
                fast_update_occ(occ_snap, lx - win_ox, ly - win_oy, lyaw, lr_s, la_s)

            tp0 = time.perf_counter()
            is_term = cal_stop.state in ("VERIFY", "HOLD")
            belief.update(occ_snap, terminal_mode=is_term)
            g_xy, sc_body, sh_span, _ = belief.plan_active_waypoint_and_gimbal(px, py, pyaw, occ_snap)
            bsum = belief.summary()
            m_xy = (float(bsum["mode_x"]), float(bsum["mode_y"]))
            px_p, py_p, w_p = belief.posterior_2d()
            path_p = nav_plan.plan_path(occ_snap, (px, py), g_xy)
            plan_ms = (time.perf_counter() - tp0) * 1e3

            c_dir = {"state": "SURVEY", "q_t": 0.0, "p_hit": 0.0, "exp_d": 0.0, "speed_cap_mps": None, "complementary_scan": False}
            if el_s >= survey_s:
                c_dir = cal_stop.update_plan_tick(px, py, wm_m, px_p, py_p, w_p, m_xy)
                if c_dir["complementary_scan"]:
                    sc_body, sh_span = clamp_gimbal_window(0.0, 118.0)

            stop_now = (not dry_run) and (el_s >= survey_s) and (c_dir["state"] == "STOP")
            last_p_hit = float(c_dir["p_hit"])
            last_dm = math.hypot(m_xy[0] - px, m_xy[1] - py)
            g_xy_glob = (float(g_xy[0]) + win_ox, float(g_xy[1]) + win_oy)
            m_xy_glob = (float(m_xy[0]) + win_ox, float(m_xy[1]) + win_oy)
            path_glob = [(float(wx) + win_ox, float(wy) + win_oy) for (wx, wy) in path_p]
            mode_bear_cw = -math.degrees(math.atan2(m_xy_glob[1] - gy_rob, m_xy_glob[0] - gx_rob))
            rec_log = {
                "t": round(el_s, 2), "x": round(gx_rob, 3), "y": round(gy_rob, 3),
                "yaw_cw": round(pyaw, 1), "wheel_m": round(wm_m, 2),
                "win_origin": [round(win_ox, 2), round(win_oy, 2)],
                "c_a": round(l_ca, 1), "c_b": round(l_cb, 1),
                "cmd": [round(l_cmd[0], 2), round(l_cmd[1], 2), round(l_cmd[2], 2)],
                "enc_d": l_enc,
                "mode_xy": [round(m_xy_glob[0], 2), round(m_xy_glob[1], 2)],
                "mode_bear_cw": round(mode_bear_cw, 1),
                "goal_xy": [round(g_xy_glob[0], 2), round(g_xy_glob[1], 2)],
                "state": c_dir["state"], "q_t": round(float(c_dir["q_t"]), 3),
                "p_hit": round(last_p_hit, 3), "plan_ms": round(plan_ms, 1),
            }
            log_fp.write(json.dumps(rec_log) + "\\n")
            log_fp.flush()
            print(
                "[t={:4.1f}s] {:6s} xy=({:.2f},{:.2f}) yaw={:+5.1f} d={:.2f}m cmd=({:+.2f},{:+.2f},{:+.2f}) cA={:4.1f} cB={:4.1f} mode=({:.1f},{:.1f}) bear={:+4.0f} q={:.2f} plan={:.0f}ms".format(
                    el_s, c_dir["state"], gx_rob, gy_rob, pyaw, wm_m, l_cmd[0], l_cmd[1], l_cmd[2],
                    l_ca, l_cb, m_xy_glob[0], m_xy_glob[1], mode_bear_cw, c_dir["q_t"], plan_ms
                ),
                flush=True,
            )
            conn.send({
                "kind": "plan",
                "goal_xy": g_xy_glob,
                "mode_xy": m_xy_glob,
                "current_path": path_glob,
                "sweep_center_body": sc_body,
                "sweep_half_span": sh_span,
                "cal_speed_cap": c_dir["speed_cap_mps"],
                "p_hit": last_p_hit,
                "stop_triggered": stop_now,
            })
    except Exception as exc:
        try:
            conn.send({"kind": "error", "error": repr(exc)})
        except Exception:
            pass
    finally:
        if log_fp is not None:
            try:
                log_fp.close()
            except Exception:
                pass
        if wm is not None:
            wm.close()
        try:
            conn.close()
        except Exception:
            pass


def run_closed_loop(args) -> int:
    dry_run = not args.live
    mode_tag = "LIVE (WHEELS ENABLED!)" if not dry_run else "DRY-RUN (NO WHEEL MOTION)"
    print("=== V3-Omni Real-Robot Runner [{}] ===".format(mode_tag), flush=True)

    onnx_dir = ROOT / "models_onnx"
    trt_dir = ROOT / "engines_trt"
    origin_xy = (0.5 * args.extent_m, 0.5 * args.extent_m)

    console = Console8080Client(port=args.port)
    st0 = console.get_status()
    tel0 = st0["telemetry"]
    if tel0["safety"]["estop_latched"]:
        raise RuntimeError("E-STOP is latched! Reset E-STOP before running.")
    if tel0["state"] != "IDLE":
        raise RuntimeError("8080 console state is {}, expected IDLE.".format(tel0["state"]))
    if not all(tel0["hardware"].values()):
        raise RuntimeError("Hardware not ready: {}".format(tel0["hardware"]))
    console.heading_offset_deg = float(tel0["chassis"]["heading_offset_deg"])

    scan_rx = RosScanReceiver()
    scan_rx.start()
    r_init, a_init, age_init, seq_init = None, None, 999.0, 0
    t_wait0 = time.monotonic()
    while time.monotonic() - t_wait0 < 5.0:
        r_init, a_init, age_init, seq_init = scan_rx.latest()
        if r_init is not None and age_init < 1.5:
            break
        time.sleep(0.1)
    if r_init is None or age_init > 1.5:
        scan_rx.stop()
        raise RuntimeError(
            "No fresh ROS /scan LiDAR available after 5.0s (age={:.2f}s)! {}".format(
                age_init, _diagnose_8090_lidar()
            )
        )

    nav_ctrl = LidarGridNavigator(
        safety_radius_m=0.38,
        safety_cfg=OmniSafetyConfig(
            safety_margin_m=0.115,
            hard_capsule_margin_m=0.085,
            a_max_m_s2=2.6,  # Real Rosmaster X3 needs >=0.14 m/s step to break floor stiction deadzone!
        ),
    )

    log_dir = ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / time.strftime("v3_omni_%Y%m%d_%H%M%S.jsonl")
    survey_s = 3.6

    # Spawn isolated OS process for V3-Omni World Model + Belief + EIG (ZERO GIL contention with 8080 WS/15Hz ctrl!)
    mp_ctx = mp.get_context("spawn")
    parent_conn, child_conn = mp_ctx.Pipe(duplex=True)
    planner_proc = mp_ctx.Process(
        target=_planner_process_main,
        args=(
            child_conn, str(onnx_dir), str(trt_dir), args.backend,
            args.extent_m, args.freq_mhz, dry_run, survey_s, str(log_path),
        ),
        daemon=True,
    )
    planner_proc.start()
    child_conn.close()

    if not parent_conn.poll(20.0):
        planner_proc.terminate()
        scan_rx.stop()
        raise RuntimeError("Planner process startup timed out (20s)!")
    init_msg = parent_conn.recv()
    if init_msg.get("kind") != "ready":
        planner_proc.terminate()
        scan_rx.stop()
        raise RuntimeError("Planner process init failed: {}".format(init_msg))
    print("Loaded V3-Omni World Model (isolated process): backend={} extent={}m".format(
        init_msg["backend"], args.extent_m
    ), flush=True)

    sweep_id = None
    try:
        console.connect_ws()
        console.post("/api/control/claim", {"force": True})
        sw = console.post("/api/sweep/start", {
            "mode": "monitor",
            "sample_rate_hz": 10000000,
            "gain_db": 40,
            "gain_b_db": 40,
            "bands": [{"id": "v3", "label": "V3-Omni 3GHz", "center_hz": int(round(args.freq_mhz * 1e6))}],
        })
        sweep_id = sw.get("sweep_id") or sw.get("op_id")
        print("Monitor sweep started: sweep_id={} | log={}".format(sweep_id, log_path), flush=True)

        bias_samples: List[float] = []
        t_bias0 = time.monotonic()
        sig_mask = None
        ref_mask = None
        yaw_cw = 0.0
        odom_x, odom_y = origin_xy[0], origin_xy[1]
        wheel_m = 0.0
        prev_imu_t = None
        prev_gyro_w = 0.0
        prev_spd_t = None
        prev_vx, prev_vy = 0.0, 0.0
        cmd_vx_prev, cmd_vy_prev = 0.0, 0.0
        last_cmd = (0.0, 0.0, 0.0)
        enc_base = None
        prev_enc = None
        enc_deltas = [0, 0, 0, 0]
        gyro_bias = 0.0
        calibrated = False

        lag_s = 0.110
        cmd_hist: Deque[Tuple[float, float, float]] = deque()
        # Uninterrupted full-sweep gimbal state machine:
        # Phase 0: slew to left limit (-122 deg, s1=178), then sweep full -122 -> +142 during SURVEY,
        # and only refresh [sweep_lo_locked, sweep_hi_locked] at pass endpoints!
        sweep_phase = "INIT_LEFT"
        sweep_dir = +1
        sweep_lo_locked = -122.0
        sweep_hi_locked = 142.0
        sweep_pass_start_t = 0.0
        last_s1_sent = -999
        last_gimbal_cmd_t = 0.0
        last_ctrl_t = 0.0
        last_rf_t = time.monotonic()
        last_rf_feed_t = 0.0
        last_rf_feed_world_cw = 999.0
        t_run0 = time.monotonic()

        est_x, est_y, est_yaw = origin_xy[0], origin_xy[1], 0.0
        last_scan_pose = (est_x, est_y, est_yaw)
        lidar_ranges_cur = r_init
        lidar_angles_cur = a_init
        last_lidar_seq = seq_init
        lidar_scans_buf: List[Tuple[float, float, float, np.ndarray, np.ndarray]] = [
            (est_x, est_y, est_yaw, r_init, a_init)
        ]

        cur_goal_xy = origin_xy
        cur_mode_xy = origin_xy
        cur_path = [origin_xy]
        cur_sc = 0.0
        cur_sh = 132.0
        cur_sp_cap = None
        cur_p_hit = 0.0
        parallax_sign = 1.0
        parallax_flip_t = 0.0
        last_ca, last_cb = 0.0, 0.0
        rf_buffer: List[RFObservationRecord] = []
        planner_busy = False
        last_plan_send_t = 0.0

        while True:
            now = time.monotonic()
            elapsed = now - t_run0
            if elapsed >= args.max_time or wheel_m >= args.max_dist:
                print("Budget reached (t={:.1f}s, d={:.2f}m). Stopping.".format(elapsed, wheel_m), flush=True)
                break
            if now - last_rf_t > 5.0 and elapsed > 4.0:
                raise RuntimeError("RF spectrum stream timeout (>5s)!")

            # Non-blocking poll for finished plan from isolated Planner Process
            while parent_conn.poll(0.0):
                pmsg = parent_conn.recv()
                if pmsg.get("kind") == "error":
                    raise RuntimeError("Planner process error: {}".format(pmsg.get("error")))
                if pmsg.get("kind") == "plan":
                    planner_busy = False
                    cur_goal_xy = pmsg["goal_xy"]
                    cur_mode_xy = pmsg.get("mode_xy") or cur_goal_xy
                    cur_path = pmsg["current_path"]
                    cur_sc = float(pmsg["sweep_center_body"])
                    cur_sh = float(pmsg["sweep_half_span"])
                    cur_sp_cap = pmsg["cal_speed_cap"]
                    cur_p_hit = float(pmsg.get("p_hit", 0.0))
                    if pmsg.get("stop_triggered"):
                        print("=== V3-Omni AUTONOMOUS STOP TRIGGERED! ===", flush=True)
                        console.post("/api/chassis/stop", {})
                        return 0

            # Dispatch next planning tick when Planner Process is idle (~2.2 Hz)
            if (not planner_busy) and calibrated and len(rf_buffer) > 0 and (now - last_plan_send_t >= 0.45):
                parent_conn.send({
                    "kind": "tick",
                    "recs": rf_buffer,
                    "pose": (est_x, est_y, est_yaw),
                    "wheel_m": wheel_m,
                    "elapsed": elapsed,
                    "c_a": last_ca,
                    "c_b": last_cb,
                    "cmd": last_cmd,
                    "enc_d": list(enc_deltas),
                    "lidar_scans": lidar_scans_buf,
                })
                rf_buffer = []
                lidar_scans_buf = []
                planner_busy = True
                last_plan_send_t = now

            rx_t, msg = console.recv_ws(timeout=0.05)
            if msg is None:
                continue
            if msg.get("sweep_id") != sweep_id:
                continue
            mtype = msg.get("type")
            mdata = msg.get("data") or {}
            now = rx_t

            if mtype == "spectrum_config":
                freqs = np.asarray(mdata["freqs_mhz"], dtype=np.float64)
                df = np.abs(freqs - float(args.freq_mhz))
                sig_mask = (df > 0.2) & (df < 1.9)
                ref_mask = (df > 2.6) & (df < 3.9)
                continue

            if mtype == "telemetry":
                saf = mdata.get("safety") or {}
                hw = mdata.get("hardware") or {}
                ch = mdata.get("chassis") or {}
                if saf.get("estop_latched") or (not saf.get("control_owned")) or (not all(hw.values())):
                    raise RuntimeError("Safety interlock tripped! saf={} hw={}".format(saf, hw))
                imu_age = ch.get("imu_age_ms")
                if imu_age is None or float(imu_age) > 250.0:
                    raise RuntimeError("IMU stale: {} ms".format(imu_age))

                gz = float(ch.get("gyro_z_rad_s", 0.0))
                if not calibrated:
                    bias_samples.append(gz)
                    if (now - t_bias0 >= 0.25) and len(bias_samples) >= 3:
                        gyro_bias = float(np.mean(bias_samples))
                        calibrated = True
                        prev_imu_t = now
                        prev_gyro_w = 0.0
                        print("Gyro bias calibrated: {:.5f} rad/s".format(gyro_bias), flush=True)
                    continue

                w_rad = gz - gyro_bias
                dt_imu = now - prev_imu_t if prev_imu_t is not None else 0.0
                if 0.0 <= dt_imu <= 0.25:
                    yaw_cw = wrap_deg(yaw_cw - math.degrees(0.5 * (prev_gyro_w + w_rad) * dt_imu))
                prev_imu_t = now
                prev_gyro_w = w_rad

                # Dual-source odometry: primary speed_report (exact Rosmaster calibration), encoder-mean fallback!
                sr = ch.get("speed_report") or {}
                sv = sr.get("values") or [0.0, 0.0, 0.0]
                s_stamp = float(sr.get("stamp", 0.0))
                spd_integrated = False
                if 0.0 <= (now - s_stamp) < 0.35 and len(sv) >= 3:
                    vx_m, vy_m = float(sv[0]), float(sv[1])
                    if prev_spd_t is not None:
                        dt_v = s_stamp - prev_spd_t
                        if 0.0 < dt_v <= 0.35:
                            vxm = 0.5 * (prev_vx + vx_m)
                            vym = 0.5 * (prev_vy + vy_m)
                            ds_m = math.hypot(vxm, vym) * dt_v
                            wheel_m += ds_m
                            yaw_ccw = -math.radians(yaw_cw)
                            odom_x += (vxm * math.cos(yaw_ccw) - vym * math.sin(yaw_ccw)) * dt_v
                            odom_y += (vxm * math.sin(yaw_ccw) + vym * math.cos(yaw_ccw)) * dt_v
                            spd_integrated = True
                    prev_spd_t = s_stamp
                    prev_vx, prev_vy = vx_m, vy_m

                er = ch.get("encoder_report") or {}
                ev = er.get("values") or []
                if len(ev) == 4:
                    ev_i = [int(v) for v in ev]
                    if enc_base is None:
                        enc_base = ev_i
                        prev_enc = ev_i
                    enc_deltas = [ev_i[k] - enc_base[k] for k in range(4)]
                    if (not spd_integrated) and prev_enc is not None:
                        # Conservative fallback forward displacement if speed_report briefly drops
                        d_ticks = [ev_i[k] - prev_enc[k] for k in range(4)]
                        mean_fwd_m = (sum(d_ticks) / 4.0) / 11000.0
                        if abs(mean_fwd_m) < 0.20 and abs(mean_fwd_m) > 1e-4:
                            wheel_m += abs(mean_fwd_m)
                            yaw_ccw = -math.radians(yaw_cw)
                            odom_x += mean_fwd_m * math.cos(yaw_ccw)
                            odom_y += mean_fwd_m * math.sin(yaw_ccw)
                    prev_enc = ev_i

                # Exact IMU yaw + wheel odometry (eliminates sparse-54-ray hallway scan-matcher 40 cm jumps!)
                est_x, est_y, est_yaw = odom_x, odom_y, yaw_cw

                lr, la, l_age, l_seq = scan_rx.latest()
                if lr is not None and l_age < 0.60:
                    lidar_ranges_cur = lr
                    lidar_angles_cur = la
                    if l_seq != last_lidar_seq:
                        last_lidar_seq = l_seq
                        last_scan_pose = (est_x, est_y, est_yaw)
                        lidar_scans_buf.append((est_x, est_y, est_yaw, lr, la))
                        if len(lidar_scans_buf) > 4:
                            lidar_scans_buf = lidar_scans_buf[-4:]
                elif (not dry_run) and l_age >= 0.60:
                    console.post("/api/chassis/stop", {})
                    continue

                # Rock-steady 15 Hz safe control loop paced by real wall clock (ZERO occ.update() stall, ZERO burst!)
                wall_now = time.monotonic()
                if (not dry_run) and elapsed >= survey_s and (wall_now - last_ctrl_t >= 0.066):
                    last_ctrl_t = wall_now
                    dist_g = math.hypot(est_x - cur_goal_xy[0], est_y - cur_goal_xy[1])
                    # Align nose toward A* obstacle-free path lookahead when available (not blindly through a wall!)
                    steer_xy = cur_goal_xy
                    if len(cur_path) > 1:
                        steer_xy = cur_path[-1]
                        for wx_p, wy_p in cur_path:
                            if math.hypot(wx_p - est_x, wy_p - est_y) >= 0.80:
                                steer_xy = (wx_p, wy_p)
                                break
                    bear_cw = -math.degrees(math.atan2(steer_xy[1] - est_y, steer_xy[0] - est_x))
                    head_err_cw = wrap_deg(bear_cw - est_yaw)
                    dm_now = math.hypot(est_x - cur_mode_xy[0], est_y - cur_mode_xy[1])

                    # 1. Pure geometric/probabilistic near-field speed taper (prevents 1.8s gimbal sweep smearing & overshoot!)
                    sp_cap = float(args.max_speed)
                    if dm_now < 1.5 or cur_p_hit >= 0.25:
                        sp_cap = min(sp_cap, 0.14)
                    elif dm_now < 2.8 or cur_p_hit >= 0.12:
                        sp_cap = min(sp_cap, 0.18)
                    if cur_sp_cap is not None:
                        sp_cap = min(sp_cap, float(cur_sp_cap))

                    # 2. CBF-safe Mecanum lateral parallax bias in near-field radial-tail regime (breaks 2m range ambiguity!)
                    strafe_bias = (0.0, 0.0)
                    strafe_active = (dm_now < 2.4) and (0.08 <= cur_p_hit < 0.62) and (dist_g > 0.35) and (dm_now > 0.20)
                    if strafe_active:
                        ux_m = (cur_mode_xy[0] - est_x) / dm_now
                        uy_m = (cur_mode_xy[1] - est_y) / dm_now
                        mode_b_cw = -math.degrees(math.atan2(uy_m, ux_m))
                        los_body_cw = wrap_deg(mode_b_cw - est_yaw)
                        left_b_cw = wrap_deg(los_body_cw - 90.0)
                        right_b_cw = wrap_deg(los_body_cw + 90.0)
                        fin_m = np.isfinite(lidar_ranges_cur)
                        da_l = np.abs(((lidar_angles_cur - left_b_cw + 180.0) % 360.0) - 180.0)
                        da_r = np.abs(((lidar_angles_cur - right_b_cw + 180.0) % 360.0) - 180.0)
                        rl = lidar_ranges_cur[fin_m & (da_l <= 28.0)]
                        rr = lidar_ranges_cur[fin_m & (da_r <= 28.0)]
                        clr_l = float(np.percentile(rl, 25)) if len(rl) > 0 else 2.0
                        clr_r = float(np.percentile(rr, 25)) if len(rr) > 0 else 2.0
                        cur_clr = clr_l if parallax_sign > 0 else clr_r
                        oth_clr = clr_r if parallax_sign > 0 else clr_l
                        if (cur_clr < 0.70 and oth_clr > cur_clr + 0.15) or (
                            wall_now - parallax_flip_t >= 3.6 and oth_clr >= 0.85
                        ):
                            parallax_sign = -parallax_sign
                            parallax_flip_t = wall_now
                        elif parallax_flip_t == 0.0:
                            parallax_sign = 1.0 if clr_l >= clr_r else -1.0
                            parallax_flip_t = wall_now
                        # Left of LOS = (-uy, +ux); Right of LOS = (+uy, -ux)
                        p_mag = min(0.10, 0.70 * sp_cap)
                        strafe_bias = (parallax_sign * (-uy_m) * p_mag, parallax_sign * (ux_m) * p_mag)

                    vx_eff = prev_vx if abs(prev_vx) >= abs(cmd_vx_prev) else 0.7 * cmd_vx_prev
                    vy_eff = prev_vy if abs(prev_vy) >= abs(cmd_vy_prev) else 0.7 * cmd_vy_prev

                    turn_thresh = 70.0 if strafe_active else 45.0
                    if dist_g > 0.45 and abs(head_err_cw) > turn_thresh:
                        vx_c, vy_c = 0.0, 0.0
                        vz_c = -math.copysign(min(0.75, max(0.35, 0.022 * abs(head_err_cw))), head_err_cw)
                    else:
                        vx_c, vy_c, vz_c, _ = nav_ctrl.compute_safe_mecanum_cmd(
                            est_x, est_y, est_yaw, cur_path, lidar_ranges_cur, lidar_angles_cur,
                            target_look_world_cw_deg=bear_cw, max_speed=sp_cap,
                            strafe_bias_world=strafe_bias,
                            vx_now=vx_eff, vy_now=vy_eff, scan_pose_xy_yaw=last_scan_pose,
                        )
                        if math.hypot(vx_c, vy_c) > 0.06:
                            vz_c = float(np.clip(vz_c, -0.45, 0.45))

                    cmd_vx_prev, cmd_vy_prev = vx_c, vy_c
                    last_cmd = (vx_c, vy_c, vz_c)

                    if abs(vx_c) < 0.01 and abs(vy_c) < 0.01 and abs(vz_c) < 0.02:
                        console.post("/api/chassis/stop", {})
                    else:
                        try:
                            console.post("/api/chassis/drive", {
                                "vx": float(np.clip(vx_c, -args.max_speed, args.max_speed)),
                                "vy": float(np.clip(vy_c, -args.max_speed, args.max_speed)),
                                "vz": float(np.clip(vz_c, -0.80, 0.80)),
                                "ttl_ms": 390,
                            })
                        except RuntimeError as exc:
                            if "Drive superseded by stop" in str(exc):
                                print("[WARN] Transient 8080 drive_epoch race (watchdog); continuing.", flush=True)
                            else:
                                raise
                continue

            if mtype == "spectrum_frame" and calibrated and sig_mask is not None:
                last_rf_t = now
                psd_a = np.asarray(mdata["psd_db"], dtype=np.float32)
                psd_b = np.asarray(mdata.get("psd_b_db") or psd_a, dtype=np.float32)
                c_a = band_power_db(psd_a, sig_mask) - band_power_db(psd_a, ref_mask)
                c_b = band_power_db(psd_b, sig_mask) - band_power_db(psd_b, ref_mask)
                last_ca, last_cb = float(c_a), float(c_b)

                az_body_cmd = wrap_deg(float(mdata["az_deg"]) - console.heading_offset_deg)
                cmd_hist.append((now, az_body_cmd, est_yaw))
                t_eff = now - lag_s
                while len(cmd_hist) >= 2 and cmd_hist[1][0] <= t_eff:
                    cmd_hist.popleft()
                if len(cmd_hist) >= 2:
                    t0_h, a0_h, y0_h = cmd_hist[0]
                    t1_h, a1_h, y1_h = cmd_hist[1]
                    alpha = (t_eff - t0_h) / max(1e-6, t1_h - t0_h)
                    obs_body = a0_h + alpha * wrap_deg(a1_h - a0_h)
                    obs_yaw = y0_h + alpha * wrap_deg(y1_h - y0_h)
                else:
                    obs_body, obs_yaw = cmd_hist[0][1], cmd_hist[0][2]
                obs_world_cw = wrap_deg(obs_body + obs_yaw)

                # Angular-paced RF ingestion (~5-6 Hz / >=14 deg spacing) so each 36-record V3-Omni keyframe
                # spans 2-3 FULL 360-deg sweeps instead of truncating after 3.0s at 12 Hz!
                dt_feed = now - last_rf_feed_t
                da_feed = abs(wrap_deg(obs_world_cw - last_rf_feed_world_cw))
                if dt_feed >= 0.17 or (dt_feed >= 0.09 and da_feed >= 14.0):
                    rf_buffer.append(RFObservationRecord(
                        t=elapsed, x=est_x, y=est_y, yaw_cw_deg=est_yaw,
                        rf_a_world_cw_deg=obs_world_cw, c_a_db=last_ca, c_b_db=last_cb,
                    ))
                    last_rf_feed_t = now
                    last_rf_feed_world_cw = obs_world_cw

                # Uninterrupted full-sweep gimbal state machine (ZERO mid-sweep restarts!)
                if sweep_phase == "INIT_LEFT":
                    if last_s1_sent != 178:
                        console.post("/api/gimbal/set", {"s1": 178, "smooth": True, "fast_aim": True})
                        last_s1_sent = 178
                        last_gimbal_cmd_t = now
                        sweep_pass_start_t = now
                    elif az_body_cmd <= -116.0 or (now - sweep_pass_start_t >= 1.4):
                        sweep_phase = "SWEEP"
                        sweep_dir = +1
                        sweep_lo_locked = -122.0
                        sweep_hi_locked = 142.0
                        console.post("/api/gimbal/set", {"s1": 2, "smooth": True, "fast_aim": True})
                        last_s1_sent = 2
                        last_gimbal_cmd_t = now
                        sweep_pass_start_t = now
                else:
                    reached_hi = (sweep_dir > 0) and (az_body_cmd >= sweep_hi_locked - 4.0)
                    reached_lo = (sweep_dir < 0) and (az_body_cmd <= sweep_lo_locked + 4.0)
                    pass_timeout = (now - sweep_pass_start_t) >= 2.6
                    if (reached_hi or reached_lo or pass_timeout) and (now - last_gimbal_cmd_t >= 0.35):
                        # Refresh locked sweep window ONLY at pass endpoints; guarantee >=190 deg span (full 360 w/ RF-B)!
                        if elapsed < survey_s:
                            sweep_lo_locked, sweep_hi_locked = -122.0, 142.0
                        else:
                            eff_sh = max(95.0, min(132.0, cur_sh))
                            lo_c = max(-122.0, cur_sc - eff_sh)
                            hi_c = min(142.0, cur_sc + eff_sh)
                            if (hi_c - lo_c) < 190.0:
                                if lo_c <= -121.0:
                                    hi_c = min(142.0, lo_c + 195.0)
                                elif hi_c >= 141.0:
                                    lo_c = max(-122.0, hi_c - 195.0)
                            sweep_lo_locked, sweep_hi_locked = lo_c, hi_c
                        sweep_dir = -sweep_dir
                        tgt_deg = sweep_hi_locked if sweep_dir > 0 else sweep_lo_locked
                        tgt_s1 = int(np.clip(round(97.0 + tgt_deg / -1.5), 0, 180))
                        console.post("/api/gimbal/set", {"s1": tgt_s1, "smooth": True, "fast_aim": True})
                        last_s1_sent = tgt_s1
                        last_gimbal_cmd_t = now
                        sweep_pass_start_t = now
    except KeyboardInterrupt:
        print("Interrupted by user (Ctrl-C). Stopping safely...", flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        try:
            parent_conn.send({"kind": "stop"})
        except Exception:
            pass
        for route, payload in [
            ("/api/chassis/stop", {}),
            ("/api/gimbal/stop", {}),
            ("/api/sweep/stop", {}),
            ("/api/gimbal/set", {"s1": 97, "smooth": True, "fast_aim": True}),
        ]:
            try:
                console.post(route, payload)
            except Exception:
                pass
        time.sleep(0.5)
        console.close()
        scan_rx.stop()
        planner_proc.join(timeout=3.0)
        if planner_proc.is_alive():
            planner_proc.terminate()
        try:
            parent_conn.close()
        except Exception:
            pass
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="V3-Omni Jetson Xavier NX Real-Robot Runner")
    ap.add_argument("--self-test", action="store_true", help="Offline TRT/ONNX & pipeline self-test (no hardware motion)")
    ap.add_argument("--probe", action="store_true", help="Read-only 8080 + ROS /scan connectivity probe")
    ap.add_argument("--live", action="store_true", help="Enable real wheel motion (default is safe --dry-run)")
    ap.add_argument("--backend", choices=["auto", "trt", "onnx"], default="auto")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--freq-mhz", type=float, default=3000.0)
    ap.add_argument("--extent-m", type=float, default=16.0)
    ap.add_argument("--max-speed", type=float, default=0.25, help="Conservative default real-robot speed cap (m/s)")
    ap.add_argument("--max-dist", type=float, default=20.0)
    ap.add_argument("--max-time", type=float, default=65.0)
    args = ap.parse_args()

    if args.self_test:
        return run_self_test(args.backend)
    if args.probe:
        return run_probe(args.port)
    return run_closed_loop(args)


if __name__ == "__main__":
    sys.exit(main())
'''

RUN_SH = '''#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_CORETYPE=ARMV8
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
unset PYTHONPATH
export PATH="/usr/local/cuda-10.2/bin:${PATH}"
export LD_LIBRARY_PATH="/usr/local/cuda-10.2/lib64:${LD_LIBRARY_PATH:-}"
cd "$(dirname "$0")"
exec python3 -u run_v3_omni_live.py "$@"
'''

BUILD_TRT_SH = '''#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_CORETYPE=ARMV8
TRTEXEC="/usr/src/tensorrt/bin/trtexec"
cd "$(dirname "$0")"
mkdir -p engines_trt
for name in geometry_encoder_v3_omni observation_model_v3_omni; do
  echo "=== Building TensorRT FP16 engine: ${name} ==="
  "${TRTEXEC}" \
    --onnx="models_onnx/${name}.onnx" \
    --saveEngine="engines_trt/${name}_fp16.engine" \
    --fp16 \
    --workspace=512
done
ls -lh engines_trt/
'''


def build() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    for sub in ["models", "control", "sim", "native", "models_onnx", "engines_trt", "logs"]:
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
    for pkg in ["models", "control", "sim", "native"]:
        (OUT_DIR / pkg / "__init__.py").write_text("", encoding="utf-8")

    # Copy & adapt Python 3.6-compatible core runtime modules
    py_files = [
        "native/em_geometry_omni.py",
        "models/omni_physics.py",
        "models/em_features.py",
        "models/em_features_v2.py",
        "models/em_features_v3_omni.py",
        "control/invariant_likelihood.py",
        "control/omni_safety_filter.py",
        "control/terminal_bayes_controller.py",
        "control/world_model_planner.py",
        "control/world_model_planner_v3_omni.py",
        "control/active_rf_lidar_tracker.py",
        "sim/gimbal_mecanum.py",
        "sim/lidar_sim.py",
        "sim/lidar_slam.py",
        "sim/receiver_b210.py",
    ]
    for rel in py_files:
        src = (ROOT / rel).read_text(encoding="utf-8")
        adapted = adapt_to_py36(src, rel)
        (OUT_DIR / rel).write_text(adapted, encoding="utf-8")

    shutil.copy2(ROOT / "native" / "em_geometry_omni.cpp", OUT_DIR / "native" / "em_geometry_omni.cpp")

    # Write pure-NumPy shims (zero Sionna/Mitsuba dependency on Jetson!)
    for rel, content in [
        ("sim/propagation_sionna.py", SIM_PROPAGATION_SHIM),
        ("sim/antenna_ht5.py", SIM_ANTENNA_SHIM),
        ("control/trt_world_model_v3_omni.py", TRT_WRAPPER),
        ("run_v3_omni_live.py", LIVE_RUNNER),
    ]:
        ast.parse(content, filename=rel, feature_version=(3, 6))
        (OUT_DIR / rel).write_text(content, encoding="utf-8")

    (OUT_DIR / "ros_scan_subscriber_py2.py").write_text(ROS_SCAN_HELPER_PY2, encoding="utf-8")
    (OUT_DIR / "run.sh").write_text(RUN_SH, encoding="utf-8")
    (OUT_DIR / "build_trt_engines.sh").write_text(BUILD_TRT_SH, encoding="utf-8")
    for exe in ["run.sh", "build_trt_engines.sh", "run_v3_omni_live.py", "ros_scan_subscriber_py2.py"]:
        (OUT_DIR / exe).chmod(0o755)

    # Copy ONNX models + manifest + frozen Val-12 stopping calibration
    for fn in [
        "geometry_encoder_v3_omni.onnx",
        "observation_model_v3_omni.onnx",
        "rf_encoder_v3_omni.onnx",
        "manifest_v3_omni.json",
    ]:
        shutil.copy2(ROOT / "deployment" / "v3_omni_scaled" / fn, OUT_DIR / "models_onnx" / fn)

    # Copy compact Val-12 stopping calibration (V3_Omni entry)
    full_cal = json.loads((ROOT / "data" / "ieee_cl_results" / "val12_stopping_calibration.json").read_text(encoding="utf-8"))
    compact_cal = {"V3_Omni": full_cal["V3_Omni"]}
    (OUT_DIR / "models_onnx" / "val12_stopping_calibration.json").write_text(
        json.dumps(compact_cal, indent=2), encoding="utf-8"
    )

    # Pack tarball
    with tarfile.open(TAR_PATH, "w:gz") as tf:
        for p in sorted(OUT_DIR.rglob("*")):
            tf.add(p, arcname=p.relative_to(OUT_DIR))

    sz_mb = TAR_PATH.stat().st_size / (1024 * 1024)
    print(f"Built Python 3.6.9-verified Jetson bundle: {TAR_PATH} ({sz_mb:.2f} MB)")


if __name__ == "__main__":
    build()
