"""Single-source-of-truth V3-Omni physics constants, height quadrature, and alignment assertions.

Prevents silent mismatch between Omnidirectional TX (`tx_pattern="iso"`) datasets, trained V3-Omni
ONNX models, open-loop replays, and closed-loop Sionna RT benchmarks.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from sim.propagation_sionna import DualAntennaGeometry

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OMNI_CONFIG_PATH = ROOT / "configs" / "physics_omni_iso_h.yaml"

# Exact free-space 1m reference helper and verified dataset TX height prior Uniform(0.38, 0.95) m
C_LIGHT_MPS = 299_792_458.0
FSPL_1M_3GHZ_DB = -41.99


def fspl_1m_db(frequency_hz: float = 3.0e9) -> float:
    """Free-space gain at 1.0 m in dB: 20*log10(c / (4*pi*f_c)). Equals -41.987 dB at 3.0 GHz, -43.326 dB at 3.5 GHz."""
    return float(20.0 * math.log10(C_LIGHT_MPS / (4.0 * math.pi * float(frequency_hz))))
TX_Z_MIN_M = 0.38
TX_Z_MAX_M = 0.95

# Exact 3-point Gauss-Legendre quadrature on [TX_Z_MIN_M, TX_Z_MAX_M]
_GL3_MID = 0.5 * (TX_Z_MIN_M + TX_Z_MAX_M)
_GL3_HALF = 0.5 * (TX_Z_MAX_M - TX_Z_MIN_M)
_GL3_OFFSET = math.sqrt(3.0 / 5.0) * _GL3_HALF

Z_NODES_OMNI = np.array(
    [_GL3_MID - _GL3_OFFSET, _GL3_MID, _GL3_MID + _GL3_OFFSET],
    dtype=np.float32,
)
Z_PRIOR_OMNI = np.array([5.0 / 18.0, 4.0 / 9.0, 5.0 / 18.0], dtype=np.float32)
LOG_Z_PRIOR_OMNI = np.log(Z_PRIOR_OMNI.astype(np.float64))

OMNI_FEATURE_VERSION = "omni_v3_134"
OMNI_INPUT_DIM = 134
OMNI_HEIGHT_NODES = 3
OMNI_OUT_PER_HEIGHT = 51
OMNI_RAW_OUT_DIM = OMNI_HEIGHT_NODES * OMNI_OUT_PER_HEIGHT  # 153
OMNI_ANGLE_COUNT = 6

DEFAULT_DUAL_GEOM = DualAntennaGeometry()


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()[:16]


def load_omni_physics_spec(path: Path = DEFAULT_OMNI_CONFIG_PATH) -> Dict[str, Any]:
    """Load the Omni physics alignment spec (works without requiring PyYAML if absent)."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(text)
    except Exception:
        # Canonical fallback matching physics_omni_iso_h.yaml
        data = {
            "profile_name": "omni_iso_h",
            "schema_version": "3.0",
            "physics": {
                "carrier_hz": 3.0e9,
                "fspl_1m_db": FSPL_1M_3GHZ_DB,
                "tx": {
                    "pattern": "iso",
                    "polarization": "H",
                    "azimuth_invariant": True,
                    "height_prior": {"type": "uniform", "min_m": TX_Z_MIN_M, "max_m": TX_Z_MAX_M},
                    "height_nodes_m": Z_NODES_OMNI.tolist(),
                    "height_prior_weights": Z_PRIOR_OMNI.tolist(),
                },
                "rx": {
                    "pattern": "dual_staggered_ht5",
                    "polarization": "H",
                    "height_a_m": DEFAULT_DUAL_GEOM.rf_a_height_m,
                    "height_b_m": DEFAULT_DUAL_GEOM.rf_b_height_m,
                    "radial_offset_m": DEFAULT_DUAL_GEOM.phase_center_radial_m,
                    "lateral_offset_m": DEFAULT_DUAL_GEOM.lateral_half_sep_m,
                },
            },
            "model": {
                "version": "v3_omni",
                "feature_version": OMNI_FEATURE_VERSION,
                "input_features": OMNI_INPUT_DIM,
                "angle_count": OMNI_ANGLE_COUNT,
                "height_nodes": OMNI_HEIGHT_NODES,
                "out_per_height": OMNI_OUT_PER_HEIGHT,
                "total_raw_outputs": OMNI_RAW_OUT_DIM,
                "extent_m": 16.0,
                "global_candidates": 768,
                "local_candidates": 256,
                "onnx_opset": 13,
                "onnx_static_batch": 256,
            },
        }
    data["physics_config_hash"] = compute_file_sha256(p) if p.exists() else "canonical"
    return data


def assert_omni_dataset_manifest(data_dir: Path) -> Tuple[Dict[str, Any], str]:
    """Hard-assert that a dataset directory is Omnidirectional TX (`tx_pattern == 'iso'`)."""
    mf_path = Path(data_dir) / "manifest.json"
    if not mf_path.exists():
        raise FileNotFoundError(f"Missing Omni dataset manifest at {mf_path}")
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    tx_pat = mf.get("tx_pattern")
    rx_pat = mf.get("rx_pattern")
    assert tx_pat == "iso", (
        f"PHYSICS MISMATCH: Expected Omnidirectional dataset tx_pattern='iso', got {tx_pat!r} in {mf_path}"
    )
    assert rx_pat == "dual_staggered_ht5", (
        f"PHYSICS MISMATCH: Expected rx_pattern='dual_staggered_ht5', got {rx_pat!r} in {mf_path}"
    )
    return mf, compute_file_sha256(mf_path)


def assert_omni_model_manifest(manifest: Dict[str, Any]) -> None:
    """Hard-assert that a deployed V3-Omni manifest matches the active Omni physics contract."""
    assert manifest.get("tx_pattern") == "iso", f"Model manifest tx_pattern mismatch: {manifest.get('tx_pattern')!r}"
    assert manifest.get("rx_pattern") == "dual_staggered_ht5", f"Model manifest rx_pattern mismatch: {manifest.get('rx_pattern')!r}"
    assert manifest.get("tx_polarization") == "H", f"Model manifest tx_polarization mismatch: {manifest.get('tx_polarization')!r}"
    assert manifest.get("rx_polarization") == "H", f"Model manifest rx_polarization mismatch: {manifest.get('rx_polarization')!r}"
    assert manifest.get("feature_version") == OMNI_FEATURE_VERSION, (
        f"Feature version mismatch: {manifest.get('feature_version')!r} != {OMNI_FEATURE_VERSION!r}"
    )
    assert int(manifest.get("input_features", -1)) == OMNI_INPUT_DIM
    assert int(manifest.get("height_nodes", -1)) == OMNI_HEIGHT_NODES
    nodes = np.asarray(manifest.get("z_nodes_m", []), dtype=np.float32)
    assert nodes.shape == (OMNI_HEIGHT_NODES,) and np.allclose(nodes, Z_NODES_OMNI, atol=1e-3), (
        f"Height quadrature nodes mismatch: {nodes} vs {Z_NODES_OMNI}"
    )


def assert_omni_engine(eng: Any) -> None:
    """Hard-assert that a Sionna3GHzEngine instance is configured for Omnidirectional TX."""
    tx_pat = getattr(eng, "tx_pattern", None)
    assert tx_pat == "iso", (
        f"PHYSICS MISMATCH: Closed-loop engine tx_pattern={tx_pat!r} != 'iso'! "
        "Never evaluate Omni models or baselines on directional HT5 TX!"
    )


def height_interp_weights_numpy(z_true: np.ndarray, z_nodes: np.ndarray = Z_NODES_OMNI) -> np.ndarray:
    """Piecewise-linear interpolation weights [..., 3] over the 3 height quadrature nodes for continuous z_true.

    Clamps cleanly outside [z_nodes[0], z_nodes[-1]] to the nearest boundary node while preserving
    exact linear interpolation across both segments [z0, z1] and [z1, z2].
    """
    z = np.asarray(z_true, dtype=np.float32)
    z0, z1, z2 = float(z_nodes[0]), float(z_nodes[1]), float(z_nodes[2])
    w = np.zeros((*z.shape, 3), dtype=np.float32)

    low_mask = z <= z1
    t_lo = np.clip((z - z0) / max(1e-6, z1 - z0), 0.0, 1.0)
    t_hi = np.clip((z - z1) / max(1e-6, z2 - z1), 0.0, 1.0)

    w[..., 0] = np.where(low_mask, 1.0 - t_lo, 0.0)
    w[..., 1] = np.where(low_mask, t_lo, 1.0 - t_hi)
    w[..., 2] = np.where(low_mask, 0.0, t_hi)
    return w
