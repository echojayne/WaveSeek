"""Custom HTOOL HT5 PCB Log-Periodic Antenna (1.3-10 GHz, H-pol) for Sionna RT 2.2.1.

Aligned to datasheet + real indoor 360-deg measurement envelope:
- 3 dB horizontal beamwidth: 73.0 deg (measured 70-76 deg)
- 6 dB horizontal beamwidth: ~103.2 deg (measured 100-114 deg)
- Front-to-back ratio: 17.0 dB (measured 14.8-19.6 dB)
- Nominal boresight gain: 7.5 dBi (datasheet 6-9 dBi)
- Polarization: Horizontal linear ('H') because the PCB LPDA is mounted horizontally flat.
"""

from __future__ import annotations

import math
import numpy as np

try:
    import drjit as dr
    import mitsuba as mi
    from sionna.rt.antenna_pattern import (
        PolarizedAntennaPattern,
        antenna_pattern_registry,
        register_antenna_pattern,
    )
    _HAS_SIONNA = True
except ImportError:
    dr = None  # type: ignore
    mi = None  # type: ignore
    PolarizedAntennaPattern = object  # type: ignore
    _HAS_SIONNA = False

HT5_PHI_3DB_DEG = 73.0
HT5_THETA_3DB_DEG = 65.0
HT5_A_MAX_DB = 17.0
HT5_G_MAX_DBI = 7.5


def v_ht5_pattern(theta: mi.Float, phi: mi.Float) -> mi.Complex2f:
    """Base scalar field pattern for HTOOL HT5 (converted to H-pol via PolarizedAntennaPattern)."""
    # Wrap phi to [-pi, pi]
    phi = phi + dr.pi
    phi = phi - dr.floor(phi / (2.0 * dr.pi)) * 2.0 * dr.pi
    phi = phi - dr.pi

    phi_3db = HT5_PHI_3DB_DEG * dr.pi / 180.0
    theta_3db = HT5_THETA_3DB_DEG * dr.pi / 180.0
    a_max = HT5_A_MAX_DB
    sla_v = HT5_A_MAX_DB
    g_max = HT5_G_MAX_DBI

    a_h = -dr.minimum(12.0 * dr.square(phi / phi_3db), a_max)
    a_v = -dr.minimum(12.0 * dr.square((theta - dr.pi / 2.0) / theta_3db), sla_v)
    a_db = -dr.minimum(-(a_v + a_h), a_max) + g_max
    c_field = dr.sqrt(dr.power(10.0, a_db / 10.0))
    return mi.Complex2f(c_field, 0.0)


def ht5_pattern_factory(
    *,
    polarization: str = "H",
    polarization_model: str = "tr38901_2",
) -> PolarizedAntennaPattern:
    return PolarizedAntennaPattern(
        v_pattern=v_ht5_pattern,
        polarization=polarization,
        polarization_model=polarization_model,
    )


def register_ht5_pattern(name: str = "ht5") -> None:
    """Register the custom HTOOL HT5 pattern into Sionna RT if not already registered."""
    if name not in antenna_pattern_registry.list():
        register_antenna_pattern(name, ht5_pattern_factory)


def ht5_gain_db_numpy(
    theta_rad: np.ndarray,
    phi_rad: np.ndarray,
    phi_3db_deg: float = HT5_PHI_3DB_DEG,
    theta_3db_deg: float = HT5_THETA_3DB_DEG,
    a_max_db: float = HT5_A_MAX_DB,
    g_max_dbi: float = HT5_G_MAX_DBI,
) -> np.ndarray:
    """NumPy equivalent of the HT5 power gain G(theta, phi) in dBi (for L1 fast path evaluation & belief models)."""
    phi = ((phi_rad + math.pi) % (2.0 * math.pi)) - math.pi
    phi_3db = math.radians(phi_3db_deg)
    theta_3db = math.radians(theta_3db_deg)
    a_h = -np.minimum(12.0 * (phi / phi_3db) ** 2, a_max_db)
    a_v = -np.minimum(12.0 * ((theta_rad - 0.5 * math.pi) / theta_3db) ** 2, a_max_db)
    return -np.minimum(-(a_v + a_h), a_max_db) + g_max_dbi


def ht5_field_amp_numpy(theta_rad: np.ndarray, phi_rad: np.ndarray) -> np.ndarray:
    """Linear electric-field amplitude factor 10^(G_dBi / 20)."""
    return np.power(10.0, ht5_gain_db_numpy(theta_rad, phi_rad) / 20.0)
