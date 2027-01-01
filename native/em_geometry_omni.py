"""ctypes loader for compiled C++ 2D DDA kernel (`native/libem_geometry_omni.so`) with seamless NumPy fallback."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Dict, Optional
import numpy as np

from models.em_features import trace_rays_dda_grid as _trace_rays_dda_numpy

_LIB_PATH = Path(__file__).resolve().parent / "libem_geometry_omni.so"
_LIB: Optional[ctypes.CDLL] = None

if _LIB_PATH.exists():
    try:
        _lib = ctypes.CDLL(str(_LIB_PATH))
        _lib.trace_rays_dda_batch_c.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        _lib.trace_rays_dda_batch_c.restype = None
        _lib.astar_grid_c.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        _lib.astar_grid_c.restype = ctypes.c_int32
        _LIB = _lib
    except Exception:
        _LIB = None


def has_native_dda() -> bool:
    return _LIB is not None


def trace_rays_dda_fast(
    p0_xy: np.ndarray,
    p1_xy: np.ndarray,
    occ_grid: np.ndarray,
    unk_grid: np.ndarray,
    clear_grid: np.ndarray,
    extent_m: float = 16.0,
) -> Dict[str, np.ndarray]:
    """Exact 1:1 C++ accelerated Amanatides & Woo 2D DDA (falls back transparently to NumPy if .so unavailable)."""
    if _LIB is None:
        return _trace_rays_dda_numpy(p0_xy, p1_xy, occ_grid, unk_grid, clear_grid, extent_m=extent_m)

    N = len(p0_xy)
    G = int(occ_grid.shape[0])
    p0 = np.ascontiguousarray(p0_xy, dtype=np.float64)
    p1 = np.ascontiguousarray(p1_xy, dtype=np.float64)
    occ = np.ascontiguousarray(occ_grid > 0.5, dtype=np.uint8)
    unk = np.ascontiguousarray(unk_grid > 0.5, dtype=np.uint8)
    clr = np.ascontiguousarray(clear_grid, dtype=np.float32)

    out_dist = np.empty(N, dtype=np.float32)
    out_n_wall = np.empty(N, dtype=np.float32)
    out_l_occ = np.empty(N, dtype=np.float32)
    out_l_unk = np.empty(N, dtype=np.float32)
    out_unk_frac = np.empty(N, dtype=np.float32)
    out_first_hit_frac = np.empty(N, dtype=np.float32)
    out_last_exit_frac = np.empty(N, dtype=np.float32)
    out_mean_clear = np.empty(N, dtype=np.float32)
    out_min_clear = np.empty(N, dtype=np.float32)
    out_has_hit = np.empty(N, dtype=np.uint8)

    _LIB.trace_rays_dda_batch_c(
        ctypes.c_int32(N),
        ctypes.c_int32(G),
        ctypes.c_double(float(extent_m)),
        p0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        p1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        occ.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        unk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        clr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_dist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_n_wall.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_l_occ.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_l_unk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_unk_frac.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_first_hit_frac.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_last_exit_frac.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_mean_clear.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_min_clear.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_has_hit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )

    return {
        "dist": out_dist,
        "n_wall": out_n_wall,
        "l_occ": out_l_occ,
        "l_unk": out_l_unk,
        "unk_frac": out_unk_frac,
        "first_hit_dist": out_first_hit_frac * out_dist,
        "last_exit_dist": out_last_exit_frac * out_dist,
        "first_hit_frac": out_first_hit_frac,
        "last_exit_frac": out_last_exit_frac,
        "mean_clear": out_mean_clear,
        "min_clear": out_min_clear,
        "has_hit": out_has_hit.astype(bool),
    }


def astar_grid_fast(
    blocked: np.ndarray,
    clearance: np.ndarray,
    s_cell: tuple[int, int],
    g_cell: tuple[int, int],
) -> Optional[list[tuple[int, int]]]:
    """Fast C++ 8-connected A* matching LidarGridNavigator.plan_path 1:1 (returns None if .so unavailable)."""
    if _LIB is None:
        return None
    nx, ny = blocked.shape
    blk = np.ascontiguousarray(blocked, dtype=np.uint8)
    clr = np.ascontiguousarray(clearance, dtype=np.float32)
    max_out = nx * ny
    out_ix = np.empty(max_out, dtype=np.int32)
    out_iy = np.empty(max_out, dtype=np.int32)
    n_pts = int(_LIB.astar_grid_c(
        ctypes.c_int32(nx),
        ctypes.c_int32(ny),
        blk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        clr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int32(int(s_cell[0])),
        ctypes.c_int32(int(s_cell[1])),
        ctypes.c_int32(int(g_cell[0])),
        ctypes.c_int32(int(g_cell[1])),
        ctypes.c_int32(max_out),
        out_ix.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_iy.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    ))
    if n_pts <= 0:
        return [s_cell]
    return [(int(out_ix[i]), int(out_iy[i])) for i in range(n_pts)]
