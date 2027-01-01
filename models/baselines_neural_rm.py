"""Faithfully Adapted Published Neural Radio-Map / EM World Model Baselines for IEEE CL Evaluation.

Implements three peer-reviewed neural radio-map architectures trained on the EXACT same 100-room
Sionna RT Omni-TX dataset (`dataset_140rooms_dense_omni`) using ONLY observable 2D LiDAR SLAM
occupancy geometry (ZERO privileged ground-truth wall material maps!) and equal HT5 antenna pattern
information, wrapped in a unified `NeuralRadioMapWorldModelAdapter` compatible with
`WorldModelV3OmniBelief` (identical shift-invariant profile likelihood, 3-height marginalization,
location EIG planner, Bayesian terminal stop, and `OmniSafetyFilter`):

  1. `RadioUNet-C` (adapted)  — Levie, Yapar, Kutyniok & Caire, IEEE TWC, vol. 20, no. 6, 2021.
     Two-stage WNet convolutional encoder-decoder with skip connections (pure raster CNN, no explicit
     3GPP/wall-crossing physics prior).

  2. `IPP-Net` (adapted) ★    — Feng et al., IEEE ICASSP 2025 (arXiv:2501.06414, 2nd place ICASSP 2025).
     5-level encoder-decoder with 5 consecutive dilated convolutions (rates 1,2,4,2,1) + standard conv
     per block, conditioned on an explicit modified 3GPP TR 38.901 InH + DDA wall-crossing physics prior.

  3. `TransPathNet` (adapted) — Li et al., IEEE ICASSP 2025 (IEEE Xplore 10887939).
     Two-stage hierarchical Vision Transformer encoder (local-global aggregated attention) + Efficient
     Multiscale Convolutional Attention Decoder (EMCAD) + residual refinement stage, with FSPL,
     direct-transmission wall encoding, and spatial-frequency embeddings.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import onnxruntime as ort

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    nn = type("_DummyNN", (), {"Module": object})()  # type: ignore
    F = None  # type: ignore
    _HAS_TORCH = False

from models.omni_physics import (
    DEFAULT_DUAL_GEOM,
    OMNI_ANGLE_COUNT,
    OMNI_HEIGHT_NODES,
    Z_NODES_OMNI,
    Z_PRIOR_OMNI,
    fspl_1m_db,
)
from native.em_geometry_omni import trace_rays_dda_fast
from sim.antenna_ht5 import ht5_gain_db_numpy
from sim.propagation_sionna import DualAntennaGeometry

GRID_G = 64
NUM_AZ_BINS = 24
AZ_BINS_CW = np.linspace(-180.0, 180.0, NUM_AZ_BINS, endpoint=False, dtype=np.float32)  # 15 deg step

# Precompute cell centers for 64x64 grid in [0, 1] normalized coordinates
_CELL_U = (np.arange(GRID_G, dtype=np.float32) + 0.5) / float(GRID_G)
_GRID_UX, _GRID_UY = np.meshgrid(_CELL_U, _CELL_U, indexing="ij")  # [64, 64]
_FLAT_UX = _GRID_UX.reshape(-1)
_FLAT_UY = _GRID_UY.reshape(-1)


def compute_ht5_az_base_64(
    anchor_xy: Tuple[float, float],
    extent_m: float = 16.0,
    z_tx: float = 0.665,
    frequency_hz: float = 3.0e9,
    geom: DualAntennaGeometry = DEFAULT_DUAL_GEOM,
    mode: str = "rx_anchor",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact free-space + dual-HT5 24-angle gain base `[48, 64, 64]` on the 64x64 grid.

    Every neural radio-map baseline receives identical known HT5 antenna patterns (Codex Fairness Rule #3).
    - `mode == "rx_anchor"`: anchor is robot RX `(rx_x, rx_y)`; grid cells are candidate TXs `(tx_x, tx_y)`.
    - `mode == "tx_anchor"`: anchor is TX `(tx_x, tx_y)`; grid cells are RX positions `(rx_x, rx_y)`.
    """
    gx = _GRID_UX * float(extent_m)  # [64, 64]
    gy = _GRID_UY * float(extent_m)  # [64, 64]
    ax, ay = float(anchor_xy[0]), float(anchor_xy[1])

    if mode == "rx_anchor":
        dx = gx - ax
        dy = gy - ay
    else:
        dx = ax - gx
        dy = ay - gy

    d_xy = np.hypot(dx, dy)
    dz_a = float(z_tx - geom.rf_a_height_m)
    dz_b = float(z_tx - geom.rf_b_height_m)
    d3_a = np.maximum(0.15, np.sqrt(d_xy * d_xy + dz_a * dz_a))
    d3_b = np.maximum(0.15, np.sqrt(d_xy * d_xy + dz_b * dz_b))

    bear_ccw = np.arctan2(dy, dx)  # [64, 64] angle from RX -> TX
    th_a = np.arctan2(d_xy, dz_a).astype(np.float32)
    th_b = np.arctan2(d_xy, dz_b).astype(np.float32)

    fspl_ref = fspl_1m_db(frequency_hz)
    pl_a = fspl_ref - 20.0 * np.log10(d3_a)  # [64, 64]
    pl_b = fspl_ref - 20.0 * np.log10(d3_b)  # [64, 64]

    yaw_a_ccw = -np.deg2rad(AZ_BINS_CW)[:, None, None]  # [24, 1, 1]
    yaw_b_ccw = yaw_a_ccw + math.pi

    ga = ht5_gain_db_numpy(th_a[None, :, :], bear_ccw[None, :, :] - yaw_a_ccw)  # [24, 64, 64]
    gb = ht5_gain_db_numpy(th_b[None, :, :], bear_ccw[None, :, :] - yaw_b_ccw)  # [24, 64, 64]

    base_a = (pl_a[None, :, :] + ga).astype(np.float32)
    base_b = (pl_b[None, :, :] + gb).astype(np.float32)
    return base_a, base_b


def build_radio_map_inputs(
    geo_map: np.ndarray,            # [4, 64, 64]: occ, free, clearance, oob
    anchor_xy: Tuple[float, float],
    extent_m: float = 16.0,
    frequency_hz: float = 3.0e9,
    include_physics_prior: bool = True,
    mode: str = "rx_anchor",
) -> Tuple[np.ndarray, np.ndarray]:
    """Build observable 64x64 input raster for neural radio-map baselines (ZERO privileged material maps!).

    Returns:
        x_in:
          - If `include_physics_prior=False` (`RadioUNet-C`): [8, 64, 64]
              [occ, free, clearance, oob, anchor_blob, dx_norm, dy_norm, d_norm]
          - If `include_physics_prior=True` (`IPP-Net` & `TransPathNet`): [12, 64, 64]
              above 8 + [log_d_norm, n_wall_dda/4, l_occ_dda/2, pl_3gpp_inh_norm]
        ht5_base: [48, 64, 64] exact free-space + dual-HT5 angular gain base (known antenna pattern).
    """
    gx = _GRID_UX * float(extent_m)
    gy = _GRID_UY * float(extent_m)
    ax, ay = float(anchor_xy[0]), float(anchor_xy[1])
    dx = (gx - ax) / float(extent_m)
    dy = (gy - ay) / float(extent_m)
    d_m = np.hypot(gx - ax, gy - ay)
    d_norm = np.clip(d_m / float(extent_m), 0.0, 1.5).astype(np.float32)
    blob = np.exp(-0.5 * (d_m / 0.35) ** 2).astype(np.float32)

    base_a, base_b = compute_ht5_az_base_64(
        anchor_xy, extent_m=extent_m, z_tx=0.665, frequency_hz=frequency_hz, mode=mode
    )
    ht5_base = np.concatenate([base_a, base_b], axis=0)  # [48, 64, 64]

    if not include_physics_prior:
        x_in = np.concatenate([
            geo_map.astype(np.float32),
            np.stack([blob, dx.astype(np.float32), dy.astype(np.float32), d_norm], axis=0),
        ], axis=0)
        return x_in, ht5_base

    # Fast C++ 2D Amanatides-Woo DDA across all 4,096 grid cells (~0.25 ms!)
    tx_all = np.stack([_FLAT_UX * float(extent_m), _FLAT_UY * float(extent_m)], axis=-1).astype(np.float32)
    rx_all = np.broadcast_to(np.array([[ax, ay]], dtype=np.float32), tx_all.shape).copy()
    unk_grid = ((geo_map[0] < 0.5) & (geo_map[1] < 0.5) & (geo_map[3] < 0.5)).astype(np.float32)
    dda = trace_rays_dda_fast(
        rx_all, tx_all, geo_map[0], unk_grid, geo_map[2], extent_m=float(extent_m)
    )
    n_wall = np.minimum(6.0, dda["n_wall"]).reshape(GRID_G, GRID_G).astype(np.float32)
    l_occ = np.minimum(4.0, dda["l_occ"]).reshape(GRID_G, GRID_G).astype(np.float32)

    # Modified 3GPP TR 38.901 Table 7.4.1-1 InH-Office path-loss prior + Bresenham/DDA wall crossings
    # PL_InH_LOS(d3D, fc) = 32.4 + 17.3*log10(d3D) + 20*log10(fc_GHz)
    f_ghz = float(frequency_hz) * 1e-9
    d3d = np.maximum(0.25, np.sqrt(d_m * d_m + 0.24 * 0.24))
    pl_inh = 32.4 + 17.3 * np.log10(d3d) + 20.0 * math.log10(f_ghz) + 7.5 * n_wall
    pl_inh_norm = np.clip((pl_inh - 60.0) / 40.0, -1.5, 2.5).astype(np.float32)
    log_d_norm = np.clip(np.log10(d3d), -0.6, 1.5).astype(np.float32)

    x_in = np.concatenate([
        geo_map.astype(np.float32),
        np.stack([
            blob,
            dx.astype(np.float32),
            dy.astype(np.float32),
            d_norm,
            log_d_norm,
            n_wall / 4.0,
            l_occ / 2.0,
            pl_inh_norm,
        ], axis=0),
    ], axis=0)
    return x_in, ht5_base


# ==============================================================================
# Baseline 1: RadioUNet-C (WNet) — Levie et al., IEEE TWC 2021
# ==============================================================================

class _ConvBNReLU(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 3, p: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, k, padding=p, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _SingleUNet(nn.Module):
    """5-level convolutional U-Net matching RadioUNet's encoder-decoder with skip connections."""

    def __init__(self, in_ch: int, out_ch: int, base: int = 24):
        super().__init__()
        b = base
        self.e1 = nn.Sequential(_ConvBNReLU(in_ch, b), _ConvBNReLU(b, b))
        self.e2 = nn.Sequential(nn.MaxPool2d(2), _ConvBNReLU(b, b * 2), _ConvBNReLU(b * 2, b * 2))
        self.e3 = nn.Sequential(nn.MaxPool2d(2), _ConvBNReLU(b * 2, b * 4), _ConvBNReLU(b * 4, b * 4))
        self.e4 = nn.Sequential(nn.MaxPool2d(2), _ConvBNReLU(b * 4, b * 8), _ConvBNReLU(b * 8, b * 8))
        self.bot = nn.Sequential(nn.MaxPool2d(2), _ConvBNReLU(b * 8, b * 10), _ConvBNReLU(b * 10, b * 10))

        self.u4 = nn.ConvTranspose2d(b * 10, b * 8, 2, stride=2)
        self.d4 = nn.Sequential(_ConvBNReLU(b * 16, b * 8), _ConvBNReLU(b * 8, b * 8))
        self.u3 = nn.ConvTranspose2d(b * 8, b * 4, 2, stride=2)
        self.d3 = nn.Sequential(_ConvBNReLU(b * 8, b * 4), _ConvBNReLU(b * 4, b * 4))
        self.u2 = nn.ConvTranspose2d(b * 4, b * 2, 2, stride=2)
        self.d2 = nn.Sequential(_ConvBNReLU(b * 4, b * 2), _ConvBNReLU(b * 2, b * 2))
        self.u1 = nn.ConvTranspose2d(b * 2, b, 2, stride=2)
        self.d1 = nn.Sequential(_ConvBNReLU(b * 2, b), _ConvBNReLU(b, b))
        self.head = nn.Conv2d(b, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c1 = self.e1(x)
        c2 = self.e2(c1)
        c3 = self.e3(c2)
        c4 = self.e4(c3)
        bt = self.bot(c4)
        x = self.d4(torch.cat([self.u4(bt), c4], dim=1))
        x = self.d3(torch.cat([self.u3(x), c3], dim=1))
        x = self.d2(torch.cat([self.u2(x), c2], dim=1))
        x = self.d1(torch.cat([self.u1(x), c1], dim=1))
        return self.head(x)


class RadioUNetCAdapted(nn.Module):
    """RadioUNet-C WNet (Levie et al., IEEE TWC 2021) adapted for dual-HT5 angular radio maps."""

    def __init__(self, in_ch: int = 8, out_ang: int = 48, base: int = 24):
        super().__init__()
        self.cfg = {"arch": "RadioUNet-C", "in_ch": in_ch, "out_ang": out_ang, "base": base}
        self.unet1 = _SingleUNet(in_ch, out_ang, base=base)
        self.unet2 = _SingleUNet(in_ch + out_ang, out_ang + 2, base=base)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Returns (res_stage1 [B, 48, 64, 64], res_stage2 [B, 48, 64, 64], log_sig [B, 2, 64, 64])
        r1 = torch.tanh(self.unet1(x) / 30.0) * 55.0
        out2 = self.unet2(torch.cat([x, r1 / 25.0], dim=1))
        r2 = r1 + torch.tanh(out2[:, :48] / 18.0) * 25.0
        lsig = 0.65 + 2.20 * torch.sigmoid(out2[:, 48:50])  # sigma in [1.9, 17.3] dB
        return r1, r2, lsig


# ==============================================================================
# Baseline 2: IPP-Net — Feng et al., IEEE ICASSP 2025 (arXiv:2501.06414)
# ==============================================================================

class _IPPBlock(nn.Module):
    """Published IPP-Net block: 5 consecutive dilated convolutions + 1 standard conv + residual."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        ) if c_in != c_out else nn.Identity()

        # 5 consecutive dilated convolutions (rates 1, 2, 4, 2, 1) — captures long-range reflections!
        self.d1 = nn.Sequential(nn.Conv2d(c_out, c_out, 3, padding=1, dilation=1, groups=max(1, c_out // 16), bias=False), nn.BatchNorm2d(c_out), nn.SiLU(inplace=True))
        self.d2 = nn.Sequential(nn.Conv2d(c_out, c_out, 3, padding=2, dilation=2, groups=max(1, c_out // 16), bias=False), nn.BatchNorm2d(c_out), nn.SiLU(inplace=True))
        self.d3 = nn.Sequential(nn.Conv2d(c_out, c_out, 3, padding=4, dilation=4, groups=max(1, c_out // 16), bias=False), nn.BatchNorm2d(c_out), nn.SiLU(inplace=True))
        self.d4 = nn.Sequential(nn.Conv2d(c_out, c_out, 3, padding=2, dilation=2, groups=max(1, c_out // 16), bias=False), nn.BatchNorm2d(c_out), nn.SiLU(inplace=True))
        self.d5 = nn.Sequential(nn.Conv2d(c_out, c_out, 3, padding=1, dilation=1, groups=max(1, c_out // 16), bias=False), nn.BatchNorm2d(c_out), nn.SiLU(inplace=True))
        self.std_conv = nn.Sequential(
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.proj(x)
        h = self.d5(self.d4(self.d3(self.d2(self.d1(h0)))))
        return self.std_conv(h + h0)


class IPPNetAdapted(nn.Module):
    """IPP-Net (Feng et al., ICASSP 2025): 5-level dilated U-Net + modified 3GPP InH physics prior."""

    def __init__(self, in_ch: int = 12, out_ang: int = 48, base: int = 32):
        super().__init__()
        self.cfg = {"arch": "IPP-Net", "in_ch": in_ch, "out_ang": out_ang, "base": base}
        b = base
        # Learned wall attenuation scale Delta (Eq. in Feng et al. 2025)
        self.delta_wall_db = nn.Parameter(torch.tensor(7.5, dtype=torch.float32))

        self.e1 = _IPPBlock(in_ch, b)
        self.p1 = nn.MaxPool2d(2)
        self.e2 = _IPPBlock(b, b * 2)
        self.p2 = nn.MaxPool2d(2)
        self.e3 = _IPPBlock(b * 2, b * 4)
        self.p3 = nn.MaxPool2d(2)
        self.e4 = _IPPBlock(b * 4, b * 8)
        self.p4 = nn.MaxPool2d(2)
        self.e5 = _IPPBlock(b * 8, b * 12)

        self.u4 = nn.ConvTranspose2d(b * 12, b * 8, 2, stride=2)
        self.d4 = _IPPBlock(b * 16, b * 8)
        self.u3 = nn.ConvTranspose2d(b * 8, b * 4, 2, stride=2)
        self.d3 = _IPPBlock(b * 8, b * 4)
        self.u2 = nn.ConvTranspose2d(b * 4, b * 2, 2, stride=2)
        self.d2 = _IPPBlock(b * 4, b * 2)
        self.u1 = nn.ConvTranspose2d(b * 2, b, 2, stride=2)
        self.d1 = _IPPBlock(b * 2, b)
        self.head = nn.Conv2d(b, out_ang + 2, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Channel 9 is n_wall / 4.0 -> explicit learned wall attenuation prior `-Delta * L_ij`
        wall_prior = -F.softplus(self.delta_wall_db) * (x[:, 9:10] * 4.0)
        c1 = self.e1(x)
        c2 = self.e2(self.p1(c1))
        c3 = self.e3(self.p2(c2))
        c4 = self.e4(self.p3(c3))
        c5 = self.e5(self.p4(c4))
        h = self.d4(torch.cat([self.u4(c5), c4], dim=1))
        h = self.d3(torch.cat([self.u3(h), c3], dim=1))
        h = self.d2(torch.cat([self.u2(h), c2], dim=1))
        h = self.d1(torch.cat([self.u1(h), c1], dim=1))
        out = self.head(h)
        r = wall_prior + torch.tanh(out[:, :48] / 30.0) * 55.0
        lsig = 0.65 + 2.20 * torch.sigmoid(out[:, 48:50])
        return r, r, lsig


# ==============================================================================
# Baseline 3: TransPathNet — Li et al., IEEE ICASSP 2025 (IEEE Xplore 10887939)
# ==============================================================================

class _TransNeXtStage(nn.Module):
    """Hierarchical Transformer block with local depthwise conv + multi-head global self-attention."""

    def __init__(self, dim: int, num_heads: int = 4, sr_ratio: int = 1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.sr_ratio = sr_ratio
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.sr_norm = nn.LayerNorm(dim)
        else:
            self.sr = None
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Conv2d(dim, dim * 2, 1)
        self.dw = nn.Conv2d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2)
        self.fc2 = nn.Conv2d(dim * 2, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        q = self.norm1(x.flatten(2).transpose(1, 2))  # [B, HW, C]
        if self.sr is not None:
            kv = self.sr(x).flatten(2).transpose(1, 2)
            kv = self.sr_norm(kv)
        else:
            kv = q
        attn_out, _ = self.attn(q, kv, kv, need_weights=True, average_attn_weights=False)
        x = x + attn_out.transpose(1, 2).reshape(B, C, H, W)
        h = self.norm2(x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(B, C, H, W)
        h = self.fc2(F.gelu(self.dw(self.fc1(h))))
        return x + h


class _EMCADBlock(nn.Module):
    """Efficient Multiscale Convolutional Attention Decoder block (1x1 + 3x3 + 5x5 DW + SE gate)."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.GELU())
        self.dw3 = nn.Conv2d(c_out, c_out, 3, padding=1, groups=c_out, bias=False)
        self.dw5 = nn.Conv2d(c_out, c_out, 5, padding=2, groups=c_out, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_out, max(8, c_out // 4), 1),
            nn.GELU(),
            nn.Conv2d(max(8, c_out // 4), c_out, 1),
            nn.Sigmoid(),
        )
        self.fuse = nn.Sequential(nn.Conv2d(c_out, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        ms = F.gelu(self.bn(h + self.dw3(h) + self.dw5(h)))
        return self.fuse(ms * self.se(ms))


class TransPathNetAdapted(nn.Module):
    """Two-stage Hierarchical Transformer + EMCAD + Residual Refinement (Li et al., ICASSP 2025)."""

    def __init__(self, in_ch: int = 12, out_ang: int = 48):
        super().__init__()
        self.cfg = {"arch": "TransPathNet", "in_ch": in_ch, "out_ang": out_ang}
        self.delta_wall_db = nn.Parameter(torch.tensor(7.5, dtype=torch.float32))

        # Stage 1: 4-level Hierarchical Transformer Encoder (64 -> 32 -> 16 -> 8)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
        )
        self.t1 = _TransNeXtStage(48, num_heads=4, sr_ratio=4)
        self.down2 = nn.Conv2d(48, 96, 3, stride=2, padding=1)
        self.t2 = _TransNeXtStage(96, num_heads=4, sr_ratio=2)
        self.down3 = nn.Conv2d(96, 192, 3, stride=2, padding=1)
        self.t3 = _TransNeXtStage(192, num_heads=6, sr_ratio=1)
        self.down4 = nn.Conv2d(192, 320, 3, stride=2, padding=1)
        self.t4a = _TransNeXtStage(320, num_heads=8, sr_ratio=1)
        self.t4b = _TransNeXtStage(320, num_heads=8, sr_ratio=1)

        # EMCAD Multiscale Decoder
        self.up3 = nn.ConvTranspose2d(320, 192, 2, stride=2)
        self.dec3 = _EMCADBlock(384, 192)
        self.up2 = nn.ConvTranspose2d(192, 96, 2, stride=2)
        self.dec2 = _EMCADBlock(192, 96)
        self.up1 = nn.ConvTranspose2d(96, 48, 2, stride=2)
        self.dec1 = _EMCADBlock(96, 48)
        self.coarse_head = nn.Conv2d(48, out_ang, 1)

        # Stage 2: Multiscale Residual Refinement Network (Li et al., 2025 Stage-2)
        self.ref_net = nn.Sequential(
            _EMCADBlock(in_ch + out_ang, 64),
            _EMCADBlock(64, 64),
            nn.Conv2d(64, out_ang + 2, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        wall_prior = -F.softplus(self.delta_wall_db) * (x[:, 9:10] * 4.0)
        f1 = self.t1(self.stem(x))            # [B, 48, 64, 64]
        f2 = self.t2(self.down2(f1))          # [B, 96, 32, 32]
        f3 = self.t3(self.down3(f2))          # [B, 192, 16, 16]
        f4 = self.t4b(self.t4a(self.down4(f3)))  # [B, 320, 8, 8]

        d3 = self.dec3(torch.cat([self.up3(f4), f3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), f2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), f1], dim=1))

        r1 = wall_prior + torch.tanh(self.coarse_head(d1) / 30.0) * 55.0
        ref = self.ref_net(torch.cat([x, r1 / 25.0], dim=1))
        r2 = r1 + torch.tanh(ref[:, :48] / 15.0) * 20.0
        lsig = 0.65 + 2.20 * torch.sigmoid(ref[:, 48:50])
        return r1, r2, lsig


def build_neural_rm_model(arch_name: str) -> nn.Module:
    if arch_name == "RadioUNet-C":
        return RadioUNetCAdapted(in_ch=8, out_ang=48, base=24)
    if arch_name == "IPP-Net":
        return IPPNetAdapted(in_ch=12, out_ang=48, base=32)
    if arch_name == "TransPathNet":
        return TransPathNetAdapted(in_ch=12, out_ang=48)
    raise ValueError(f"Unknown neural radio-map baseline: {arch_name!r}")


# ==============================================================================
# Unified ONNXRuntime Inference Adapter for `WorldModelV3OmniBelief`
# ==============================================================================

class NeuralRadioMapWorldModelAdapter:
    """Drop-in ONNXRuntime adapter letting RadioUNet-C / IPP-Net / TransPathNet run inside the EXACT
    same `WorldModelV3OmniBelief` + shift-invariant profile likelihood + Location EIG + V3 Stop loop!

    Runs ONE static `[1, C_in, 64, 64] -> [1, 50, 64, 64]` ONNX pass per robot pose (exploiting
    full-map spatial prediction!) and bilinearly queries all N candidate TXs x 6 gimbal angles x 3 heights.
    """

    def __init__(
        self,
        onnx_path: Path,
        manifest_path: Path,
        extent_m: float = 16.0,
        frequency_hz: float = 3.0e9,
    ):
        self.onnx_path = Path(onnx_path)
        self.manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        self.arch_name = str(self.manifest["arch"])
        self.include_physics_prior = bool(self.manifest["include_physics_prior"])
        self.sigma_scale = float(self.manifest.get("sigma_scale", 1.0))
        self.extent_m = float(extent_m)
        self.frequency_hz = float(frequency_hz)
        self.z_nodes = np.asarray(Z_NODES_OMNI, dtype=np.float32)
        self.z_prior = np.asarray(Z_PRIOR_OMNI, dtype=np.float32)
        self.geom = DEFAULT_DUAL_GEOM

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(self.onnx_path), opts, providers=["CPUExecutionProvider"])
        self._in_name = self.sess.get_inputs()[0].name

        # Per-map-version + quantized pose cache so 768 global + 256 local share ONE forward pass!
        self._cache_key: Optional[Tuple[int, int, int]] = None
        self._cache_map: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

    def encode_geometry(self, geo_map: np.ndarray) -> np.ndarray:
        """No-op stub (geometry is consumed directly by the 64x64 radio-map CNN/Transformer)."""
        self._cache_key = None
        self._cache_map = None
        return np.zeros((16, GRID_G, GRID_G), dtype=np.float32)

    def _predict_full_map(
        self,
        geo_map: np.ndarray,
        rx_xy: Tuple[float, float],
        timing_accum: Optional[Dict[str, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (map_a [24,64,64], map_b [24,64,64], sigma_ab [2,64,64]) for `rx_xy`."""
        qx = int(round(rx_xy[0] * 10.0))
        qy = int(round(rx_xy[1] * 10.0))
        key = (qx, qy, hash(geo_map[0].tobytes()))
        if self._cache_key == key and self._cache_map is not None:
            return self._cache_map

        t0 = time.perf_counter()
        x_in, ht5_base = build_radio_map_inputs(
            geo_map, rx_xy, extent_m=self.extent_m, frequency_hz=self.frequency_hz,
            include_physics_prior=self.include_physics_prior, mode="rx_anchor",
        )
        t1 = time.perf_counter()
        out = self.sess.run(None, {self._in_name: x_in[None, ...].astype(np.float32)})[0][0]  # [50, 64, 64]
        t2 = time.perf_counter()

        mu_full = ht5_base + out[:48]  # [48, 64, 64]
        sig_ab = np.clip(np.exp(out[48:50]) * self.sigma_scale, 2.0, 18.0).astype(np.float32)
        res = (mu_full[:24].astype(np.float32), mu_full[24:48].astype(np.float32), sig_ab)
        self._cache_key = key
        self._cache_map = res
        if timing_accum is not None:
            timing_accum["feature_ms"] = timing_accum.get("feature_ms", 0.0) + (t1 - t0) * 1e3
            timing_accum["onnx_obs_ms"] = timing_accum.get("onnx_obs_ms", 0.0) + (t2 - t1) * 1e3
        return res

    @staticmethod
    def _bilinear_sample_chw(grid: np.ndarray, tx_xy: np.ndarray, extent_m: float) -> np.ndarray:
        """Bilinearly sample `[C, 64, 64]` at `tx_xy [N, 2]` -> `[N, C]`."""
        C, G, _ = grid.shape
        u = np.clip(tx_xy[:, 0] / float(extent_m) * G - 0.5, 0.0, G - 1.001)
        v = np.clip(tx_xy[:, 1] / float(extent_m) * G - 0.5, 0.0, G - 1.001)
        x0 = np.floor(u).astype(np.int32)
        y0 = np.floor(v).astype(np.int32)
        x1 = np.minimum(x0 + 1, G - 1)
        y1 = np.minimum(y0 + 1, G - 1)
        fx = (u - x0).astype(np.float32)[:, None]
        fy = (v - y0).astype(np.float32)[:, None]
        g00 = grid[:, x0, y0].T
        g10 = grid[:, x1, y0].T
        g01 = grid[:, x0, y1].T
        g11 = grid[:, x1, y1].T
        return (1.0 - fx) * (1.0 - fy) * g00 + fx * (1.0 - fy) * g10 + (1.0 - fx) * fy * g01 + fx * fy * g11

    @staticmethod
    def _interp_angles_24(vals_24: np.ndarray, scan_angles_cw: np.ndarray) -> np.ndarray:
        """Circular linear interpolation from 24 uniform 15-deg azimuth bins `[N, 24]` -> `[N, K]`."""
        # AZ_BINS_CW[i] = -180 + 15*i
        ang = ((np.asarray(scan_angles_cw, dtype=np.float32) + 180.0) % 360.0)
        f_idx = ang / 15.0  # [K] in [0, 24)
        i0 = np.floor(f_idx).astype(np.int32) % NUM_AZ_BINS
        i1 = (i0 + 1) % NUM_AZ_BINS
        w1 = (f_idx - np.floor(f_idx)).astype(np.float32)[None, :]  # [1, K]
        return (1.0 - w1) * vals_24[:, i0] + w1 * vals_24[:, i1]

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
        """Predict `[N, 3, 6]` RF-A/B means, sigmas, and mode logits via full-map forward pass + 3D height delta."""
        map_a, map_b, sig_ab = self._predict_full_map(geo_map, rx_xy, timing_accum=timing_accum)

        va_24 = self._bilinear_sample_chw(map_a, tx_xy, self.extent_m)    # [N, 24]
        vb_24 = self._bilinear_sample_chw(map_b, tx_xy, self.extent_m)    # [N, 24]
        sg_2 = self._bilinear_sample_chw(sig_ab, tx_xy, self.extent_m)    # [N, 2]

        mu_a_mid = self._interp_angles_24(va_24, scan_angles_cw)  # [N, 6]
        mu_b_mid = self._interp_angles_24(vb_24, scan_angles_cw)  # [N, 6]

        # Apply exact 3D spherical spreading & HT5 elevation delta across the 3 GL height nodes (fairness!)
        N = len(tx_xy)
        K = len(scan_angles_cw)
        d_xy = np.maximum(0.08, np.hypot(tx_xy[:, 0] - rx_xy[0], tx_xy[:, 1] - rx_xy[1]))  # [N]
        z_ref = 0.665
        dz_a_ref = z_ref - self.geom.rf_a_height_m
        dz_b_ref = z_ref - self.geom.rf_b_height_m
        d3_a_ref = np.sqrt(d_xy * d_xy + dz_a_ref * dz_a_ref)[:, None]  # [N, 1]
        d3_b_ref = np.sqrt(d_xy * d_xy + dz_b_ref * dz_b_ref)[:, None]  # [N, 1]

        dz_a = (self.z_nodes - self.geom.rf_a_height_m)[None, :]  # [1, 3]
        dz_b = (self.z_nodes - self.geom.rf_b_height_m)[None, :]  # [1, 3]
        d3_a = np.sqrt(d_xy[:, None] ** 2 + dz_a ** 2)            # [N, 3]
        d3_b = np.sqrt(d_xy[:, None] ** 2 + dz_b ** 2)            # [N, 3]

        # Elevation roll-off delta relative to mid-height z_ref = 0.665 m
        th_a_ref = np.arctan2(d_xy[:, None], dz_a_ref)
        th_b_ref = np.arctan2(d_xy[:, None], dz_b_ref)
        th_a = np.arctan2(d_xy[:, None], dz_a)
        th_b = np.arctan2(d_xy[:, None], dz_b)
        elev_da = ht5_gain_db_numpy(th_a, np.zeros_like(th_a)) - ht5_gain_db_numpy(th_a_ref, np.zeros_like(th_a_ref))
        elev_db = ht5_gain_db_numpy(th_b, np.zeros_like(th_b)) - ht5_gain_db_numpy(th_b_ref, np.zeros_like(th_b_ref))

        delta_a = (-20.0 * np.log10(d3_a / d3_a_ref) + elev_da).astype(np.float32)  # [N, 3]
        delta_b = (-20.0 * np.log10(d3_b / d3_b_ref) + elev_db).astype(np.float32)  # [N, 3]

        mu_a = (mu_a_mid[:, None, :] + delta_a[:, :, None]).astype(np.float32)  # [N, 3, 6]
        mu_b = (mu_b_mid[:, None, :] + delta_b[:, :, None]).astype(np.float32)  # [N, 3, 6]
        sig_a = np.broadcast_to(sg_2[:, 0:1, None], (N, OMNI_HEIGHT_NODES, K)).astype(np.float32).copy()
        sig_b = np.broadcast_to(sg_2[:, 1:2, None], (N, OMNI_HEIGHT_NODES, K)).astype(np.float32).copy()
        mlog = np.zeros((N, OMNI_HEIGHT_NODES, K, 4), dtype=np.float32)
        return mu_a, mu_b, sig_a, sig_b, mlog
