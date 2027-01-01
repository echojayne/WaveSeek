"""V3-Omni Physics-Neural Multi-Height Spatial EM World Model (Xavier NX TRT FP16 Opset-13 Ready).

Architecture (`1,283,826` total params / `2.57 MB` FP16):
  1. `GeometryEncoder`           -> `geometry_encoder_v3_omni.onnx`  : [1, 4, 64, 64] -> [1, 16, 64, 64] (374,096)
  2. `MultiAngleOmniObsModel`    -> `observation_model_v3_omni.onnx` : [256, 104]     -> [256, 3, 51]    (700,697)
     Evaluates 1 keyframe x 6 scan angles x 3 height quadrature nodes in ONE single static forward pass!
     Zero TX orientation inputs; strictly azimuth-invariant in TX.
  3. `RFReliabilityEncoderV2`    -> `rf_encoder_v2.onnx`             : [1, 16, 2, 216] + [1, 16, 12]     (209,033)
"""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.em_features_v3_omni import TEN_OVER_LN10
from models.omni_physics import (
    FSPL_1M_3GHZ_DB,
    OMNI_ANGLE_COUNT,
    OMNI_HEIGHT_NODES,
    OMNI_INPUT_DIM,
    OMNI_OUT_PER_HEIGHT,
    Z_NODES_OMNI,
)


class MultiAngleOmniObsModel(nn.Module):
    """Module 2 (`observation_model_v3_omni.onnx`): [N, 104] -> [N, 3, 51] static multi-height MLP (700,697 params)."""

    def __init__(
        self,
        in_dim: int = OMNI_INPUT_DIM,
        hidden_dim: int = 384,
        height_nodes: int = OMNI_HEIGHT_NODES,
        out_per_height: int = OMNI_OUT_PER_HEIGHT,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.height_nodes = int(height_nodes)
        self.out_per_height = int(out_per_height)
        out_total = self.height_nodes * self.out_per_height
        self.cfg = {
            "in_dim": int(in_dim),
            "hidden_dim": int(hidden_dim),
            "height_nodes": self.height_nodes,
            "out_per_height": self.out_per_height,
            "out_total": out_total,
            "dropout": float(dropout),
        }

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.res1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.res2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, out_total),
        )
        # Small-scale zero-ish init so Step 0 sits RIGHT ON the exact 3-height Omni physics skeleton!
        nn.init.normal_(self.out_proj[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.out_proj[-1].bias)

    def forward(self, cand_feat: torch.Tensor) -> torch.Tensor:
        """[N, 104] -> [N, 3, 51] pure Linear + ReLU + Reshape static TRT FP16 graph."""
        h = self.in_proj(cand_feat)
        h = F.relu(h + self.res1(h), inplace=True)
        h = F.relu(h + self.res2(h), inplace=True)
        out = self.out_proj(h)
        return out.reshape(-1, self.height_nodes, self.out_per_height)


def height_interp_weights_torch(z_true: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear interpolation weights [..., 3] over Z_NODES_OMNI for continuous z_true."""
    z0, z1, z2 = float(Z_NODES_OMNI[0]), float(Z_NODES_OMNI[1]), float(Z_NODES_OMNI[2])
    z = z_true.float()
    low_mask = z <= z1
    t_lo = ((z - z0) / max(1e-6, z1 - z0)).clamp(0.0, 1.0)
    t_hi = ((z - z1) / max(1e-6, z2 - z1)).clamp(0.0, 1.0)
    w0 = torch.where(low_mask, 1.0 - t_lo, torch.zeros_like(z))
    w1 = torch.where(low_mask, t_lo, 1.0 - t_hi)
    w2 = torch.where(low_mask, torch.zeros_like(z), t_hi)
    return torch.stack([w0, w1, w2], dim=-1)


def combine_physics_skeleton_omni_torch(
    raw_out: torch.Tensor,    # [..., 51] (either [..., 3, 51] or interpolated [..., 51] at true tx_z!)
    log_p0_a: torch.Tensor,   # [..., 6]
    log_p0_b: torch.Tensor,   # [..., 6]
    log_p1_a: torch.Tensor,   # [..., 6]
    log_p1_b: torch.Tensor,   # [..., 6]
    log_p2_a: torch.Tensor,   # [..., 6]
    log_p2_b: torch.Tensor,   # [..., 6]
    n_wall: torch.Tensor,     # [...] matching raw_out.shape[:-1] (broadcastable over Z if needed)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable FP32 log-sum-exp Omni physics skeleton matching `combine_physics_skeleton_omni_numpy` 1:1."""
    raw = raw_out.float()
    res_a = raw[..., 0:6]
    res_b = raw[..., 6:12]
    lsig_a = 0.59 + 2.30 * torch.sigmoid(raw[..., 12:18])
    lsig_b = 0.59 + 2.30 * torch.sigmoid(raw[..., 18:24])
    sig_a = torch.exp(lsig_a)
    sig_b = torch.exp(lsig_b)
    mlog = raw[..., 24:48].reshape(*raw.shape[:-1], OMNI_ANGLE_COUNT, 4)

    atten_per_wall = F.softplus(raw[..., 48] + 1.8)
    nw = n_wall.float()
    while nw.ndim < atten_per_wall.ndim:
        nw = nw.unsqueeze(-1)
    log_atten = -(torch.clamp(nw, 0.0, 4.0) * atten_per_wall).unsqueeze(-1)

    log_rho1 = F.logsigmoid(raw[..., 49] - 1.0).unsqueeze(-1)
    log_rho2 = F.logsigmoid(raw[..., 50] - 1.5).unsqueeze(-1)

    ltot_a = torch.logsumexp(
        torch.stack([
            log_p0_a.float() + log_atten,
            log_p1_a.float() + log_rho1,
            log_p2_a.float() + log_rho2,
        ], dim=-1),
        dim=-1,
    )
    ltot_b = torch.logsumexp(
        torch.stack([
            log_p0_b.float() + log_atten,
            log_p1_b.float() + log_rho1,
            log_p2_b.float() + log_rho2,
        ], dim=-1),
        dim=-1,
    )

    mu_a = FSPL_1M_3GHZ_DB + TEN_OVER_LN10 * ltot_a + res_a
    mu_b = FSPL_1M_3GHZ_DB + TEN_OVER_LN10 * ltot_b + res_b
    return mu_a, mu_b, sig_a, sig_b, mlog
