"""V2 Physics-Grounded Multi-Angle Spatial EM World Model (Xavier NX TensorRT FP16 Opset-13 Ready).

Clean 3-Module Architecture per Codex First-Principles Design (Section 6.4):
  1. `GeometryEncoder`              -> `geometry_encoder.onnx`     : [1, 4, 64, 64] -> [1, 16, 64, 64] (~374k params)
     Pure dilated ResNet on LiDAR occupancy/free/EDT/unknown — ZERO RF-conditioned ConvGRU self-explanation!
  2. `MultiAngleEMObservationModel` -> `observation_model_v2.onnx` : [256, 136]     -> [256, 51]       (~700k params)
     Evaluates 1 keyframe x 6 scan angles x 1 candidate source in a SINGLE forward pass (12x faster!).
     Combines explicit physics power-sum skeleton (direct/penetration + top-2 mirror reflections) with
     learned neural residual, heteroscedastic log-scale, and propagation mode logits.
  3. `RFReliabilityEncoderV2`       -> `rf_encoder_v2.onnx`        : [1, 16, 2, 216] + [1, 16, 12] -> noise/corr (~209k params)
     Zero absolute dB threshold labels; estimates observation noise scale & angular reliability.

Total V2 params: ~1.074M (Modules 1+2) / ~1.283M (all 3 modules) = ~2.57 MB FP16!
"""

from __future__ import annotations

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.em_features_v2 import FSPL_1M_3GHZ_DB
from models.em_world_model import DilatedResBlock, ExplicitGRUCell, count_parameters


class GeometryEncoder(nn.Module):
    """Module 1 (`geometry_encoder.onnx`): Pure LiDAR geometry multi-scale dilated encoder (~374k params)."""

    def __init__(self, in_ch: int = 4, feat_ch: int = 64, out_ch: int = 16):
        super().__init__()
        self.cfg = {"in_ch": in_ch, "feat_ch": feat_ch, "out_ch": out_ch}
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, feat_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(feat_ch),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            DilatedResBlock(feat_ch, dilation=1),
            DilatedResBlock(feat_ch, dilation=2),
            DilatedResBlock(feat_ch, dilation=4),
            DilatedResBlock(feat_ch, dilation=8),
            DilatedResBlock(feat_ch, dilation=2),
        )
        self.head = nn.Conv2d(feat_ch, out_ch, kernel_size=1)

    def forward(self, geo_map: torch.Tensor) -> torch.Tensor:
        """[B, 4, 64, 64] -> [B, 16, 64, 64]."""
        return self.head(self.blocks(self.stem(geo_map)))


class MultiAngleEMObservationModel(nn.Module):
    """Module 2 (`observation_model_v2.onnx`): 136 -> 51 static multi-angle residual + physics parameter MLP (~700k params)."""

    def __init__(self, in_dim: int = 136, hidden_dim: int = 384, out_dim: int = 51, dropout: float = 0.05):
        super().__init__()
        self.cfg = {"in_dim": in_dim, "hidden_dim": hidden_dim, "out_dim": out_dim, "dropout": dropout}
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
            nn.Linear(128, out_dim),
        )
        # Small-scale zero-ish init on final head so training starts RIGHT ON the physics skeleton!
        nn.init.normal_(self.out_proj[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.out_proj[-1].bias)

    def forward(self, cand_feat: torch.Tensor) -> torch.Tensor:
        """[N, 136] -> [N, 51] raw outputs (pure Linear + ReLU static TRT graph!)."""
        h = self.in_proj(cand_feat)
        h = F.relu(h + self.res1(h), inplace=True)
        h = F.relu(h + self.res2(h), inplace=True)
        return self.out_proj(h)


def bilinear_sample_map_torch(
    feat_map: torch.Tensor,  # [B, 16, G, G] indexed [b, c, ix, iy]
    xy: torch.Tensor,        # [B, N, 2] world meters (x, y)
    extent_m: float = 16.0,
) -> torch.Tensor:
    """Differentiable bilinear sampling matching `bilinear_sample_map_numpy` to machine precision!

    Note on PyTorch `grid_sample` axes:
    `feat_map` is `[B, C, H=ix, W=iy]`. `grid_sample` grid last dim is `(grid_W=iy_norm, grid_H=ix_norm)`.
    With `align_corners=False`, cell center `(i + 0.5) * res` maps to `2 * (coord / extent_m) - 1`.
    """
    # Map world coordinate in [0, extent_m] to normalized [-1, 1] with exact cell-center alignment
    ix_norm = 2.0 * (xy[:, :, 0] / extent_m) - 1.0
    iy_norm = 2.0 * (xy[:, :, 1] / extent_m) - 1.0
    # Clamp to cell-center bounds [-(G-1)/G, +(G-1)/G] to match NumPy clamp [0, G-1]
    G = feat_map.shape[2]
    lim = float(G - 1) / float(G)
    grid = torch.stack([iy_norm.clamp(-lim, lim), ix_norm.clamp(-lim, lim)], dim=-1).unsqueeze(2)  # [B, N, 1, 2]
    sampled = F.grid_sample(feat_map, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return sampled.squeeze(-1).permute(0, 2, 1)  # [B, N, 16]


def combine_physics_skeleton_torch(
    raw_out: torch.Tensor,   # [..., 51]
    p0_base_a: torch.Tensor, # [..., 6]
    p0_base_b: torch.Tensor, # [..., 6]
    p1_base_a: torch.Tensor, # [..., 6]
    p1_base_b: torch.Tensor, # [..., 6]
    p2_base_a: torch.Tensor, # [..., 6]
    p2_base_b: torch.Tensor, # [..., 6]
    n_wall: torch.Tensor,    # [...]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable FP32 physics power-sum skeleton matching `combine_physics_skeleton_numpy` 1:1."""
    raw = raw_out.float()
    res_a = raw[..., 0:6]
    res_b = raw[..., 6:12]
    lsig_a = 0.59 + 2.30 * torch.sigmoid(raw[..., 12:18])
    lsig_b = 0.59 + 2.30 * torch.sigmoid(raw[..., 18:24])
    sig_a = torch.exp(lsig_a)
    sig_b = torch.exp(lsig_b)
    mlog = raw[..., 24:48].reshape(*raw.shape[:-1], 6, 4)

    atten_per_wall = F.softplus(raw[..., 48] + 1.8)
    atten_factor = torch.exp(-torch.clamp(n_wall.float(), 0.0, 4.0) * atten_per_wall).unsqueeze(-1)
    rho1 = torch.sigmoid(raw[..., 49] - 1.0).unsqueeze(-1)
    rho2 = torch.sigmoid(raw[..., 50] - 1.5).unsqueeze(-1)

    tot_a = torch.clamp(
        p0_base_a.float() * atten_factor + rho1 * p1_base_a.float() + rho2 * p2_base_a.float(),
        min=1e-12,
    )
    tot_b = torch.clamp(
        p0_base_b.float() * atten_factor + rho1 * p1_base_b.float() + rho2 * p2_base_b.float(),
        min=1e-12,
    )
    mu_phys_a = FSPL_1M_3GHZ_DB + (10.0 / 2.302585092994046) * torch.log(tot_a)
    mu_phys_b = FSPL_1M_3GHZ_DB + (10.0 / 2.302585092994046) * torch.log(tot_b)

    mu_a = mu_phys_a + res_a
    mu_b = mu_phys_b + res_b
    return mu_a, mu_b, sig_a, sig_b, mlog


def invariant_t_loglik_torch(
    y: torch.Tensor,          # [B, M]
    mu: torch.Tensor,         # [B, M, J]
    sigma: torch.Tensor,      # [B, M, J]
    valid_mask: torch.Tensor, # [B, M] float {0, 1}
    nu: float = 5.0,
) -> torch.Tensor:
    """Exact differentiable FP32 orthogonal-projected diagonal multivariate Student-t log-likelihood.

    Matches `control/invariant_likelihood.py::invariant_t_loglik` to FP32 precision and is
    strictly invariant to y -> y + C * 1!
    """
    y32 = y.float()
    mu32 = mu.float()
    sig32 = sigma.float().clamp(min=0.5)
    mask = valid_mask.float()  # [B, M]

    # Mask-weighted reference anchor (strictly cancels any additive offset before squaring!)
    m_cnt = mask.sum(dim=1, keepdim=True).clamp(min=2.0)  # [B, 1]
    y_ref = (y32 * mask).sum(dim=1, keepdim=True) / m_cnt
    mu_ref = (mu32 * mask.unsqueeze(-1)).sum(dim=1, keepdim=True) / m_cnt.unsqueeze(-1)

    r = (y32 - y_ref).unsqueeze(-1) - (mu32 - mu_ref)  # [B, M, J]
    var = sig32 * sig32
    w = mask.unsqueeze(-1) / var  # [B, M, J]

    a = w.sum(dim=1).clamp(min=1e-9)         # [B, J]
    b = (w * r).sum(dim=1)                   # [B, J]
    c = (w * r * r).sum(dim=1)               # [B, J]
    q = (c - (b * b) / a).clamp(min=0.0)     # [B, J]

    logdet = (mask.unsqueeze(-1) * torch.log(var)).sum(dim=1) + torch.log(a) - torch.log(m_cnt)
    d = m_cnt - 1.0  # [B, 1]
    return -0.5 * logdet - 0.5 * (nu + d) * torch.log1p(q / nu)


class RFReliabilityEncoderV2(nn.Module):
    """Module 3 (`rf_encoder_v2.onnx`): Noise-variance & angular-reliability estimator (zero >3/>4 dB labels!)."""

    def __init__(self, hidden_dim: int = 128, aux_dim: int = 12, seq_len: int = 16):
        super().__init__()
        self.cfg = {"hidden_dim": hidden_dim, "aux_dim": aux_dim, "seq_len": seq_len}
        self.seq_len = seq_len
        self.spec_cnn = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=(1, 7), stride=(1, 2), padding=(0, 3)),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=(1, 5), stride=(1, 2), padding=(0, 2)),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=(1, 5), stride=(1, 2), padding=(0, 2)),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 128, kernel_size=(1, 3), stride=(1, 3), padding=(0, 1)),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(kernel_size=(1, 9)),
        )
        self.aux_mlp = nn.Sequential(
            nn.Linear(aux_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
        )
        self.gru_cell = ExplicitGRUCell(128 + 64, hidden_dim)
        # 5 outputs: [log_noise_scale_a, log_noise_scale_b, ang_rel_a, ang_rel_b, cross_ch_corr]
        self.quality_head = nn.Linear(hidden_dim, 5)
        self.mode_head = nn.Linear(hidden_dim, 4)

    def forward(
        self, psd_seq: torch.Tensor, aux_seq: torch.Tensor, h0: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = psd_seq.shape[0]
        x_spec = psd_seq.reshape(B * self.seq_len, 2, 1, 216)
        f_spec = self.spec_cnn(x_spec).reshape(B, self.seq_len, 128)
        f_aux = self.aux_mlp(aux_seq)
        fused = torch.cat([f_spec, f_aux], dim=-1)
        h = h0
        for t in range(self.seq_len):
            h = self.gru_cell(fused[:, t, :], h)
        return h, self.quality_head(h), self.mode_head(h)
