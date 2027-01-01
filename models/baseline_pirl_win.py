"""Faithfully Adapted PIRL-WIN (Yin et al., IEEE ICRA 2024 / arXiv:2306.06766) Recurrent PPO Baseline.

Adapts Physics-Informed Reinforcement Learning for Zero-Shot Wireless Indoor Navigation (PIRL-WIN)
to the unified IEEE CL benchmark sensing & actuation interface:
  - Observations (100% shift-invariant to arbitrary TX power P0 & RF-B bias b_B, ZERO test-time GT):
      * map_obs : [B, 5, 64, 64] egocentric 16 m x 16 m (0.25 m/cell) SLAM map (forward-up):
                  [occ_prob, seen_mask, inflated_obs, visited_mask, visit_recency]
      * rf_obs  : [B, 16, 24] causal ego-aligned 24-bin (15 deg) dual-channel angular RF history
                  (8 shift-invariant features x 2 channels: angular contrast, temporal delta,
                  episode-relative level, valid, prev_valid, age, ego origin dx/dy)
      * aux_obs : [B, 12] proprioception + gimbal state + remaining budget + previous action
      * h_in    : [B, 256] GRU recurrent state
  - Actions:
      * 48 polar global waypoints (24 body-frame directions x {0.5 m, 2.5 m} radii, matching
        PIRL-WIN's 10/50-cell adaptive distances) + independent Bernoulli STOP head.
      * Shares the benchmark's `LidarGridNavigator`, `OmniSafetyFilter`, and continuous gimbal sweep.
  - Actor footprint: 1,125,731 parameters (~2.15 MiB FP16), static opset-13 ONNXRuntime CPU inference.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from scipy.ndimage import binary_dilation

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

from control.active_rf_lidar_tracker import RFObservationRecord, clamp_gimbal_window
from sim.gimbal_mecanum import wrap_deg
from sim.lidar_sim import LocalOccupancyMapper

PIRL_ANGLES_CW = np.linspace(-180.0, 180.0, 24, endpoint=False, dtype=np.float32)
PIRL_RADII_M = (0.5, 2.5)
PIRL_MAP_RES_M = 0.25
PIRL_MAP_G = 64
PIRL_NUM_MOVE = 48
PIRL_GRU_DIM = 256


if _HAS_TORCH:
    def _ortho_init(module: nn.Module, gain: float = math.sqrt(2.0)) -> None:
        if isinstance(module, (nn.Conv2d, nn.Conv1d, nn.Linear)):
            nn.init.orthogonal_(module.weight, gain=gain)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


    class CircularConv1dBlock(nn.Module):
        """Opset-13 ONNX-safe circular Conv1d via explicit slice+cat wrap padding."""

        def __init__(self, in_ch: int, out_ch: int):
            super().__init__()
            self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=1, padding=0)
            _ortho_init(self.conv, gain=math.sqrt(2.0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: [B, C, 24] -> circular pad by 1 on each end -> [B, C, 26]
            x_pad = torch.cat([x[:, :, -1:], x, x[:, :, :1]], dim=-1)
            return F.relu(self.conv(x_pad))


    class PIRLWinActorCritic(nn.Module):
        """Recurrent CNN + Circular-RF-Conv1D + GRU Actor-Critic (~1.126M actor params)."""

        def __init__(self, stop_bias_init: float = -4.6):
            super().__init__()
            # Spatial CNN: [B, 5, 64, 64] -> [B, 96, 4, 4] -> [B, 256]
            self.map_conv1 = nn.Conv2d(5, 32, kernel_size=3, stride=2, padding=1)
            self.map_conv2 = nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1)
            self.map_conv3 = nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1)
            self.map_conv4 = nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1)
            self.map_fc = nn.Linear(96 * 4 * 4, 256)

            # Circular RF encoder: [B, 16, 24] -> [B, 32, 24] -> [B, 128] + directional skip [B, 48]
            self.rf_conv1 = CircularConv1dBlock(16, 32)
            self.rf_conv2 = CircularConv1dBlock(32, 32)
            self.rf_fc = nn.Linear(32 * 24, 128)
            self.rf_dir_skip = nn.Conv1d(32, 2, kernel_size=1)

            # Auxiliary proprioception encoder: [B, 12] -> [B, 32]
            self.aux_fc = nn.Linear(12, 32)

            # Single-layer GRU: 256 + 128 + 32 = 416 -> 256
            self.gru = nn.GRU(416, PIRL_GRU_DIM, num_layers=1, batch_first=True)

            # Actor heads & Critic head
            self.move_head = nn.Linear(PIRL_GRU_DIM, PIRL_NUM_MOVE)
            self.stop_head = nn.Linear(PIRL_GRU_DIM, 1)
            self.critic_head = nn.Linear(PIRL_GRU_DIM, 1)

            self._init_weights(stop_bias_init)

        def _init_weights(self, stop_bias_init: float) -> None:
            for m in (self.map_conv1, self.map_conv2, self.map_conv3, self.map_conv4,
                      self.map_fc, self.rf_fc, self.aux_fc):
                _ortho_init(m, gain=math.sqrt(2.0))
            _ortho_init(self.rf_dir_skip, gain=0.05)
            _ortho_init(self.move_head, gain=0.01)
            _ortho_init(self.stop_head, gain=0.01)
            nn.init.constant_(self.stop_head.bias, float(stop_bias_init))
            _ortho_init(self.critic_head, gain=1.0)
            for name, param in self.gru.named_parameters():
                if "weight_ih" in name:
                    nn.init.orthogonal_(param)
                elif "weight_hh" in name:
                    nn.init.orthogonal_(param)
                elif "bias" in name:
                    nn.init.zeros_(param)

        def encode_inputs(
            self,
            map_obs: torch.Tensor,   # [N, 5, 64, 64]
            rf_obs: torch.Tensor,    # [N, 16, 24]
            aux_obs: torch.Tensor,   # [N, 12]
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            x = F.relu(self.map_conv1(map_obs))
            x = F.relu(self.map_conv2(x))
            x = F.relu(self.map_conv3(x))
            x = F.relu(self.map_conv4(x))
            f_map = F.relu(self.map_fc(x.reshape(x.shape[0], -1)))

            r = self.rf_conv1(rf_obs)
            r = self.rf_conv2(r)  # [N, 32, 24]
            f_rf = F.relu(self.rf_fc(r.reshape(r.shape[0], -1)))
            # Directional skip aligned bin-for-bin: [N, 2, 24] -> [N, 24, 2] -> [N, 48]
            dir_skip = self.rf_dir_skip(r).transpose(1, 2).reshape(r.shape[0], PIRL_NUM_MOVE)

            f_aux = F.relu(self.aux_fc(aux_obs))
            fused = torch.cat([f_map, f_rf, f_aux], dim=-1)  # [N, 416]
            return fused, dir_skip

        def forward_step(
            self,
            map_obs: torch.Tensor,   # [B, 5, 64, 64]
            rf_obs: torch.Tensor,    # [B, 16, 24]
            aux_obs: torch.Tensor,   # [B, 12]
            h_in: torch.Tensor,      # [B, 256]
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            fused, dir_skip = self.encode_inputs(map_obs, rf_obs, aux_obs)
            gru_out, h_next = self.gru(fused.unsqueeze(1), h_in.unsqueeze(0))
            h_out = h_next.squeeze(0)  # [B, 256]
            move_logits = self.move_head(h_out) + dir_skip
            stop_logit = self.stop_head(h_out)
            value = self.critic_head(h_out).squeeze(-1)
            return move_logits, stop_logit, value, h_out

        def forward_seq(
            self,
            map_seq: torch.Tensor,   # [B, T, 5, 64, 64]
            rf_seq: torch.Tensor,    # [B, T, 16, 24]
            aux_seq: torch.Tensor,   # [B, T, 12]
            h0: torch.Tensor,        # [B, 256]
            done_seq: torch.Tensor,  # [B, T] float (1.0 if episode ended BEFORE step t)
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Exact recurrent sequence evaluation resetting GRU hidden state at episode boundaries."""
            B, T = map_seq.shape[0], map_seq.shape[1]
            fused, dir_skip = self.encode_inputs(
                map_seq.reshape(B * T, 5, 64, 64),
                rf_seq.reshape(B * T, 16, 24),
                aux_seq.reshape(B * T, 12),
            )
            fused = fused.reshape(B, T, 416)
            dir_skip = dir_skip.reshape(B, T, PIRL_NUM_MOVE)

            # Fast path when no episode reset occurred inside the sequence chunk
            if not bool(torch.any(done_seq > 0.5).item()):
                gru_out, _ = self.gru(fused, h0.unsqueeze(0))
            else:
                outs = []
                h = h0.unsqueeze(0)
                for t in range(T):
                    keep = (1.0 - done_seq[:, t]).view(1, B, 1)
                    h = h * keep
                    o_t, h = self.gru(fused[:, t : t + 1, :], h)
                    outs.append(o_t)
                gru_out = torch.cat(outs, dim=1)  # [B, T, 256]

            move_logits = self.move_head(gru_out) + dir_skip
            stop_logit = self.stop_head(gru_out)
            values = self.critic_head(gru_out).squeeze(-1)
            return move_logits, stop_logit, values

        def actor_param_count(self) -> int:
            total = sum(p.numel() for p in self.parameters())
            critic = sum(p.numel() for p in self.critic_head.parameters())
            return int(total - critic)


    class PIRLWinONNXActor(nn.Module):
        """Actor-only static batch-1 opset-13 ONNX wrapper (critic & reward stripped)."""

        def __init__(self, ac: PIRLWinActorCritic):
            super().__init__()
            self.ac = ac

        def forward(
            self,
            map_obs: torch.Tensor,   # [1, 5, 64, 64]
            rf_obs: torch.Tensor,    # [1, 16, 24]
            aux_obs: torch.Tensor,   # [1, 12]
            h_in: torch.Tensor,      # [1, 256]
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            fused, dir_skip = self.ac.encode_inputs(map_obs, rf_obs, aux_obs)
            _, h_next = self.ac.gru(fused.unsqueeze(1), h_in.unsqueeze(0))
            h_out = h_next.squeeze(0)
            move_logits = self.ac.move_head(h_out) + dir_skip
            stop_logit = self.ac.stop_head(h_out)
            return move_logits, stop_logit, h_out


    def export_pirl_actor_onnx(ac: PIRLWinActorCritic, onnx_path: Path) -> Tuple[float, float]:
        """Export actor-only opset-13 ONNX and verify PyTorch-vs-ORT numerical parity."""
        ac_cpu = ac.cpu().eval()
        wrapper = PIRLWinONNXActor(ac_cpu).eval()
        dm = torch.randn(1, 5, 64, 64)
        dr = torch.randn(1, 16, 24)
        da = torch.randn(1, 12)
        dh = torch.randn(1, PIRL_GRU_DIM)

        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            wrapper,
            (dm, dr, da, dh),
            str(onnx_path),
            opset_version=13,
            input_names=["map_obs", "rf_obs", "aux_obs", "h_in"],
            output_names=["move_logits", "stop_logit", "h_out"],
            do_constant_folding=True,
            dynamo=False,
        )
        with torch.no_grad():
            pt_m, pt_s, pt_h = wrapper(dm, dr, da, dh)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        o_m, o_s, o_h = sess.run(
            None,
            {"map_obs": dm.numpy(), "rf_obs": dr.numpy(), "aux_obs": da.numpy(), "h_in": dh.numpy()},
        )
        max_diff = max(
            float(np.max(np.abs(pt_m.numpy() - o_m))),
            float(np.max(np.abs(pt_s.numpy() - o_s))),
            float(np.max(np.abs(pt_h.numpy() - o_h))),
        )
        fp16_mb = (ac_cpu.actor_param_count() * 2.0) / (1024.0 * 1024.0)
        return max_diff, fp16_mb


class PIRLWinController:
    """Eval-time PIRL-WIN controller plugged into `eval_ieee_cl_benchmark.py` (ONNXRuntime CPU)."""

    def __init__(
        self,
        onnx_path: Path,
        width_x: float,
        height_y: float,
        stop_threshold: float = 0.50,
        min_travel_m: float = 1.0,
        max_time_s: float = 65.0,
        seed: int = 0,
    ):
        self.onnx_path = Path(onnx_path)
        self.width_x = float(width_x)
        self.height_y = float(height_y)
        self.stop_threshold = float(stop_threshold)
        self.min_travel_m = float(min_travel_m)
        self.max_time_s = float(max_time_s)
        self.rng = np.random.default_rng(seed)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(self.onnx_path), opts, providers=["CPUExecutionProvider"])

        # Precompute ego-centric 64x64 sampling grid offsets (forward UP = -row, right RIGHT = +col)
        coords = np.arange(PIRL_MAP_G, dtype=np.float32)
        rr, cc = np.meshgrid(coords, coords, indexing="ij")
        self._ego_fwd_m = (31.5 - rr) * PIRL_MAP_RES_M    # [64, 64]
        self._ego_right_m = (cc - 31.5) * PIRL_MAP_RES_M  # [64, 64]

        # World-frame 0.25 m visit history map (aligned with 16m x 16m max extent)
        self._visit_nx = max(64, int(math.ceil(width_x / PIRL_MAP_RES_M)))
        self._visit_ny = max(64, int(math.ceil(height_y / PIRL_MAP_RES_M)))
        self._visited = np.zeros((self._visit_nx, self._visit_ny), dtype=bool)
        self._visit_t = np.full((self._visit_nx, self._visit_ny), -1e9, dtype=np.float32)

        # Causal 24-bin world-frame RF angular history buffer
        self._buf_valid = np.zeros(24, dtype=bool)
        self._buf_a = np.zeros(24, dtype=np.float64)
        self._buf_b = np.zeros(24, dtype=np.float64)
        self._buf_t = np.full(24, -1e9, dtype=np.float64)
        self._buf_x = np.zeros(24, dtype=np.float64)
        self._buf_y = np.zeros(24, dtype=np.float64)

        self._prev_valid = np.zeros(24, dtype=bool)
        self._prev_a = np.zeros(24, dtype=np.float64)
        self._prev_b = np.zeros(24, dtype=np.float64)

        # Episode reference levels (shift-invariant, set on first valid RF tick)
        self._m0_a: Optional[float] = None
        self._m0_b: Optional[float] = None

        # Recurrent hidden state & proprioception tracking
        self.h = np.zeros((1, PIRL_GRU_DIM), dtype=np.float32)
        self._prev_pose: Optional[Tuple[float, float, float]] = None
        self._last_gimbal_body_deg: float = 0.0
        self._last_gimbal_vel_deg_s: float = 0.0
        self._last_rf_t: float = 0.0
        self._prev_wp_dir_rad: float = 0.0
        self._prev_wp_r_m: float = 0.0
        self._prev_wp_valid: float = 0.0
        self.last_stop_prob: float = 0.0
        self.last_goal_xy: Tuple[float, float] = (0.5 * width_x, 0.5 * height_y)

    def add_observation(self, obs: RFObservationRecord) -> None:
        """Ingest one 12 Hz dual-channel RF frame into the causal world-frame angular buffer."""
        ang_w = wrap_deg(float(obs.rf_a_world_cw_deg))
        b = int(round((ang_w + 180.0) / 15.0)) % 24
        t_now = float(obs.t)
        if self._buf_valid[b] and (t_now - self._buf_t[b]) >= 0.35:
            self._prev_valid[b] = True
            self._prev_a[b] = self._buf_a[b]
            self._prev_b[b] = self._buf_b[b]

        self._buf_valid[b] = True
        self._buf_a[b] = float(obs.c_a_db)
        self._buf_b[b] = float(obs.c_b_db)
        self._buf_t[b] = t_now
        self._buf_x[b] = float(obs.x)
        self._buf_y[b] = float(obs.y)

        # Track body-frame gimbal angle & velocity from lagged obs world angle - yaw
        g_body = wrap_deg(ang_w - float(obs.yaw_cw_deg))
        if t_now > self._last_rf_t + 1e-4:
            self._last_gimbal_vel_deg_s = wrap_deg(g_body - self._last_gimbal_body_deg) / (t_now - self._last_rf_t)
        self._last_gimbal_body_deg = g_body
        self._last_rf_t = t_now

        # Mark visited cell
        vx_i = int(np.clip(math.floor(obs.x / PIRL_MAP_RES_M), 0, self._visit_nx - 1))
        vy_i = int(np.clip(math.floor(obs.y / PIRL_MAP_RES_M), 0, self._visit_ny - 1))
        self._visited[vx_i, vy_i] = True
        self._visit_t[vx_i, vy_i] = float(t_now)

    def build_observations(
        self,
        ex: float,
        ey: float,
        eyaw_cw: float,
        t_now: float,
        occ_mapper: LocalOccupancyMapper,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Construct exact `(map_obs, rf_obs, aux_obs)` matching the GPU digital twin 1:1."""
        # Record current pose in visit history
        vx_i = int(np.clip(math.floor(ex / PIRL_MAP_RES_M), 0, self._visit_nx - 1))
        vy_i = int(np.clip(math.floor(ey / PIRL_MAP_RES_M), 0, self._visit_ny - 1))
        self._visited[vx_i, vy_i] = True
        self._visit_t[vx_i, vy_i] = float(t_now)

        # Robot ego basis in world coords (CW-positive yaw: 0=+x, +90=-y)
        phi_ccw = -math.radians(eyaw_cw)
        fx, fy = math.cos(phi_ccw), math.sin(phi_ccw)
        rx_v, ry_v = math.sin(phi_ccw), -math.cos(phi_ccw)

        # 1. Egocentric 5x64x64 map crop
        wx = ex + self._ego_fwd_m * fx + self._ego_right_m * rx_v
        wy = ey + self._ego_fwd_m * fy + self._ego_right_m * ry_v

        occ_prob_world = 1.0 / (1.0 + np.exp(-np.clip(occ_mapper.log_odds, -8.0, 8.0)))
        occ_bin_world = occ_mapper.occupied_mask(thresh=0.60)
        # Inflate by ~0.35 m (2 cells at 0.15 m resolution -> 0.30 m radius, matching robot footprint)
        inf_r = max(1, int(round(0.32 / occ_mapper.res)))
        yy_s, xx_s = np.ogrid[-inf_r : inf_r + 1, -inf_r : inf_r + 1]
        inf_world = binary_dilation(occ_bin_world, structure=(xx_s * xx_s + yy_s * yy_s <= inf_r * inf_r))

        ix_m = np.floor(wx / occ_mapper.res).astype(np.int32)
        iy_m = np.floor(wy / occ_mapper.res).astype(np.int32)
        inb_m = (ix_m >= 0) & (ix_m < occ_mapper.nx) & (iy_m >= 0) & (iy_m < occ_mapper.ny)
        ix_s = np.clip(ix_m, 0, occ_mapper.nx - 1)
        iy_s = np.clip(iy_m, 0, occ_mapper.ny - 1)

        seen_c = np.where(inb_m, occ_mapper.seen[ix_s, iy_s], False)
        ch0 = np.where(inb_m, np.where(seen_c, occ_prob_world[ix_s, iy_s], 0.5), 1.0).astype(np.float32)
        ch1 = seen_c.astype(np.float32)
        ch2 = np.where(inb_m, inf_world[ix_s, iy_s], True).astype(np.float32)

        ix_v = np.floor(wx / PIRL_MAP_RES_M).astype(np.int32)
        iy_v = np.floor(wy / PIRL_MAP_RES_M).astype(np.int32)
        inb_v = (ix_v >= 0) & (ix_v < self._visit_nx) & (iy_v >= 0) & (iy_v < self._visit_ny)
        ix_vs = np.clip(ix_v, 0, self._visit_nx - 1)
        iy_vs = np.clip(iy_v, 0, self._visit_ny - 1)
        vis_c = np.where(inb_v, self._visited[ix_vs, iy_vs], False)
        dt_vis = np.maximum(0.0, float(t_now) - self._visit_t[ix_vs, iy_vs])
        ch3 = vis_c.astype(np.float32)
        ch4 = np.where(vis_c, np.exp(-dt_vis / 20.0), 0.0).astype(np.float32)

        map_obs = np.stack([ch0, ch1, ch2, ch3, ch4], axis=0)[None, ...].astype(np.float32)

        # 2. Strictly shift-invariant 16x24 ego-aligned RF history
        ego_valid = np.zeros(24, dtype=bool)
        ego_prev_v = np.zeros(24, dtype=bool)
        ego_a = np.zeros(24, dtype=np.float64)
        ego_b = np.zeros(24, dtype=np.float64)
        ego_pa = np.zeros(24, dtype=np.float64)
        ego_pb = np.zeros(24, dtype=np.float64)
        ego_age = np.zeros(24, dtype=np.float64)
        ego_dx = np.zeros(24, dtype=np.float64)
        ego_dy = np.zeros(24, dtype=np.float64)
        ego_ts = np.full(24, -1e9, dtype=np.float64)

        for b in range(24):
            if not self._buf_valid[b]:
                continue
            age_s = float(t_now) - self._buf_t[b]
            disp_m = math.hypot(self._buf_x[b] - ex, self._buf_y[b] - ey)
            if age_s > 4.0 or disp_m > 1.0:
                continue
            ang_body = wrap_deg(float(PIRL_ANGLES_CW[b]) - eyaw_cw)
            k = int(round((ang_body + 180.0) / 15.0)) % 24
            if (not ego_valid[k]) or (self._buf_t[b] > ego_ts[k]):
                ego_valid[k] = True
                ego_ts[k] = self._buf_t[b]
                ego_a[k] = self._buf_a[b]
                ego_b[k] = self._buf_b[b]
                ego_prev_v[k] = self._prev_valid[b]
                ego_pa[k] = self._prev_a[b]
                ego_pb[k] = self._prev_b[b]
                ego_age[k] = min(max(0.0, age_s) / 4.0, 1.0)
                ddx = self._buf_x[b] - ex
                ddy = self._buf_y[b] - ey
                ego_dx[k] = np.clip((ddx * fx + ddy * fy) / 1.0, -1.0, 1.0)
                ego_dy[k] = np.clip((ddx * rx_v + ddy * ry_v) / 1.0, -1.0, 1.0)

        rf_obs = np.zeros((16, 24), dtype=np.float32)
        if np.any(ego_valid):
            mt_a = float(np.median(ego_a[ego_valid]))
            mt_b = float(np.median(ego_b[ego_valid]))
            if self._m0_a is None:
                self._m0_a = mt_a
                self._m0_b = mt_b
            m0_a = float(self._m0_a)
            m0_b = float(self._m0_b)

            v_f = ego_valid.astype(np.float32)
            pv_f = (ego_valid & ego_prev_v).astype(np.float32)

            # Channel A (rows 0..7)
            rf_obs[0] = np.where(ego_valid, np.clip((ego_a - mt_a) / 20.0, -1.0, 1.0), 0.0)
            rf_obs[1] = np.where(ego_valid & ego_prev_v, np.clip((ego_a - ego_pa) / 12.0, -1.0, 1.0), 0.0)
            rf_obs[2] = np.where(ego_valid, np.clip((ego_a - m0_a) / 40.0, -1.0, 1.0), 0.0)
            rf_obs[3] = v_f
            rf_obs[4] = pv_f
            rf_obs[5] = np.where(ego_valid, ego_age, 0.0)
            rf_obs[6] = np.where(ego_valid, ego_dx, 0.0)
            rf_obs[7] = np.where(ego_valid, ego_dy, 0.0)

            # Channel B (rows 8..15)
            rf_obs[8] = np.where(ego_valid, np.clip((ego_b - mt_b) / 20.0, -1.0, 1.0), 0.0)
            rf_obs[9] = np.where(ego_valid & ego_prev_v, np.clip((ego_b - ego_pb) / 12.0, -1.0, 1.0), 0.0)
            rf_obs[10] = np.where(ego_valid, np.clip((ego_b - m0_b) / 40.0, -1.0, 1.0), 0.0)
            rf_obs[11] = v_f
            rf_obs[12] = pv_f
            rf_obs[13] = np.where(ego_valid, ego_age, 0.0)
            rf_obs[14] = np.where(ego_valid, ego_dx, 0.0)
            rf_obs[15] = np.where(ego_valid, ego_dy, 0.0)

        rf_obs = rf_obs[None, ...]

        # 3. Auxiliary 12-d vector
        if self._prev_pose is None:
            step_fwd = step_right = dyaw_rad = 0.0
        else:
            px, py, pyaw = self._prev_pose
            ddx, ddy = ex - px, ey - py
            step_fwd = float(np.clip((ddx * fx + ddy * fy) / 0.5, -1.0, 1.0))
            step_right = float(np.clip((ddx * rx_v + ddy * ry_v) / 0.5, -1.0, 1.0))
            dyaw_rad = math.radians(wrap_deg(eyaw_cw - pyaw))
        self._prev_pose = (float(ex), float(ey), float(eyaw_cw))

        g_rad = math.radians(self._last_gimbal_body_deg)
        g_vel = float(np.clip(self._last_gimbal_vel_deg_s / 150.0, -1.0, 1.0))
        rem_frac = float(np.clip((self.max_time_s - t_now) / max(1.0, self.max_time_s), 0.0, 1.0))

        aux_obs = np.array([[
            step_fwd,
            step_right,
            math.sin(dyaw_rad),
            math.cos(dyaw_rad),
            math.sin(g_rad),
            math.cos(g_rad),
            g_vel,
            rem_frac,
            math.sin(self._prev_wp_dir_rad) if self._prev_wp_valid > 0.5 else 0.0,
            math.cos(self._prev_wp_dir_rad) if self._prev_wp_valid > 0.5 else 0.0,
            (self._prev_wp_r_m / 2.5) if self._prev_wp_valid > 0.5 else 0.0,
            self._prev_wp_valid,
        ]], dtype=np.float32)

        return map_obs, rf_obs, aux_obs

    def plan_action_and_stop(
        self,
        ex: float,
        ey: float,
        eyaw_cw: float,
        t_now: float,
        wheel_dist_m: float,
        occ_mapper: LocalOccupancyMapper,
    ) -> Tuple[Tuple[float, float], float, float, bool]:
        """Run one static ONNX step -> `(goal_xy, sweep_center_body, sweep_half_span, should_stop)`."""
        map_obs, rf_obs, aux_obs = self.build_observations(ex, ey, eyaw_cw, t_now, occ_mapper)
        move_logits, stop_logit, h_out = self.sess.run(
            None,
            {"map_obs": map_obs, "rf_obs": rf_obs, "aux_obs": aux_obs, "h_in": self.h},
        )
        self.h = h_out.astype(np.float32)

        z_stop = float(np.clip(stop_logit[0, 0], -30.0, 30.0))
        p_stop = 1.0 / (1.0 + math.exp(-z_stop))
        self.last_stop_prob = p_stop

        should_stop = (wheel_dist_m >= self.min_travel_m) and (p_stop >= self.stop_threshold)

        best_a = int(np.argmax(move_logits[0]))
        k_bin = best_a // 2
        r_idx = best_a % 2
        theta_body_cw = float(PIRL_ANGLES_CW[k_bin])
        r_m = float(PIRL_RADII_M[r_idx])

        self._prev_wp_dir_rad = math.radians(theta_body_cw)
        self._prev_wp_r_m = r_m
        self._prev_wp_valid = 1.0

        theta_world_cw = wrap_deg(eyaw_cw + theta_body_cw)
        phi_ccw = -math.radians(theta_world_cw)
        gx = float(np.clip(ex + r_m * math.cos(phi_ccw), 0.25, self.width_x - 0.25))
        gy = float(np.clip(ey + r_m * math.sin(phi_ccw), 0.25, self.height_y - 0.25))
        self.last_goal_xy = (gx, gy)

        # Shared continuous wide gimbal sweep schedule (matching Codex PIRL-WIN spec)
        sc, sh = clamp_gimbal_window(0.0, 120.0)
        return (gx, gy), sc, sh, should_stop

    def summary(self) -> Dict[str, float]:
        return {
            "mode_x": float(self.last_goal_xy[0]),
            "mode_y": float(self.last_goal_xy[1]),
            "stop_prob": float(self.last_stop_prob),
        }
