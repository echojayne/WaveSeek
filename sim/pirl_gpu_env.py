"""GPU-Vectorized 128-Env Precomputed-Sionna Digital Twin for PIRL-WIN Recurrent PPO Training.

Strictly uses ONLY the 100-room (532-world) training cache `data/pirl_train_twin_100rooms.npz`
(disjoint from Val-12 and Test-28). Reproduces `eval_ieee_cl_benchmark.py` physics 1:1 on GPU:
  - 0.45 s planning cadence (140 max ticks = 63 s after 2.0 s stationary initial survey -> 65 s)
  - Exact 12 Hz continuous gimbal sweep (150 deg/s, [-120, +120] deg, 110 ms lag, 5-6 samples/tick)
  - Exact B210 receiver noise floor (-62.5 dB), RF-B offset (-17.5 dB), ADC ceiling (-5.0 dB),
    0.1 dB quantization, and per-episode unknown p0_shift ~ U[-16, +16] dB
  - Vectorized 120-ray 2D LiDAR online occupancy mapping + 5x64x64 forward-up egocentric crop
  - Vectorized 25x25 observed-free-space shortest-path wavefront planner (matching LidarGridNavigator)
  - Exact shift-invariant 16x24 causal dual-channel angular RF buffer (matching `PIRLWinController`)
  - Training-only ICRA 2024 Eq. (2) 4-term Physics-Informed Reward Shaping (geodesic + AoA + SNR + LS)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from models.baseline_pirl_win import PIRL_ANGLES_CW, PIRL_MAP_G, PIRL_MAP_RES_M, PIRL_RADII_M

EXTENT_M = 16.0
G64 = 64
G128 = 128
RES64 = EXTENT_M / G64    # 0.25 m
RES128 = EXTENT_M / G128  # 0.125 m


class PIRLVectorizedGPUEnv:
    """Batched PyTorch GPU environment running `B` parallel episodes over 532 Sionna RT worlds."""

    def __init__(
        self,
        cache_path: Path,
        num_envs: int = 128,
        device: str = "cuda",
        lam_aoa: float = 0.20,
        lam_snr: float = 0.25,
        lam_ls: float = 0.40,
        max_steps: int = 140,
        rf_b_offset_db: float = -17.5,
        rf_b_offset_jitter_db: float = 2.0,
        seed: int = 42,
    ):
        self.B = int(num_envs)
        self.device = torch.device(device)
        self.lam_aoa = float(lam_aoa)
        self.lam_snr = float(lam_snr)
        self.lam_ls = float(lam_ls)
        self.max_steps = int(max_steps)
        self.rf_b_offset_db = float(rf_b_offset_db)
        self.rf_b_offset_jitter_db = float(rf_b_offset_jitter_db)
        self.plan_dt = 0.45
        self.rf_dt = 1.0 / 12.0
        self.max_time_s = 65.0
        self.near_start_prob = 0.40

        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(seed)
        self.np_rng = np.random.default_rng(seed)

        # Load 100-room / 532-world training-only cache
        d = np.load(cache_path, allow_pickle=False)
        self.room_ids = d["room_ids"].astype(np.int32)
        assert len(self.room_ids) == 100
        self.num_rooms = len(self.room_ids)
        self.num_worlds = int(d["world_room_idx"].shape[0])

        self.room_wh = torch.from_numpy(d["room_wh"]).to(self.device)                 # [100, 2]
        self.occ_64 = torch.from_numpy(d["occ_64"]).to(self.device)                   # [100, 64, 64] bool
        self.nav_64 = torch.from_numpy(d["nav_64"]).to(self.device)                   # [100, 64, 64] bool
        self.nav_128 = torch.from_numpy(d["nav_128"]).to(self.device)                 # [100, 128, 128] bool
        self.world_room_idx = torch.from_numpy(d["world_room_idx"]).long().to(self.device)
        self.world_tx_xy = torch.from_numpy(d["world_tx_xy"]).to(self.device)         # [W, 2]

        # Keep large 128x128 RF gain & physics tensors directly in RTX 4090 VRAM (~900 MB total!)
        self.gain_a = torch.from_numpy(d["gain_a"]).to(self.device)                   # [W, 128, 128, 24] fp16
        self.gain_b = torch.from_numpy(d["gain_b"]).to(self.device)                   # [W, 128, 128, 24] fp16
        self.link_state = torch.from_numpy(d["link_state"]).to(self.device)           # [W, 128, 128] uint8
        self.geod_dist = torch.from_numpy(d["geod_dist"]).to(self.device)             # [W, 128, 128] fp16
        self.aoa_cw_deg = torch.from_numpy(d["aoa_cw_deg"]).to(self.device)           # [W, 128, 128] fp16
        self.snr_dir_cw_deg = torch.from_numpy(d["snr_dir_cw_deg"]).to(self.device)   # [W, 128, 128] fp16
        self.snr_dir_valid = torch.from_numpy(d["snr_dir_valid"]).to(self.device)     # [W, 128, 128] bool

        # Precompute per-world candidate start pools on CPU for ultra-fast curriculum sampling
        geod_np = d["geod_dist"].astype(np.float32)
        nav_np = d["nav_128"]
        w_ridx = d["world_room_idx"]
        self._starts_ord: list[np.ndarray] = []
        self._starts_near_in: list[np.ndarray] = []
        self._starts_near_out: list[np.ndarray] = []
        for wi in range(self.num_worlds):
            ri = int(w_ridx[wi])
            gd = geod_np[wi]
            nv = nav_np[ri]
            tx_x, tx_y = float(d["world_tx_xy"][wi, 0]), float(d["world_tx_xy"][wi, 1])

            def _pts(mask: np.ndarray) -> np.ndarray:
                xs, ys = np.nonzero(mask)
                if len(xs) == 0:
                    xs, ys = np.nonzero(nv & (gd < 50.0))
                pts = np.stack([(xs + 0.5) * RES128, (ys + 0.5) * RES128], axis=-1).astype(np.float32)
                return pts

            # Ordinary starts: geodesic >= 4.0 m and reachable (< 26 m)
            m_ord = nv & (gd >= 4.0) & (gd <= 26.0)
            if not np.any(m_ord):
                m_ord = nv & (gd >= 2.0) & (gd < 50.0)
            # Near-target inside arrival boundary: 0.35 <= geod <= 1.0 m
            m_in = nv & (gd >= 0.35) & (gd <= 1.00)
            # Near-target outside arrival boundary: 1.05 <= geod <= 2.4 m (plus Euclidean-close behind walls!)
            xs_all, ys_all = np.nonzero(nv & (gd > 1.05) & (gd < 50.0))
            euc_all = np.hypot((xs_all + 0.5) * RES128 - tx_x, (ys_all + 0.5) * RES128 - tx_y)
            m_out = nv & (gd >= 1.05) & (gd <= 2.30)
            m_wall = np.zeros_like(nv)
            wall_sel = (euc_all <= 1.6) & (gd[xs_all, ys_all] > 1.8)
            if np.any(wall_sel):
                m_wall[xs_all[wall_sel], ys_all[wall_sel]] = True
            self._starts_ord.append(_pts(m_ord))
            self._starts_near_in.append(_pts(m_in))
            self._starts_near_out.append(_pts(m_out | m_wall))

        # Precompute LiDAR ray offsets: 120 rays x 48 steps (0.25 m .. 12.0 m)
        ray_angs = torch.linspace(0.0, 2.0 * math.pi, 121, device=self.device)[:-1]
        ray_dists = torch.arange(1, 49, device=self.device, dtype=torch.float32) * RES64  # [48]
        self._ray_dx = (torch.cos(ray_angs)[:, None] * ray_dists[None, :])  # [120, 48]
        self._ray_dy = (torch.sin(ray_angs)[:, None] * ray_dists[None, :])  # [120, 48]

        # Precompute ego-centric 64x64 offsets (forward UP = -row, right RIGHT = +col)
        coords = torch.arange(PIRL_MAP_G, device=self.device, dtype=torch.float32)
        rr, cc = torch.meshgrid(coords, coords, indexing="ij")
        self._ego_fwd_m = (31.5 - rr) * PIRL_MAP_RES_M    # [64, 64]
        self._ego_right_m = (cc - 31.5) * PIRL_MAP_RES_M  # [64, 64]

        # Precompute 25x25 local wavefront patch offsets
        self._loc_R = 12
        self._loc_K = 2 * self._loc_R + 1  # 25
        lo = torch.arange(-self._loc_R, self._loc_R + 1, device=self.device, dtype=torch.long)
        lx, ly = torch.meshgrid(lo, lo, indexing="ij")
        self._loc_ox = lx  # [25, 25]
        self._loc_oy = ly  # [25, 25]

        # Action table: 48 polar actions -> (angle_body_cw_deg, radius_m)
        ang_t = torch.from_numpy(PIRL_ANGLES_CW).to(self.device)  # [24]
        self._act_ang_cw = ang_t.repeat_interleave(2)             # [48]
        self._act_rad_m = torch.tensor(PIRL_RADII_M, device=self.device).repeat(24)  # [48]
        self._angles_cw_24 = ang_t

        # Allocate per-env dynamic state tensors
        B = self.B
        self.env_world = torch.zeros(B, dtype=torch.long, device=self.device)
        self.env_room = torch.zeros(B, dtype=torch.long, device=self.device)
        self.x = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.y = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.yaw_cw = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.prev_x = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.prev_y = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.prev_yaw_cw = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.sim_t = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.next_rf_t = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.wheel_dist = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.step_cnt = torch.zeros(B, dtype=torch.long, device=self.device)

        # Gimbal continuous state + 110 ms lag proxy
        self.gimbal_deg = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.gimbal_dir = torch.ones(B, dtype=torch.float32, device=self.device)
        self.gimbal_vel = torch.zeros(B, dtype=torch.float32, device=self.device)

        # Per-episode randomized unknown RF offsets (exact B210 model!)
        self.ep_p0_db = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.ep_rfb_off_db = torch.zeros(B, dtype=torch.float32, device=self.device)

        # Online explored 64x64 LiDAR map + visit history
        self.seen_64 = torch.zeros((B, G64, G64), dtype=torch.bool, device=self.device)
        self.visited_64 = torch.zeros((B, G64, G64), dtype=torch.bool, device=self.device)
        self.visit_t_64 = torch.full((B, G64, G64), -1e9, dtype=torch.float32, device=self.device)

        # Causal 24-bin world-frame RF buffer (exact match to PIRLWinController!)
        self.buf_valid = torch.zeros((B, 24), dtype=torch.bool, device=self.device)
        self.buf_a = torch.zeros((B, 24), dtype=torch.float32, device=self.device)
        self.buf_b = torch.zeros((B, 24), dtype=torch.float32, device=self.device)
        self.buf_t = torch.full((B, 24), -1e9, dtype=torch.float32, device=self.device)
        self.buf_x = torch.zeros((B, 24), dtype=torch.float32, device=self.device)
        self.buf_y = torch.zeros((B, 24), dtype=torch.float32, device=self.device)
        self.prev_buf_valid = torch.zeros((B, 24), dtype=torch.bool, device=self.device)
        self.prev_buf_a = torch.zeros((B, 24), dtype=torch.float32, device=self.device)
        self.prev_buf_b = torch.zeros((B, 24), dtype=torch.float32, device=self.device)
        self.m0_set = torch.zeros(B, dtype=torch.bool, device=self.device)
        self.m0_a = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.m0_b = torch.zeros(B, dtype=torch.float32, device=self.device)

        # Previous action memory for aux_obs
        self.prev_wp_dir_rad = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.prev_wp_r_m = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.prev_wp_valid = torch.zeros(B, dtype=torch.float32, device=self.device)

        # Episode diagnostics
        self.ep_ever_reached = torch.zeros(B, dtype=torch.bool, device=self.device)

    @staticmethod
    def _wrap_deg_t(ang: torch.Tensor) -> torch.Tensor:
        return torch.remainder(ang + 180.0, 360.0) - 180.0

    def _update_lidar_batch(self, env_idx: torch.Tensor) -> None:
        """Vectorized 120-ray 2D LiDAR visibility carving on 64x64 occupancy grid."""
        if env_idx.numel() == 0:
            return
        ridx = self.env_room[env_idx]                     # [K]
        rx = self.x[env_idx][:, None, None]               # [K, 1, 1]
        ry = self.y[env_idx][:, None, None]
        qx = torch.floor((rx + self._ray_dx[None]) / RES64).long()  # [K, 120, 48]
        qy = torch.floor((ry + self._ray_dy[None]) / RES64).long()
        inb = (qx >= 0) & (qx < G64) & (qy >= 0) & (qy < G64)
        qx_s = qx.clamp(0, G64 - 1)
        qy_s = qy.clamp(0, G64 - 1)

        occ_ray = self.occ_64[ridx[:, None, None], qx_s, qy_s] | (~inb)  # [K, 120, 48]
        # Visible up to and including the FIRST hit obstacle cell along each ray
        hits_before = torch.cumsum(occ_ray.to(torch.int32), dim=-1) - occ_ray.to(torch.int32)
        vis = (hits_before == 0) & inb  # [K, 120, 48]

        # Scatter True into seen_64[env_idx]
        K = env_idx.numel()
        flat_seen = self.seen_64[env_idx].view(K, -1)
        flat_idx = (qx_s * G64 + qy_s).view(K, -1)
        flat_seen.scatter_(1, flat_idx, flat_seen.gather(1, flat_idx) | vis.view(K, -1))
        self.seen_64[env_idx] = flat_seen.view(K, G64, G64)

        # Mark current cell seen + visited
        ix0 = torch.floor(self.x[env_idx] / RES64).long().clamp(0, G64 - 1)
        iy0 = torch.floor(self.y[env_idx] / RES64).long().clamp(0, G64 - 1)
        self.seen_64[env_idx, ix0, iy0] = True
        self.visited_64[env_idx, ix0, iy0] = True
        self.visit_t_64[env_idx, ix0, iy0] = self.sim_t[env_idx]

    def _ingest_rf_sample(self, env_idx: torch.Tensor, sample_t: torch.Tensor) -> None:
        """Synthesize 12 Hz B210 dual-channel PSD contrast & insert into causal 24-bin buffer."""
        if env_idx.numel() == 0:
            return
        widx = self.env_world[env_idx]
        ix128 = torch.floor(self.x[env_idx] / RES128).long().clamp(0, G128 - 1)
        iy128 = torch.floor(self.y[env_idx] / RES128).long().clamp(0, G128 - 1)

        # Backlash + world pointing angle (physical lags commanded by 0.11 s -> ~16.5 deg during sweep)
        backlash = (torch.rand(env_idx.numel(), device=self.device, generator=self.rng) * 3.0 - 1.5)
        phys_body = self.gimbal_deg[env_idx] - self.gimbal_vel[env_idx] * 0.11 + backlash
        phys_world_cw = self._wrap_deg_t(phys_body + self.yaw_cw[env_idx])

        # Circular linear interpolation across adjacent 24 azimuth bins (15 deg spacing)
        f_bin = torch.remainder(phys_world_cw + 180.0, 360.0) / 15.0  # [0, 24)
        b0 = torch.floor(f_bin).long() % 24
        b1 = (b0 + 1) % 24
        frac = (f_bin - torch.floor(f_bin)).to(torch.float32)

        ga0 = self.gain_a[widx, ix128, iy128, b0].float()
        ga1 = self.gain_a[widx, ix128, iy128, b1].float()
        gb0 = self.gain_b[widx, ix128, iy128, b0].float()
        gb1 = self.gain_b[widx, ix128, iy128, b1].float()
        ga_db = ga0 + frac * (ga1 - ga0)
        gb_db = gb0 + frac * (gb1 - gb0)

        # Exact B210 signal + noise floor + ADC ceiling + 0.1 dB quantization
        p0 = self.ep_p0_db[env_idx]
        rfb_off = self.ep_rfb_off_db[env_idx]
        # Linear signal + noise power (noise_floor = -62.5 dB, Gamma(64) fluctuation ~ N(0, 0.55 dB))
        n0_lin = 10.0 ** (-62.5 / 10.0)
        sig_a_lin = torch.pow(10.0, (p0 + ga_db).clamp(-150.0, 20.0) / 10.0)
        sig_b_lin = torch.pow(10.0, (p0 + rfb_off + gb_db).clamp(-150.0, 20.0) / 10.0)
        # Finite-sample Gamma(64) noise variance on signal+ref bands
        na_j = torch.exp(torch.randn(env_idx.numel(), device=self.device, generator=self.rng) * 0.06)
        nb_j = torch.exp(torch.randn(env_idx.numel(), device=self.device, generator=self.rng) * 0.06)
        ra_j = torch.exp(torch.randn(env_idx.numel(), device=self.device, generator=self.rng) * 0.06)
        rb_j = torch.exp(torch.randn(env_idx.numel(), device=self.device, generator=self.rng) * 0.06)

        pa_db = (10.0 * torch.log10((sig_a_lin + n0_lin * na_j).clamp_min(1e-20))).clamp_max(-5.0)
        pb_db = (10.0 * torch.log10((sig_b_lin + n0_lin * nb_j).clamp_min(1e-20))).clamp_max(-5.0)
        ref_a_db = 10.0 * torch.log10(torch.full_like(pa_db, n0_lin) * ra_j)
        ref_b_db = 10.0 * torch.log10(torch.full_like(pb_db, n0_lin) * rb_j)

        ca_db = torch.round((pa_db - ref_a_db) * 10.0) * 0.1
        cb_db = torch.round((pb_db - ref_b_db) * 10.0) * 0.1

        # Lag-compensated observation world angle (matches `eval_ieee_cl_benchmark.py`!)
        obs_world_cw = self._wrap_deg_t(self.gimbal_deg[env_idx] - self.gimbal_vel[env_idx] * 0.11 + self.yaw_cw[env_idx])
        bin_w = torch.round(torch.remainder(obs_world_cw + 180.0, 360.0) / 15.0).long() % 24

        # Update causal world-frame buffer (updating prev_buf when dt >= 0.35 s)
        cur_v = self.buf_valid[env_idx, bin_w]
        cur_t = self.buf_t[env_idx, bin_w]
        push_prev = cur_v & ((sample_t - cur_t) >= 0.35)
        self.prev_buf_valid[env_idx, bin_w] = torch.where(push_prev, torch.ones_like(cur_v), self.prev_buf_valid[env_idx, bin_w])
        self.prev_buf_a[env_idx, bin_w] = torch.where(push_prev, self.buf_a[env_idx, bin_w], self.prev_buf_a[env_idx, bin_w])
        self.prev_buf_b[env_idx, bin_w] = torch.where(push_prev, self.buf_b[env_idx, bin_w], self.prev_buf_b[env_idx, bin_w])

        self.buf_valid[env_idx, bin_w] = True
        self.buf_a[env_idx, bin_w] = ca_db
        self.buf_b[env_idx, bin_w] = cb_db
        self.buf_t[env_idx, bin_w] = sample_t
        self.buf_x[env_idx, bin_w] = self.x[env_idx]
        self.buf_y[env_idx, bin_w] = self.y[env_idx]

    def _advance_gimbal_and_rf(self, env_idx: torch.Tensor, duration_s: float) -> None:
        """Advance gimbal & trigger exact 12 Hz RF samples over `duration_s`."""
        if env_idx.numel() == 0:
            return
        t_start = self.sim_t[env_idx].clone()
        t_end = t_start + duration_s
        n_sub = max(1, int(round(duration_s / 0.05)))
        sub_dt = duration_s / n_sub
        speed_dps = 150.0  # fast_aim=True: 1.5 deg / 0.01 s

        for s in range(n_sub):
            t_now = t_start + (s + 1) * sub_dt
            g_new = self.gimbal_deg[env_idx] + self.gimbal_dir[env_idx] * speed_dps * sub_dt
            hit_hi = g_new >= 120.0
            hit_lo = g_new <= -120.0
            self.gimbal_dir[env_idx] = torch.where(hit_hi, -torch.ones_like(g_new), self.gimbal_dir[env_idx])
            self.gimbal_dir[env_idx] = torch.where(hit_lo, torch.ones_like(g_new), self.gimbal_dir[env_idx])
            self.gimbal_deg[env_idx] = g_new.clamp(-120.0, 120.0)
            self.gimbal_vel[env_idx] = self.gimbal_dir[env_idx] * speed_dps

            fire = t_now >= self.next_rf_t[env_idx]
            if torch.any(fire):
                f_envs = env_idx[fire]
                self.next_rf_t[f_envs] += self.rf_dt
                self._ingest_rf_sample(f_envs, t_now[fire])

        self.sim_t[env_idx] = t_end

    def reset_envs(self, env_idx: torch.Tensor) -> None:
        """Reset specified environment indices with near-target curriculum & 2.0 s initial survey."""
        K = env_idx.numel()
        if K == 0:
            return
        idx_cpu = env_idx.detach().cpu().numpy()
        worlds_np = self.np_rng.integers(0, self.num_worlds, size=K)
        sx = np.empty(K, dtype=np.float32)
        sy = np.empty(K, dtype=np.float32)
        is_near = np.zeros(K, dtype=bool)
        ref_x = np.empty(K, dtype=np.float32)
        ref_y = np.empty(K, dtype=np.float32)
        for i, wi in enumerate(worlds_np):
            ord_pt = self._starts_ord[wi][self.np_rng.integers(0, len(self._starts_ord[wi]))]
            ref_x[i], ref_y[i] = ord_pt[0], ord_pt[1]
            if self.np_rng.random() < self.near_start_prob:
                is_near[i] = True
                pool = self._starts_near_in[wi] if (self.np_rng.random() < 0.5) else self._starts_near_out[wi]
                pt = pool[self.np_rng.integers(0, len(pool))]
            else:
                pt = ord_pt
            sx[i], sy[i] = pt[0], pt[1]

        w_t = torch.from_numpy(worlds_np).long().to(self.device)
        self.env_world[env_idx] = w_t
        self.env_room[env_idx] = self.world_room_idx[w_t]
        self.x[env_idx] = torch.from_numpy(sx).to(self.device)
        self.y[env_idx] = torch.from_numpy(sy).to(self.device)
        self.yaw_cw[env_idx] = torch.rand(K, device=self.device, generator=self.rng) * 360.0 - 180.0
        self.prev_x[env_idx] = self.x[env_idx]
        self.prev_y[env_idx] = self.y[env_idx]
        self.prev_yaw_cw[env_idx] = self.yaw_cw[env_idx]
        self.sim_t[env_idx] = 0.0
        self.next_rf_t[env_idx] = 0.0
        self.wheel_dist[env_idx] = 0.0
        self.step_cnt[env_idx] = 0

        self.gimbal_deg[env_idx] = torch.rand(K, device=self.device, generator=self.rng) * 240.0 - 120.0
        self.gimbal_dir[env_idx] = torch.where(
            torch.rand(K, device=self.device, generator=self.rng) < 0.5,
            torch.ones(K, device=self.device),
            -torch.ones(K, device=self.device),
        )
        self.gimbal_vel[env_idx] = self.gimbal_dir[env_idx] * 150.0

        self.ep_p0_db[env_idx] = 20.0 + (torch.rand(K, device=self.device, generator=self.rng) * 32.0 - 16.0)
        j_b = self.rf_b_offset_jitter_db
        self.ep_rfb_off_db[env_idx] = self.rf_b_offset_db + (
            (torch.rand(K, device=self.device, generator=self.rng) * (2.0 * j_b) - j_b) if j_b > 0.0 else 0.0
        )

        self.seen_64[env_idx] = False
        self.visited_64[env_idx] = False
        self.visit_t_64[env_idx] = -1e9
        self.buf_valid[env_idx] = False
        self.buf_a[env_idx] = 0.0
        self.buf_b[env_idx] = 0.0
        self.buf_t[env_idx] = -1e9
        self.prev_buf_valid[env_idx] = False
        self.prev_buf_a[env_idx] = 0.0
        self.prev_buf_b[env_idx] = 0.0
        self.m0_set[env_idx] = False
        self.m0_a[env_idx] = 0.0
        self.m0_b[env_idx] = 0.0
        self.prev_wp_dir_rad[env_idx] = 0.0
        self.prev_wp_r_m[env_idx] = 0.0
        self.prev_wp_valid[env_idx] = 0.0
        self.ep_ever_reached[env_idx] = False

        # For near-target curriculum starts, initialize episode-reference (m0_a, m0_b) from an ordinary
        # far-start cell in the same world so episode-relative gain rise matches true approach trajectories!
        near_t = torch.from_numpy(is_near).to(self.device)
        if bool(near_t.any()):
            n_envs = env_idx[near_t]
            nw = self.env_world[n_envs]
            rix = torch.floor(torch.from_numpy(ref_x[is_near]).to(self.device) / RES128).long().clamp(0, G128 - 1)
            riy = torch.floor(torch.from_numpy(ref_y[is_near]).to(self.device) / RES128).long().clamp(0, G128 - 1)
            ga_med = torch.median(self.gain_a[nw, rix, riy, :].float(), dim=-1).values
            gb_med = torch.median(self.gain_b[nw, rix, riy, :].float(), dim=-1).values
            n0_lin = 10.0 ** (-62.5 / 10.0)
            p0_n = self.ep_p0_db[n_envs]
            rfb_n = self.ep_rfb_off_db[n_envs]
            ca_ref = (10.0 * torch.log10((torch.pow(10.0, (p0_n + ga_med).clamp(-150.0, 20.0) / 10.0) + n0_lin).clamp_min(1e-20))).clamp_max(-5.0) - (-62.5)
            cb_ref = (10.0 * torch.log10((torch.pow(10.0, (p0_n + rfb_n + gb_med).clamp(-150.0, 20.0) / 10.0) + n0_lin).clamp_min(1e-20))).clamp_max(-5.0) - (-62.5)
            self.m0_a[n_envs] = ca_ref
            self.m0_b[n_envs] = cb_ref
            self.m0_set[n_envs] = True

        # Initial LiDAR scan + 2.0 s stationary RF sweep (matching `survey_s = 2.0` in eval!)
        self._update_lidar_batch(env_idx)
        self._advance_gimbal_and_rf(env_idx, 2.0)
        self._update_lidar_batch(env_idx)

    def reset_all(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        all_idx = torch.arange(self.B, device=self.device, dtype=torch.long)
        self.reset_envs(all_idx)
        return self.get_observations()

    def get_observations(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build exact `[B, 5, 64, 64]`, `[B, 16, 24]`, `[B, 12]` matching `PIRLWinController` 1:1."""
        B = self.B
        ridx = self.env_room
        occ_true = self.occ_64[ridx]  # [B, 64, 64] bool
        seen = self.seen_64           # [B, 64, 64] bool

        # World-frame 5 channels on 64x64: [occ_prob, seen, inflated_obs, visited, recency]
        obs_occ_bin = (occ_true & seen).float()
        # 3x3 dilation (~0.25-0.375 m robot footprint inflation) on observed walls
        inf_obs = F.max_pool2d(obs_occ_bin.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
        ch0_w = torch.where(seen, occ_true.float(), torch.full_like(obs_occ_bin, 0.5))
        ch1_w = seen.float()
        ch2_w = inf_obs
        ch3_w = self.visited_64.float()
        dt_vis = (self.sim_t[:, None, None] - self.visit_t_64).clamp_min(0.0)
        ch4_w = torch.where(self.visited_64, torch.exp(-dt_vis / 20.0), torch.zeros_like(dt_vis))

        world_5 = torch.stack([ch0_w, ch1_w, ch2_w, ch3_w, ch4_w], dim=1)  # [B, 5, 64, 64]

        # Egocentric rotated 64x64 sampling (forward UP, right RIGHT)
        phi_ccw = -torch.deg2rad(self.yaw_cw)  # [B]
        fx, fy = torch.cos(phi_ccw), torch.sin(phi_ccw)
        rx_v, ry_v = torch.sin(phi_ccw), -torch.cos(phi_ccw)

        wx = self.x[:, None, None] + self._ego_fwd_m[None] * fx[:, None, None] + self._ego_right_m[None] * rx_v[:, None, None]
        wy = self.y[:, None, None] + self._ego_fwd_m[None] * fy[:, None, None] + self._ego_right_m[None] * ry_v[:, None, None]

        # Note world_5 layout is [B, C, X=H, Y=W] -> grid_sample expects (grid_y_norm, grid_x_norm)
        ix_f = wx / RES64 - 0.5  # [0..63]
        iy_f = wy / RES64 - 0.5
        inb = (wx >= 0.0) & (wx < EXTENT_M) & (wy >= 0.0) & (wy < EXTENT_M)
        gx_norm = (ix_f / (G64 - 1.0)) * 2.0 - 1.0
        gy_norm = (iy_f / (G64 - 1.0)) * 2.0 - 1.0
        grid = torch.stack([gy_norm, gx_norm], dim=-1)  # [B, 64, 64, 2]
        map_obs = F.grid_sample(world_5, grid, mode="nearest", padding_mode="zeros", align_corners=True)
        # Out-of-bounds cells: ch0=1.0 (occupied), ch1=0.0, ch2=1.0 (inflated), ch3=0, ch4=0
        oob = ~inb
        map_obs[:, 0] = torch.where(oob, torch.ones_like(map_obs[:, 0]), map_obs[:, 0])
        map_obs[:, 2] = torch.where(oob, torch.ones_like(map_obs[:, 2]), map_obs[:, 2])

        # 2. Strictly shift-invariant 16x24 ego-aligned RF history
        age_s = (self.sim_t[:, None] - self.buf_t).clamp_min(0.0)  # [B, 24]
        ddx = self.buf_x - self.x[:, None]
        ddy = self.buf_y - self.y[:, None]
        disp_m = torch.hypot(ddx, ddy)
        alive = self.buf_valid & (age_s <= 4.0) & (disp_m <= 1.0)  # [B, 24]

        # Circular roll by yaw_bin = round(yaw_cw / 15) to align world bins -> robot ego bins!
        # ego_bin k has theta_body_cw = -180 + 15*k -> world angle = yaw_cw + theta_body_cw
        # => world_bin b = (k + shift) % 24 where shift = round(yaw_cw / 15)
        shift = torch.round(self.yaw_cw / 15.0).long()  # [B]
        k_idx = torch.arange(24, device=self.device)[None, :]  # [1, 24]
        b_src = torch.remainder(k_idx + shift[:, None], 24)    # [B, 24]

        ego_valid = alive.gather(1, b_src)
        ego_pv = self.prev_buf_valid.gather(1, b_src) & ego_valid
        ego_a = self.buf_a.gather(1, b_src)
        ego_b = self.buf_b.gather(1, b_src)
        ego_pa = self.prev_buf_a.gather(1, b_src)
        ego_pb = self.prev_buf_b.gather(1, b_src)
        ego_age = (age_s.gather(1, b_src) / 4.0).clamp(0.0, 1.0)
        dx_s = ddx.gather(1, b_src)
        dy_s = ddy.gather(1, b_src)
        ego_dx = ((dx_s * fx[:, None] + dy_s * fy[:, None]) / 1.0).clamp(-1.0, 1.0)
        ego_dy = ((dx_s * rx_v[:, None] + dy_s * ry_v[:, None]) / 1.0).clamp(-1.0, 1.0)

        # Masked median per env (strictly shift-invariant!)
        any_v = ego_valid.any(dim=1)  # [B]
        n_v = ego_valid.sum(dim=1).clamp_min(1)  # [B]
        # Sort valid entries first by replacing invalid with +1e9, then take middle index
        a_sort, _ = torch.sort(torch.where(ego_valid, ego_a, torch.full_like(ego_a, 1e9)), dim=1)
        b_sort, _ = torch.sort(torch.where(ego_valid, ego_b, torch.full_like(ego_b, 1e9)), dim=1)
        mid0 = ((n_v - 1) // 2).unsqueeze(1)
        mid1 = (n_v // 2).unsqueeze(1)
        mt_a = 0.5 * (a_sort.gather(1, mid0) + a_sort.gather(1, mid1)).squeeze(1)
        mt_b = 0.5 * (b_sort.gather(1, mid0) + b_sort.gather(1, mid1)).squeeze(1)
        mt_a = torch.where(any_v, mt_a, torch.zeros_like(mt_a))
        mt_b = torch.where(any_v, mt_b, torch.zeros_like(mt_b))

        first_set = any_v & (~self.m0_set)
        self.m0_a = torch.where(first_set, mt_a, self.m0_a)
        self.m0_b = torch.where(first_set, mt_b, self.m0_b)
        self.m0_set = self.m0_set | first_set

        vf = ego_valid.float()
        pvf = ego_pv.float()
        zero = torch.zeros_like(ego_a)

        rf_obs = torch.stack([
            torch.where(ego_valid, ((ego_a - mt_a[:, None]) / 20.0).clamp(-1.0, 1.0), zero),
            torch.where(ego_pv, ((ego_a - ego_pa) / 12.0).clamp(-1.0, 1.0), zero),
            torch.where(ego_valid, ((ego_a - self.m0_a[:, None]) / 40.0).clamp(-1.0, 1.0), zero),
            vf,
            pvf,
            torch.where(ego_valid, ego_age, zero),
            torch.where(ego_valid, ego_dx, zero),
            torch.where(ego_valid, ego_dy, zero),
            torch.where(ego_valid, ((ego_b - mt_b[:, None]) / 20.0).clamp(-1.0, 1.0), zero),
            torch.where(ego_pv, ((ego_b - ego_pb) / 12.0).clamp(-1.0, 1.0), zero),
            torch.where(ego_valid, ((ego_b - self.m0_b[:, None]) / 40.0).clamp(-1.0, 1.0), zero),
            vf,
            pvf,
            torch.where(ego_valid, ego_age, zero),
            torch.where(ego_valid, ego_dx, zero),
            torch.where(ego_valid, ego_dy, zero),
        ], dim=1)  # [B, 16, 24]

        # 3. Auxiliary 12-d vector
        sdx = self.x - self.prev_x
        sdy = self.y - self.prev_y
        step_fwd = ((sdx * fx + sdy * fy) / 0.5).clamp(-1.0, 1.0)
        step_right = ((sdx * rx_v + sdy * ry_v) / 0.5).clamp(-1.0, 1.0)
        dyaw_rad = torch.deg2rad(self._wrap_deg_t(self.yaw_cw - self.prev_yaw_cw))
        g_rad = torch.deg2rad(self.gimbal_deg)
        g_vel = (self.gimbal_vel / 150.0).clamp(-1.0, 1.0)
        rem_frac = ((self.max_time_s - self.sim_t) / self.max_time_s).clamp(0.0, 1.0)
        pv = self.prev_wp_valid

        aux_obs = torch.stack([
            step_fwd,
            step_right,
            torch.sin(dyaw_rad),
            torch.cos(dyaw_rad),
            torch.sin(g_rad),
            torch.cos(g_rad),
            g_vel,
            rem_frac,
            torch.sin(self.prev_wp_dir_rad) * pv,
            torch.cos(self.prev_wp_dir_rad) * pv,
            (self.prev_wp_r_m / 2.5) * pv,
            pv,
        ], dim=-1)  # [B, 12]

        return map_obs, rf_obs, aux_obs

    def _local_wavefront_step(self, env_idx: torch.Tensor, goal_x: torch.Tensor, goal_y: torch.Tensor) -> None:
        """GPU-vectorized 25x25 observed-free-space shortest-path step (matching LidarGridNavigator + OmniSafetyFilter)."""
        K = env_idx.numel()
        if K == 0:
            return
        ridx = self.env_room[env_idx]
        cur_ix = torch.floor(self.x[env_idx] / RES64).long().clamp(0, G64 - 1)
        cur_iy = torch.floor(self.y[env_idx] / RES64).long().clamp(0, G64 - 1)

        # Extract 25x25 observed-free patch around each robot
        px = cur_ix[:, None, None] + self._loc_ox[None]  # [K, 25, 25]
        py = cur_iy[:, None, None] + self._loc_oy[None]
        inb = (px >= 0) & (px < G64) & (py >= 0) & (py < G64)
        px_s = px.clamp(0, G64 - 1)
        py_s = py.clamp(0, G64 - 1)

        occ_patch = self.occ_64[ridx[:, None, None], px_s, py_s] & self.seen_64[env_idx[:, None, None], px_s, py_s]
        # Inflate observed obstacles slightly for doorway clearance (matching LidarGridNavigator)
        inf_patch = F.max_pool2d(occ_patch.float().unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1) > 0.5
        passable = inb & (~inf_patch)
        # Ensure robot's own center cell is always passable
        passable[:, self._loc_R, self._loc_R] = True

        # Local goal cell inside 25x25 patch
        gx_c = (torch.floor(goal_x / RES64).long() - cur_ix + self._loc_R).clamp(0, self._loc_K - 1)
        gy_c = (torch.floor(goal_y / RES64).long() - cur_iy + self._loc_R).clamp(0, self._loc_K - 1)

        # Initialize wavefront distance = 0 at goal cell (or nearest passable cell if goal sits inside known wall!)
        d_to_goal = (self._loc_ox[None] + self._loc_R - gx_c[:, None, None]).float().pow(2) + \
                    (self._loc_oy[None] + self._loc_R - gy_c[:, None, None]).float().pow(2)
        d_masked = torch.where(passable, d_to_goal, torch.full_like(d_to_goal, 1e6))
        best_flat = d_masked.view(K, -1).argmin(dim=1)
        tx_l = best_flat // self._loc_K
        ty_l = best_flat % self._loc_K

        dist = torch.full((K, 1, self._loc_K, self._loc_K), 1e4, device=self.device, dtype=torch.float32)
        dist[torch.arange(K, device=self.device), 0, tx_l, ty_l] = 0.0
        pass_4 = passable.unsqueeze(1)
        # 18 parallel wavefront relaxations -> exact shortest path around corners/walls up to 4.5 m!
        for _ in range(18):
            nbr_min = -F.max_pool2d(-dist, kernel_size=3, stride=1, padding=1) + 1.0
            dist = torch.where(pass_4, torch.minimum(dist, nbr_min), torch.full_like(dist, 1e4))

        # Pick best 8-connected neighbor of center (R, R) minimizing wavefront distance
        center_3x3 = dist[:, 0, self._loc_R - 1 : self._loc_R + 2, self._loc_R - 1 : self._loc_R + 2].reshape(K, 9)
        best_n = center_3x3.argmin(dim=1)
        ndx = (best_n // 3 - 1).float()
        ndy = (best_n % 3 - 1).float()
        has_path = (center_3x3.min(dim=1).values < 500.0) & ((ndx != 0) | (ndy != 0))

        # Target unit direction: shortest-path neighbor if reachable, else direct line to goal
        dir_x = torch.where(has_path, ndx, goal_x - self.x[env_idx])
        dir_y = torch.where(has_path, ndy, goal_y - self.y[env_idx])
        norm = torch.hypot(dir_x, dir_y).clamp_min(1e-6)
        ux = dir_x / norm
        uy = dir_y / norm

        # Move in 3 physical substeps over 0.45 s (0.44 m/s max, 0.24 m/s near goal), checking nav_128!
        d_rem = torch.hypot(goal_x - self.x[env_idx], goal_y - self.y[env_idx])
        speed = torch.where(d_rem < 1.2, torch.full_like(d_rem, 0.24), torch.full_like(d_rem, 0.44))
        sub_step = speed * (self.plan_dt / 3.0)
        wh = self.room_wh[ridx]

        # Rotate yaw smoothly toward goal bearing (matching eval_ieee_cl_benchmark.py look-at heading)
        bear_cw = -torch.rad2deg(torch.atan2(uy, ux))
        dyaw = self._wrap_deg_t(bear_cw - self.yaw_cw[env_idx]).clamp(-28.0, 28.0)
        self.yaw_cw[env_idx] = self._wrap_deg_t(self.yaw_cw[env_idx] + dyaw)

        for _ in range(3):
            nx = (self.x[env_idx] + ux * sub_step).clamp_min(0.28).minimum(wh[:, 0] - 0.28)
            ny = (self.y[env_idx] + uy * sub_step).clamp_min(0.28).minimum(wh[:, 1] - 0.28)
            ix1 = torch.floor(nx / RES128).long().clamp(0, G128 - 1)
            iy1 = torch.floor(ny / RES128).long().clamp(0, G128 - 1)
            ok = self.nav_128[ridx, ix1, iy1]

            # Safety-filter wall-sliding fallback along X or Y axis if diagonal hits wall
            nx_x = nx
            iy0 = torch.floor(self.y[env_idx] / RES128).long().clamp(0, G128 - 1)
            ok_x = (~ok) & self.nav_128[ridx, ix1, iy0]

            ny_y = ny
            ix0 = torch.floor(self.x[env_idx] / RES128).long().clamp(0, G128 - 1)
            ok_y = (~ok) & (~ok_x) & self.nav_128[ridx, ix0, iy1]

            fin_x = torch.where(ok, nx, torch.where(ok_x, nx_x, self.x[env_idx]))
            fin_y = torch.where(ok, ny, torch.where(ok_y, ny_y, self.y[env_idx]))
            self.wheel_dist[env_idx] += torch.hypot(fin_x - self.x[env_idx], fin_y - self.y[env_idx])
            self.x[env_idx] = fin_x
            self.y[env_idx] = fin_y

    def step(
        self,
        move_act: torch.Tensor,   # [B] long in 0..47
        stop_act: torch.Tensor,   # [B] bool (True = declare STOP)
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor, Dict[str, float]]:
        """Execute one 0.45 s planning tick across all B envs, compute ICRA Eq.(2) PIRL rewards, auto-reset done."""
        B = self.B
        widx = self.env_world

        # Pre-step privileged training-only physics state at x_t
        ix0 = torch.floor(self.x / RES128).long().clamp(0, G128 - 1)
        iy0 = torch.floor(self.y / RES128).long().clamp(0, G128 - 1)
        d_prev = self.geod_dist[widx, ix0, iy0].float()
        ls_prev = self.link_state[widx, ix0, iy0].float()
        aoa_t = self.aoa_cw_deg[widx, ix0, iy0].float()
        snr_t = self.snr_dir_cw_deg[widx, ix0, iy0].float()
        snr_v = self.snr_dir_valid[widx, ix0, iy0]

        # Selected polar waypoint in world frame
        theta_body_cw = self._act_ang_cw[move_act]
        r_m = self._act_rad_m[move_act]
        theta_world_cw = self._wrap_deg_t(self.yaw_cw + theta_body_cw)
        phi_ccw = -torch.deg2rad(theta_world_cw)
        wh = self.room_wh[self.env_room]
        goal_x = (self.x + r_m * torch.cos(phi_ccw)).clamp_min(0.25).minimum(wh[:, 0] - 0.25)
        goal_y = (self.y + r_m * torch.sin(phi_ccw)).clamp_min(0.25).minimum(wh[:, 1] - 0.25)

        # Save previous pose for aux_obs
        self.prev_x.copy_(self.x)
        self.prev_y.copy_(self.y)
        self.prev_yaw_cw.copy_(self.yaw_cw)
        self.prev_wp_dir_rad = torch.deg2rad(theta_body_cw)
        self.prev_wp_r_m = r_m
        self.prev_wp_valid.fill_(1.0)

        # Advance continuing (non-STOP) environments
        cont_mask = ~stop_act
        cont_idx = torch.nonzero(cont_mask, as_tuple=False).squeeze(-1)
        self._local_wavefront_step(cont_idx, goal_x[cont_idx], goal_y[cont_idx])
        self._advance_gimbal_and_rf(cont_idx, self.plan_dt)
        self._update_lidar_batch(cont_idx)
        self.step_cnt += 1

        # Post-step privileged state at x_{t+1}
        ix1 = torch.floor(self.x / RES128).long().clamp(0, G128 - 1)
        iy1 = torch.floor(self.y / RES128).long().clamp(0, G128 - 1)
        d_next = self.geod_dist[widx, ix1, iy1].float()
        ls_next = self.link_state[widx, ix1, iy1].float()
        self.ep_ever_reached |= (d_next <= 1.0)

        # Exact ICRA 2024 Eq. (2) 4-term Physics-Informed Reward Shaping (training-only!)
        c_rl = ((d_next - d_prev) / 0.25).clamp(-2.0, 2.0) + 0.01

        def _circ_err_sq(a_deg: torch.Tensor, b_deg: torch.Tensor) -> torch.Tensor:
            diff = torch.deg2rad(self._wrap_deg_t(a_deg - b_deg))
            return (diff / math.pi).pow(2)

        aoa_ok = (ls_prev <= 1.0) & torch.isfinite(aoa_t)
        c_aoa = torch.where(aoa_ok, _circ_err_sq(theta_world_cw, torch.nan_to_num(aoa_t, nan=0.0)), torch.zeros_like(c_rl))

        snr_ok = (ls_prev == 2.0) & snr_v & torch.isfinite(snr_t)
        c_snr = torch.where(snr_ok, _circ_err_sq(theta_world_cw, torch.nan_to_num(snr_t, nan=0.0)), torch.zeros_like(c_rl))

        c_ls = (ls_next - ls_prev).clamp_min(0.0)

        move_rew = -c_rl - self.lam_aoa * c_aoa - self.lam_snr * c_snr - self.lam_ls * c_ls

        # Terminal conditions & rewards
        stop_succ = stop_act & (d_prev <= 1.0)
        stop_false = stop_act & (d_prev > 1.0)
        timeout = (~stop_act) & (self.step_cnt >= self.max_steps)
        done = stop_act | timeout

        rew = torch.where(
            stop_act,
            torch.where(stop_succ, torch.full_like(move_rew, 10.0), torch.full_like(move_rew, -10.0)),
            torch.where(timeout, move_rew - 2.0, move_rew),
        )

        # Collect episode stats BEFORE auto-resetting done envs
        n_done = int(done.sum().item())
        info = {
            "n_done": n_done,
            "n_stop_succ": int(stop_succ.sum().item()),
            "n_stop_false": int(stop_false.sum().item()),
            "n_timeout": int(timeout.sum().item()),
            "n_ever_reach": int((done & self.ep_ever_reached).sum().item()),
            "mean_aoa_err": float(c_aoa[aoa_ok].mean().item()) if bool(aoa_ok.any()) else 0.0,
            "mean_ls_worse": float((c_ls > 0).float().mean().item()),
        }

        if n_done > 0:
            done_idx = torch.nonzero(done, as_tuple=False).squeeze(-1)
            self.reset_envs(done_idx)

        obs = self.get_observations()
        return obs, rew, done, info
