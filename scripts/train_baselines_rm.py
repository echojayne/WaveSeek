"""Train & Export Published Neural Radio-Map Baselines (RadioUNet-C, IPP-Net, TransPathNet).

Strict fairness protocol (Codex Section Q1):
  - Trained on the EXACT same 100-room / 532-world Sionna RT training set (`dataset_140rooms_dense_omni/train`)
    and validated on the EXACT same 12-room / 12-archetype validation set (`val`).
  - Uses ONLY observable 2D LiDAR occupancy (`geo_map` with 72% partial-LiDAR masking & D4 augmentation)
    + known HT5 antenna pattern base — ZERO privileged material maps or GT poses!
  - Stage 1 (1,500 steps): Dense 64x64 full-map pretraining across all free cells (~1,800 cells x 48 angles/map).
  - Stage 2 (1,800 steps): Exact RX-conditioned fine-tuning supervising exact `(rx -> tx_0..K)` observations
    (eliminates any reciprocity approximation error!) + heteroscedastic uncertainty & cross-TX ranking.
  - Stage 3: Validation-only uniform sigma calibration + static-shape opset-13 ONNX export & parity check!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.baselines_neural_rm import (
    GRID_G,
    NUM_AZ_BINS,
    build_neural_rm_model,
    build_radio_map_inputs,
)
from models.em_features import recompute_geo_clearance
from models.em_world_model import count_parameters
from models.omni_physics import assert_omni_dataset_manifest
from scripts.train_world_model import _apply_d4_transform
from scripts.train_world_model_v2 import simulate_partial_lidar_geo

DATA_DIR = ROOT / "data" / "dataset_140rooms_dense_omni"
CKPT_DIR = ROOT / "data" / "checkpoints" / "baselines"
DEPLOY_DIR = ROOT / "deployment" / "baselines"


def _apply_d4_map_48(
    gt_map: np.ndarray,   # [48, 64, 64] (0..23 RF-A, 24..47 RF-B)
    v_mask: np.ndarray,   # [64, 64]
    angles: np.ndarray,   # [24] original AZ_BINS_CW
    rot_k: int,
    flip_x: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact D4 equivariant transform of a [48, 64, 64] directional radio map!"""
    if rot_k == 0 and not flip_x:
        return gt_map, v_mask
    # Transform spatial axes (H=X, W=Y) matching `_apply_d4_transform`
    m = gt_map
    vm = v_mask
    if rot_k > 0:
        m = np.rot90(m, k=rot_k, axes=(1, 2))
        vm = np.rot90(vm, k=rot_k, axes=(0, 1))
    if flip_x:
        m = m[:, ::-1, :]
        vm = vm[::-1, :]

    # Transform azimuth bins: `_apply_d4_transform` maps angle_cw -> angle_cw - 90*rot_k, then if flip_x -> 180 - angle_cw
    # So the NEW bin index corresponding to OLD bin `j` is found by mapping `angles[j]`!
    new_angs = ((angles - 90.0 * rot_k + 180.0) % 360.0) - 180.0
    if flip_x:
        new_angs = ((180.0 - new_angs + 180.0) % 360.0) - 180.0
    # Index in AZ_BINS_CW (-180 + 15*idx)
    dst_idx = np.round(((new_angs + 180.0) % 360.0) / 15.0).astype(np.int32) % NUM_AZ_BINS
    out = np.empty_like(m)
    out[dst_idx] = m[:24]
    out[24 + dst_idx] = m[24:48]
    return np.ascontiguousarray(out), np.ascontiguousarray(vm)


def load_rooms_with_raster_maps(split: str, data_dir: Path = DATA_DIR) -> List[Dict]:
    """Load dense Omni rooms and bin dense <0.1m RX points onto exact 64x64 0.25m radio maps."""
    paths = sorted((data_dir / split).glob("room_*.npz"))
    assert len(paths) > 0, f"No rooms in {data_dir / split}"
    rooms: List[Dict] = []
    for p in paths:
        d = np.load(p, allow_pickle=False)
        extent = float(d["grid_extent_m"])
        geo = recompute_geo_clearance(d["geo_grid"].astype(np.float32), extent_m=extent)
        rx_xy = d["rx_xy"].astype(np.float32)
        tx_poses = d["tx_poses"].astype(np.float32)
        angles = d["sweep_angles_cw"].astype(np.float32)
        ga = d["gain_a_db"]  # [n_tx, n_pos, 24] float16
        gb = d["gain_b_db"]

        n_tx = len(tx_poses)
        res = extent / float(GRID_G)
        ix = np.clip(np.floor(rx_xy[:, 0] / res).astype(np.int32), 0, GRID_G - 1)
        iy = np.clip(np.floor(rx_xy[:, 1] / res).astype(np.int32), 0, GRID_G - 1)
        cell_id = ix * GRID_G + iy

        # Fast vectorized cell-mean rasterization of [n_tx, 48, 64, 64]
        counts = np.bincount(cell_id, minlength=GRID_G * GRID_G).astype(np.float32)
        valid_mask = (counts.reshape(GRID_G, GRID_G) > 0).astype(np.float32)
        inv_c = np.where(counts > 0, 1.0 / np.maximum(counts, 1.0), 0.0)

        gt_maps = np.zeros((n_tx, 48, GRID_G, GRID_G), dtype=np.float16)
        for ti in range(n_tx):
            ga_t = np.clip(ga[ti].astype(np.float32), -115.0, 0.0)  # [N, 24]
            gb_t = np.clip(gb[ti].astype(np.float32), -115.0, 0.0)
            for k in range(24):
                sa = np.bincount(cell_id, weights=ga_t[:, k], minlength=GRID_G * GRID_G) * inv_c
                sb = np.bincount(cell_id, weights=gb_t[:, k], minlength=GRID_G * GRID_G) * inv_c
                gt_maps[ti, k] = sa.reshape(GRID_G, GRID_G).astype(np.float16)
                gt_maps[ti, 24 + k] = sb.reshape(GRID_G, GRID_G).astype(np.float16)

        rooms.append({
            "room_id": int(d["room_id"]),
            "extent_m": extent,
            "geo_grid": geo,
            "rx_xy": rx_xy,
            "tx_poses": tx_poses,
            "angles": angles,
            "gain_a": ga,
            "gain_b": gb,
            "gt_maps": gt_maps,       # [n_tx, 48, 64, 64] float16
            "valid_mask": valid_mask, # [64, 64] float32
        })
    return rooms


class DenseRadioMapDataset(IterableDataset):
    """Stage 1: Full 64x64 dense radio-map training (`tx_anchor`) with D4 + 72% partial LiDAR."""

    def __init__(self, rooms: List[Dict], include_physics: bool, augment: bool = True, seed: int = 101, samples: int = 100_000):
        super().__init__()
        self.rooms = rooms
        self.include_physics = bool(include_physics)
        self.augment = bool(augment)
        self.base_seed = int(seed)
        self.samples = int(samples)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        n_w = info.num_workers if info is not None else 1
        seed = self.base_seed + wid * 10007 + (int(time.time_ns() % 1_000_000) if self.augment else 0)
        rng = np.random.default_rng(seed)
        cnt = self.samples if self.augment else int(math.ceil(self.samples / max(1, n_w)))

        for _ in range(cnt):
            rm = self.rooms[int(rng.integers(0, len(self.rooms)))]
            ti = int(rng.integers(0, len(rm["tx_poses"])))
            ext = rm["extent_m"]
            rot_k = int(rng.integers(0, 4)) if self.augment else 0
            flip_x = bool(rng.integers(0, 2)) if self.augment else False

            geo_t, rx_xy_t, tx_x, tx_y, _, _ = _apply_d4_transform(
                rm["geo_grid"], rm["rx_xy"][:1],
                float(rm["tx_poses"][ti, 0]), float(rm["tx_poses"][ti, 1]),
                rm["angles"], 0.0, ext, rot_k, flip_x,
            )
            gt_m, v_m = _apply_d4_map_48(
                rm["gt_maps"][ti].astype(np.float32), rm["valid_mask"], rm["angles"], rot_k, flip_x
            )

            if self.augment and rng.random() < 0.72:
                # Simulate realistic partial LiDAR trajectory inside room
                idx_s = rng.integers(0, len(rm["rx_xy"]), size=6)
                _, pts_t, _, _, _, _ = _apply_d4_transform(
                    rm["geo_grid"][:1], rm["rx_xy"][idx_s], tx_x, tx_y, rm["angles"][:1], 0.0, ext, rot_k, flip_x
                )
                geo_in = simulate_partial_lidar_geo(geo_t, pts_t, extent_m=ext, rng=rng)
            else:
                geo_in = geo_t

            x_in, ht5_base = build_radio_map_inputs(
                geo_in, (tx_x, tx_y), extent_m=ext, frequency_hz=3.0e9,
                include_physics_prior=self.include_physics, mode="tx_anchor",
            )
            yield {
                "x_in": x_in.astype(np.float32),
                "ht5_base": ht5_base.astype(np.float32),
                "gt_map": gt_m.astype(np.float32),
                "valid_mask": v_m.astype(np.float32),
            }


class RXQueryRadioMapDataset(IterableDataset):
    """Stage 2: Exact RX-conditioned fine-tuning supervising exact `(rx -> tx_0..K)` observations."""

    def __init__(self, rooms: List[Dict], include_physics: bool, augment: bool = True, seed: int = 202, samples: int = 100_000):
        super().__init__()
        self.rooms = rooms
        self.include_physics = bool(include_physics)
        self.augment = bool(augment)
        self.base_seed = int(seed)
        self.samples = int(samples)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        n_w = info.num_workers if info is not None else 1
        seed = self.base_seed + wid * 10007 + (int(time.time_ns() % 1_000_000) if self.augment else 0)
        rng = np.random.default_rng(seed)
        cnt = self.samples if self.augment else int(math.ceil(self.samples / max(1, n_w)))

        for _ in range(cnt):
            rm = self.rooms[int(rng.integers(0, len(self.rooms)))]
            ext = rm["extent_m"]
            n_tx = len(rm["tx_poses"])
            pi = int(rng.integers(0, len(rm["rx_xy"])))
            rot_k = int(rng.integers(0, 4)) if self.augment else 0
            flip_x = bool(rng.integers(0, 2)) if self.augment else False

            # Pick exactly 4 TX slots (works cleanly for both 4-TX and 6-TX rooms!)
            tx_idxs = rng.choice(n_tx, size=4, replace=(n_tx < 4))
            pts_in = np.vstack([rm["rx_xy"][pi : pi + 1], rm["tx_poses"][tx_idxs, :2]])  # [5, 2]
            geo_t, pts_t, _, _, angles_t, _ = _apply_d4_transform(
                rm["geo_grid"], pts_in, 0.0, 0.0, rm["angles"], 0.0, ext, rot_k, flip_x
            )
            rx_xy = (float(pts_t[0, 0]), float(pts_t[0, 1]))
            tx_xy_4 = pts_t[1:5].astype(np.float32)  # [4, 2]

            if self.augment and rng.random() < 0.72:
                idx_s = rng.integers(0, len(rm["rx_xy"]), size=5)
                _, trail_t, _, _, _, _ = _apply_d4_transform(
                    rm["geo_grid"][:1], rm["rx_xy"][idx_s], 0.0, 0.0, rm["angles"][:1], 0.0, ext, rot_k, flip_x
                )
                geo_in = simulate_partial_lidar_geo(geo_t, np.vstack([pts_t[0:1], trail_t]), extent_m=ext, rng=rng)
            else:
                geo_in = geo_t

            # Permute 24 azimuth bins to match D4-transformed world azimuths!
            dst_idx = np.round(((angles_t + 180.0) % 360.0) / 15.0).astype(np.int32) % NUM_AZ_BINS
            obs_48 = np.zeros((4, 48), dtype=np.float32)
            for slot, ti in enumerate(tx_idxs):
                obs_48[slot, dst_idx] = np.clip(rm["gain_a"][ti, pi].astype(np.float32), -115.0, 0.0)
                obs_48[slot, 24 + dst_idx] = np.clip(rm["gain_b"][ti, pi].astype(np.float32), -115.0, 0.0)

            x_in, ht5_base = build_radio_map_inputs(
                geo_in, rx_xy, extent_m=ext, frequency_hz=3.0e9,
                include_physics_prior=self.include_physics, mode="rx_anchor",
            )
            yield {
                "x_in": x_in.astype(np.float32),
                "ht5_base": ht5_base.astype(np.float32),
                "tx_xy_4": tx_xy_4,
                "obs_48": obs_48,
                "extent": np.float32(ext),
            }


def _bilinear_sample_torch(feat: torch.Tensor, xy: torch.Tensor, extent_m: float = 16.0) -> torch.Tensor:
    """Bilinear sample `feat [B, C, 64, 64]` at `xy [B, K, 2]` -> `[B, K, C]`."""
    # Grid convention: index 0 -> X, index 1 -> Y. In F.grid_sample (N, C, H, W), H is axis 0 (X) and W is axis 1 (Y)!
    # So grid[..., 0] indexes W (Y), grid[..., 1] indexes H (X)!
    gx = (xy[..., 0] / extent_m) * 2.0 - 1.0
    gy = (xy[..., 1] / extent_m) * 2.0 - 1.0
    grid = torch.stack([gy, gx], dim=-1).unsqueeze(2)  # [B, K, 1, 2]
    samp = F.grid_sample(feat, grid, mode="bilinear", padding_mode="border", align_corners=False)  # [B, C, K, 1]
    return samp.squeeze(-1).transpose(1, 2)  # [B, K, C]


def _student_t_nll_elem(err: torch.Tensor, sig: torch.Tensor, nu: float = 5.0) -> torch.Tensor:
    return torch.log(sig.clamp(min=1.0)) + 0.5 * (nu + 1.0) * torch.log1p((err * err) / (nu * sig * sig + 1e-6))


class _ONNXWrapper(nn.Module):
    """Static-shape ONNX wrapper outputting `[1, 50, 64, 64]` = concat(res_stage2 [48], log_sig [2])."""

    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, r2, lsig = self.core(x)
        return torch.cat([r2, lsig], dim=1)


def evaluate_baseline_val(
    model: nn.Module,
    val_rooms: List[Dict],
    include_physics: bool,
    device: torch.device,
    sigma_scale: float = 1.0,
) -> Dict[str, float]:
    model.eval()
    # 1. Dense radio-map RMSE & Centered-RMSE on all 12 Val rooms (deterministic)
    ds_dense = DenseRadioMapDataset(val_rooms, include_physics=include_physics, augment=False, seed=777, samples=60)
    ds_rx = RXQueryRadioMapDataset(val_rooms, include_physics=include_physics, augment=False, seed=888, samples=180)
    ld_dense = DataLoader(ds_dense, batch_size=12, num_workers=0)
    ld_rx = DataLoader(ds_rx, batch_size=18, num_workers=0)

    dense_se, dense_cse, dense_cnt = 0.0, 0.0, 0
    with torch.no_grad():
        for b in ld_dense:
            x = b["x_in"].to(device)
            base = b["ht5_base"].to(device)
            gt = b["gt_map"].to(device)
            vm = b["valid_mask"].to(device)[:, None, :, :]  # [B, 1, 64, 64]
            _, r2, _ = model(x)
            pred = base + r2
            diff = (pred - gt) * vm
            dense_se += float((diff * diff).sum().item())
            # Centered per-map offset-invariant RMSE (exact match for unknown-P0 shift invariance!)
            n_v = vm.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
            mean_d = diff.sum(dim=(2, 3), keepdim=True) / n_v
            cdiff = (pred - gt - mean_d) * vm
            dense_cse += float((cdiff * cdiff).sum().item())
            dense_cnt += int(vm.sum().item() * 48)

    rx_mae, rx_nll, rx_cov90 = [], [], []
    with torch.no_grad():
        for b in ld_rx:
            x = b["x_in"].to(device)
            base = b["ht5_base"].to(device)
            tx_xy = b["tx_xy_4"].to(device)
            obs = b["obs_48"].to(device)  # [B, 4, 48]
            _, r2, lsig = model(x)
            pred_map = base + r2
            sig_map = torch.exp(lsig) * float(sigma_scale)
            pred_4 = _bilinear_sample_torch(pred_map, tx_xy, 16.0)  # [B, 4, 48]
            sig_4 = _bilinear_sample_torch(sig_map, tx_xy, 16.0)    # [B, 4, 2]
            sig_48 = torch.cat([sig_4[:, :, 0:1].expand(-1, -1, 24), sig_4[:, :, 1:2].expand(-1, -1, 24)], dim=-1)
            # Centered per-channel residual across 24 angles
            for ch0, ch1 in ((0, 24), (24, 48)):
                e = obs[:, :, ch0:ch1] - pred_4[:, :, ch0:ch1]
                ec = e - e.mean(dim=-1, keepdim=True)
                sg = sig_48[:, :, ch0:ch1].clamp(min=1.5)
                rx_mae.append(float(ec.abs().mean().item()))
                rx_nll.append(float(_student_t_nll_elem(ec, sg, nu=5.0).mean().item()))
                rx_cov90.append(float((ec.abs() <= 2.015 * sg).float().mean().item()))

    return {
        "dense_rmse_db": round(math.sqrt(dense_se / max(1, dense_cnt)), 3),
        "dense_crmse_db": round(math.sqrt(dense_cse / max(1, dense_cnt)), 3),
        "rx_cmae_db": round(float(np.mean(rx_mae)), 3),
        "rx_nll": round(float(np.mean(rx_nll)), 3),
        "rx_cov90": round(float(np.mean(rx_cov90)), 3),
    }


def train_one_baseline(arch_name: str, args) -> Dict:
    include_physics = arch_name != "RadioUNet-C"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_manifest, ds_hash = assert_omni_dataset_manifest(DATA_DIR)

    print(f"\n================ Training {arch_name} (include_physics={include_physics}) ================", flush=True)
    train_rooms = load_rooms_with_raster_maps("train", DATA_DIR)
    val_rooms = load_rooms_with_raster_maps("val", DATA_DIR)
    test_rooms = load_rooms_with_raster_maps("test", DATA_DIR)

    model = build_neural_rm_model(arch_name).to(device)
    n_params = count_parameters(model)
    print(f"  {arch_name}: params={n_params:,} (~{n_params*2/1e6:.2f} MB FP16)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    tot_steps = args.steps_s1 + args.steps_s2
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot_steps, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    t0 = time.perf_counter()
    # Stage 1: Dense 64x64 full-map pretraining
    ds1 = DenseRadioMapDataset(train_rooms, include_physics=include_physics, augment=True, seed=1001, samples=args.steps_s1 * args.batch_s1 + 256)
    ld1 = DataLoader(ds1, batch_size=args.batch_s1, num_workers=args.workers, prefetch_factor=2, persistent_workers=True, pin_memory=True)
    for step, b in enumerate(ld1, start=1):
        if step > args.steps_s1:
            break
        model.train()
        x = b["x_in"].to(device, non_blocking=True)
        base = b["ht5_base"].to(device, non_blocking=True)
        gt = b["gt_map"].to(device, non_blocking=True)
        vm = b["valid_mask"].to(device, non_blocking=True)[:, None, :, :]

        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            r1, r2, lsig = model(x)
            p1, p2 = base + r1, base + r2
            sig = torch.exp(lsig)
            sig48 = torch.cat([sig[:, 0:1].expand(-1, 24, -1, -1), sig[:, 1:2].expand(-1, 24, -1, -1)], dim=1)
            denom = vm.sum().clamp(min=1.0) * 48.0
            l_h2 = (F.huber_loss(p2, gt, delta=4.0, reduction="none") * vm).sum() / denom
            l_nll = (_student_t_nll_elem(p2 - gt, sig48, nu=5.0) * vm).sum() / denom
            l_h1 = (F.huber_loss(p1, gt, delta=4.0, reduction="none") * vm).sum() / denom
            loss = 1.0 * l_h2 + 0.5 * l_nll + (0.35 * l_h1 if arch_name != "IPP-Net" else 0.0)

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        scaler.step(opt)
        scaler.update()
        sched.step()

        if step % 300 == 0 or step == args.steps_s1:
            vm_res = evaluate_baseline_val(model, val_rooms, include_physics, device)
            print(f"  [S1 {arch_name}] {step:4d}/{args.steps_s1} ({time.perf_counter()-t0:5.1f}s) | tr={loss.item():.3f} | VAL: RMSE={vm_res['dense_rmse_db']:.2f}dB cRMSE={vm_res['dense_crmse_db']:.2f}dB RX-cMAE={vm_res['rx_cmae_db']:.2f}dB NLL={vm_res['rx_nll']:.3f}", flush=True)

    # Stage 2: Exact RX-conditioned fine-tuning (eliminates reciprocity gap + optimizes inverse localization!)
    best_nll = 1e9
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ds2 = RXQueryRadioMapDataset(train_rooms, include_physics=include_physics, augment=True, seed=2002, samples=args.steps_s2 * args.batch_s2 + 256)
    ld2 = DataLoader(ds2, batch_size=args.batch_s2, num_workers=args.workers, prefetch_factor=2, persistent_workers=True, pin_memory=True)
    for step, b in enumerate(ld2, start=1):
        if step > args.steps_s2:
            break
        model.train()
        x = b["x_in"].to(device, non_blocking=True)
        base = b["ht5_base"].to(device, non_blocking=True)
        tx_xy = b["tx_xy_4"].to(device, non_blocking=True)
        obs = b["obs_48"].to(device, non_blocking=True)  # [B, 4, 48]

        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            r1, r2, lsig = model(x)
            p2 = base + r2
            sig = torch.exp(lsig)
            pred_4 = _bilinear_sample_torch(p2, tx_xy, 16.0)  # [B, 4, 48]
            sig_4 = _bilinear_sample_torch(sig, tx_xy, 16.0)  # [B, 4, 2]
            sig_48 = torch.cat([sig_4[:, :, 0:1].expand(-1, -1, 24), sig_4[:, :, 1:2].expand(-1, -1, 24)], dim=-1)

            # Generative Huber + Student-t NLL on absolute & channel-centered residuals
            l_gen = F.huber_loss(pred_4, obs, delta=4.0)
            ea = obs[:, :, :24] - pred_4[:, :, :24]
            eb = obs[:, :, 24:] - pred_4[:, :, 24:]
            eac = ea - ea.mean(dim=-1, keepdim=True)
            ebc = eb - eb.mean(dim=-1, keepdim=True)
            l_nll = 0.5 * (
                _student_t_nll_elem(eac, sig_48[:, :, :24], nu=5.0).mean()
                + _student_t_nll_elem(ebc, sig_48[:, :, 24:], nu=5.0).mean()
            )
            # 4x4 cross-TX shift-invariant contrastive ranking loss (gives neural baselines strong inverse discrimination!)
            # obs[:, i, :24] vs pred_4[:, j, :24] -> [B, 4, 4, 24]
            diff_a = obs[:, :, None, :24] - pred_4[:, None, :, :24]
            diff_a = diff_a - diff_a.mean(dim=-1, keepdim=True)
            sg_a = sig_48[:, None, :, :24].clamp(min=2.0)
            ll_mat = -0.5 * (6.0 * torch.log1p((diff_a * diff_a) / (5.0 * sg_a * sg_a))).mean(dim=-1)  # [B, 4, 4]
            tgt = torch.arange(4, device=device).unsqueeze(0).expand(obs.shape[0], -1)
            l_cross = F.cross_entropy(ll_mat.reshape(-1, 4) * 4.0, tgt.reshape(-1))
            loss = 0.6 * l_gen + 1.0 * l_nll + 0.35 * l_cross

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        scaler.step(opt)
        scaler.update()
        sched.step()

        if step % 300 == 0 or step == args.steps_s2:
            vm_res = evaluate_baseline_val(model, val_rooms, include_physics, device)
            print(f"  [S2 {arch_name}] {step:4d}/{args.steps_s2} ({time.perf_counter()-t0:5.1f}s) | tr={loss.item():.3f} | VAL: RMSE={vm_res['dense_rmse_db']:.2f}dB cRMSE={vm_res['dense_crmse_db']:.2f}dB RX-cMAE={vm_res['rx_cmae_db']:.2f}dB NLL={vm_res['rx_nll']:.3f} Cov90={vm_res['rx_cov90']*100:.1f}%", flush=True)
            if vm_res["rx_nll"] < best_nll:
                best_nll = vm_res["rx_nll"]
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Stage 3: Restore best Val checkpoint & select Val-optimal uniform sigma scale
    model.load_state_dict(best_sd)
    best_sc, best_val_cal = 1.0, evaluate_baseline_val(model, val_rooms, include_physics, device, sigma_scale=1.0)
    for sc in (0.80, 0.90, 1.00, 1.10, 1.25):
        vc = evaluate_baseline_val(model, val_rooms, include_physics, device, sigma_scale=sc)
        if vc["rx_nll"] < best_val_cal["rx_nll"]:
            best_sc, best_val_cal = sc, vc

    test_res = evaluate_baseline_val(model, test_rooms, include_physics, device, sigma_scale=best_sc)
    print(f"  [FINAL {arch_name}] scale={best_sc:.2f} | VAL={best_val_cal} | UNSEEN TEST28={test_res}", flush=True)

    # Save PyTorch checkpoint & export static opset-13 ONNX
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
    slug = arch_name.lower().replace("-", "_")
    ckpt_p = CKPT_DIR / f"{slug}.pt"
    torch.save({
        "arch": arch_name,
        "state_dict": best_sd,
        "include_physics_prior": include_physics,
        "sigma_scale": best_sc,
        "dataset_hash": ds_hash,
        "val_metrics": best_val_cal,
        "test_metrics": test_res,
    }, ckpt_p)

    wrap = _ONNXWrapper(model.eval().cpu()).eval()
    in_ch = 12 if include_physics else 8
    dummy = torch.randn(1, in_ch, GRID_G, GRID_G)
    onnx_p = DEPLOY_DIR / f"{slug}.onnx"
    torch.onnx.export(
        wrap, (dummy,), str(onnx_p),
        input_names=["rm_input"], output_names=["rm_output"],
        opset_version=13, do_constant_folding=True, dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(onnx_p)))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(onnx_p), opts, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        t_out = wrap(dummy).numpy()
    o_out = sess.run(None, {"rm_input": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(t_out - o_out)))
    t_lat = time.perf_counter()
    for _ in range(30):
        sess.run(None, {"rm_input": dummy.numpy()})
    cpu_ms = round((time.perf_counter() - t_lat) / 30.0 * 1e3, 2)

    manifest = {
        "arch": arch_name,
        "slug": slug,
        "include_physics_prior": include_physics,
        "in_channels": in_ch,
        "params": n_params,
        "fp16_mb": round(n_params * 2 / 1e6, 2),
        "onnx_kb": round(onnx_p.stat().st_size / 1024.0, 1),
        "onnx_max_diff": max_diff,
        "cpu_ms_per_map": cpu_ms,
        "sigma_scale": best_sc,
        "dataset_hash": ds_hash,
        "val_metrics": best_val_cal,
        "test_metrics": test_res,
    }
    (DEPLOY_DIR / f"{slug}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  Exported {onnx_p.name}: {n_params:,} params ({manifest['fp16_mb']} MB FP16), diff={max_diff:.2e}, CPU={cpu_ms} ms/map", flush=True)
    return manifest


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arches", nargs="+", default=["RadioUNet-C", "IPP-Net", "TransPathNet"])
    p.add_argument("--steps-s1", type=int, default=1200)
    p.add_argument("--steps-s2", type=int, default=1500)
    p.add_argument("--batch-s1", type=int, default=16)
    p.add_argument("--batch-s2", type=int, default=24)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()

    summary = {}
    for arch in args.arches:
        summary[arch] = train_one_baseline(arch, args)
    (DEPLOY_DIR / "baselines_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nALL NEURAL RADIO-MAP BASELINES TRAINED & EXPORTED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
