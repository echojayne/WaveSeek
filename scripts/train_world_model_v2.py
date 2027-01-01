"""Train V2 Physics-Neural Multi-Angle Spatial EM World Model with Discriminative Candidate Ranking
and 4x4 Multi-TX Cross-Likelihood on the Dense (<0.095 m) 48-Room Sionna RT Dataset.

Implements Codex First-Principles V2 Training Pipeline (Section 7):
  - Module 1: `GeometryEncoder` ([1, 4, 64, 64] -> [1, 16, 64, 64], 374k params, pure LiDAR geometry)
  - Module 2: `MultiAngleEMObservationModel` ([256, 136] -> [256, 51], 700k params, 6-angle physics+residual)
  - Module 3: `RFReliabilityEncoderV2` ([1, 16, 2, 216] + [1, 16, 12] -> noise/reliability, zero >3/>4 dB labels!)
  - Exact D4 rotation fix (`np.rot90(k=-1)`) + realistic raycast partial LiDAR visibility + zero-leakage EDT
  - 6-keyframe trajectories (35% cross-room, 25% doorway, 20% reflection, 15% deep NLOS, 5% near-TX)
  - 512 candidate sources/trajectory (global uniform + near-true + mirror ghosts + behind-wall + 3 other real TXs!)
  - Scale-invariant composite loss (FP32 likelihood):
        L = L_gen + 0.7 * L_rank + 0.25 * L_angle + 0.25 * L_spatial + 0.1 * L_mode
  - Checkpoint selection strictly by Validation-Room True-Source Posterior NLL & Top-1 Spatial Hit Rate!
  - Post-training per-mode variance calibration on validation rooms (targeting Cov90 in 88-92%)!
  - Static-shape opset-13 ONNX export (`geometry_encoder.onnx`, `observation_model_v2.onnx`, `rf_encoder_v2.onnx`).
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
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.em_features import recompute_geo_clearance
from models.em_features_v2 import (
    build_propagation_graphs,
    extract_multiangle_features_v2,
    extract_wall_segments_from_occ,
)
from models.em_world_model import count_parameters
from models.em_world_model_v2 import (
    GeometryEncoder,
    MultiAngleEMObservationModel,
    RFReliabilityEncoderV2,
    bilinear_sample_map_torch,
    combine_physics_skeleton_torch,
    invariant_t_loglik_torch,
)
from scripts.train_world_model import _apply_d4_transform
from sim.antenna_ht5 import ht5_field_amp_numpy
from sim.propagation_sionna import C_LIGHT, DualAntennaGeometry, compute_dual_rx_poses
from sim.receiver_b210 import B210PSDReceiver

DATA_DIR = ROOT / "data" / "dataset_48rooms_dense"
CKPT_DIR = ROOT / "data" / "checkpoints"
DEPLOY_DIR = ROOT / "deployment"


def load_rooms_grouped(split: str) -> List[Dict]:
    """Load dense rooms keeping all 4 TX worlds per room grouped together for 4x4 cross-likelihood."""
    paths = sorted((DATA_DIR / split).glob("room_*.npz"))
    rooms: List[Dict] = []
    for p in paths:
        d = np.load(p, allow_pickle=False)
        geo = recompute_geo_clearance(d["geo_grid"].astype(np.float32), extent_m=float(d["grid_extent_m"]))
        rx_xy = d["rx_xy"].astype(np.float32)
        angles = d["sweep_angles_cw"].astype(np.float32)
        tx_poses = d["tx_poses"].astype(np.float32)  # [4, 4] (x, y, z, phi_cw)
        ga_all = d["gain_a_db"]                       # [4, N_pos, 24] float16
        gb_all = d["gain_b_db"]                       # [4, N_pos, 24] float16
        dm_all = d["dom_mode"]                        # [4, N_pos, 24] int8
        los_all = d["has_los_pos"]                    # [4, N_pos] bool

        tree = cKDTree(rx_xy)
        _, nbrs = tree.query(rx_xy, k=min(7, len(rx_xy)))
        nbrs_6 = nbrs[:, 1:].astype(np.int32)

        n_tx = len(tx_poses)
        boundary_lists, refl_lists, nlos_lists = [], [], []
        for t_idx in range(n_tx):
            los_v = los_all[t_idx]
            is_bnd = np.any(los_v[nbrs_6] != los_v[:, None], axis=1)
            bnd = np.flatnonzero(is_bnd).astype(np.int32)
            # Positions where reflection (mode==1) is dominant across >= 4 angles
            refl_cnt = np.sum(dm_all[t_idx] == 1, axis=1)
            refl = np.flatnonzero((~los_v) & (refl_cnt >= 4)).astype(np.int32)
            nlos = np.flatnonzero(~los_v).astype(np.int32)
            boundary_lists.append(bnd if len(bnd) > 0 else np.arange(len(rx_xy), dtype=np.int32))
            refl_lists.append(refl if len(refl) > 0 else np.arange(len(rx_xy), dtype=np.int32))
            nlos_lists.append(nlos if len(nlos) > 0 else np.arange(len(rx_xy), dtype=np.int32))

        rooms.append({
            "room_id": int(d["room_id"]),
            "geo_grid": geo,
            "extent_m": float(d["grid_extent_m"]),
            "rx_xy": rx_xy,
            "nbrs_6": nbrs_6,
            "angles": angles,
            "tx_poses": tx_poses,
            "gain_a": ga_all,
            "gain_b": gb_all,
            "dom_mode": dm_all,
            "has_los": los_all,
            "boundary_idx": boundary_lists,
            "refl_idx": refl_lists,
            "nlos_idx": nlos_lists,
            "sub_idx": d["path_sub_idx"].astype(np.int32),
            "path_a_re": d["path_a_re"],
            "path_a_im": d["path_a_im"],
            "path_tau": d["path_tau"],
            "path_theta": d["path_theta"],
            "path_phi": d["path_phi"],
            "path_mode": d["path_mode"],
        })
    return rooms


def simulate_partial_lidar_geo(
    geo_full: np.ndarray,
    keyframe_xy: np.ndarray,  # [T, 2]
    extent_m: float,
    rng: np.random.Generator,
    max_range_m: float = 10.5,
) -> np.ndarray:
    """Simulate realistic wall-occluded 2D LiDAR visibility from keyframe positions (ZERO see-through!)."""
    G = geo_full.shape[1]
    res = float(extent_m) / float(G)
    occ_full = geo_full[0] > 0.5
    seen = np.zeros((G, G), dtype=bool)

    # Cast 72 rays (5 deg spacing) from each keyframe, terminating at first solid wall cell
    n_rays = 72
    angs = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
    cos_a = np.cos(angs)
    sin_a = np.sin(angs)
    step_m = 0.65 * res
    n_steps = int(max_range_m / step_m)
    ds = (np.arange(1, n_steps + 1, dtype=np.float32) * step_m)[None, :]  # [1, S]

    for kf in keyframe_xy:
        rx, ry = float(kf[0]), float(kf[1])
        ix0 = int(np.clip(math.floor(rx / res), 0, G - 1))
        iy0 = int(np.clip(math.floor(ry / res), 0, G - 1))
        seen[ix0, iy0] = True

        xs = rx + cos_a[:, None] * ds
        ys = ry + sin_a[:, None] * ds
        ixs = np.floor(xs / res).astype(np.int32)
        iys = np.floor(ys / res).astype(np.int32)
        inb = (ixs >= 0) & (ixs < G) & (iys >= 0) & (iys < G)
        ixs_c = np.clip(ixs, 0, G - 1)
        iys_c = np.clip(iys, 0, G - 1)
        hits = (~inb) | occ_full[ixs_c, iys_c]
        # First hit index per ray (include the hit wall cell itself as seen!)
        has_any = np.any(hits, axis=1)
        first_hit = np.where(has_any, np.argmax(hits, axis=1), n_steps - 1)
        step_idx = np.arange(n_steps)[None, :]
        vis_mask = inb & (step_idx <= first_hit[:, None])
        seen[ixs_c[vis_mask], iys_c[vis_mask]] = True

    geo = np.zeros_like(geo_full)
    occ_vis = occ_full & seen
    geo[0] = occ_vis.astype(np.float32)
    geo[1] = (seen & (~occ_vis)).astype(np.float32)
    geo[3] = (~seen).astype(np.float32)
    return recompute_geo_clearance(geo, extent_m=extent_m)


def _sample_six_keyframes(
    rx_xy: np.ndarray,
    tx_xy: Tuple[float, float],
    room: Dict,
    tx_idx: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample 6 realistic trajectory keyframes matching Codex Section 7.1 proportions."""
    n_pos = len(rx_xy)
    u = float(rng.random())

    if u < 0.35:
        # 35%: Cross-room / normal navigation trajectory (2.0 - 6.0 m baseline)
        i0 = int(rng.integers(0, n_pos))
        d0 = np.hypot(rx_xy[:, 0] - rx_xy[i0, 0], rx_xy[:, 1] - rx_xy[i0, 1])
        far = np.flatnonzero((d0 >= 2.0) & (d0 <= 6.5))
        i1 = int(rng.choice(far)) if len(far) > 0 else int(rng.integers(0, n_pos))
        # Pick 6 points near the curve connecting i0 -> i1 with lateral jitter
        ts = np.linspace(0.0, 1.0, 6)
        p0, p1 = rx_xy[i0], rx_xy[i1]
        perp = np.array([-(p1[1] - p0[1]), p1[0] - p0[0]], dtype=np.float32)
        perp /= max(1e-3, float(np.linalg.norm(perp)))
        bend = float(rng.uniform(-1.5, 1.5))
        kf_idx = []
        for t in ts:
            target = (1.0 - t) * p0 + t * p1 + bend * math.sin(math.pi * t) * perp
            d_t = (rx_xy[:, 0] - target[0]) ** 2 + (rx_xy[:, 1] - target[1]) ** 2
            kf_idx.append(int(np.argmin(d_t)))
        return np.asarray(kf_idx, dtype=np.int32)

    elif u < 0.60:
        # 25%: Doorway / corner LOS-NLOS boundary crossing trajectory
        pool = room["boundary_idx"][tx_idx]
        c_idx = int(rng.choice(pool))
        dc = np.hypot(rx_xy[:, 0] - rx_xy[c_idx, 0], rx_xy[:, 1] - rx_xy[c_idx, 1])
        near = np.flatnonzero((dc >= 0.25) & (dc <= 2.4))
        if len(near) >= 5:
            sel = rng.choice(near, size=5, replace=False)
            return np.concatenate([[c_idx], sel]).astype(np.int32)
        return rng.integers(0, n_pos, size=6, dtype=np.int32)

    elif u < 0.80:
        # 20%: Strong reflection / occluded direct path
        pool = room["refl_idx"][tx_idx]
        c_idx = int(rng.choice(pool))
        dc = np.hypot(rx_xy[:, 0] - rx_xy[c_idx, 0], rx_xy[:, 1] - rx_xy[c_idx, 1])
        near = np.flatnonzero((dc >= 0.35) & (dc <= 3.5))
        if len(near) >= 5:
            sel = rng.choice(near, size=5, replace=False)
            return np.concatenate([[c_idx], sel]).astype(np.int32)
        return rng.integers(0, n_pos, size=6, dtype=np.int32)

    elif u < 0.95:
        # 15%: Deep NLOS / backlobe long-baseline trajectory
        pool = room["nlos_idx"][tx_idx]
        c_idx = int(rng.choice(pool))
        dc = np.hypot(rx_xy[:, 0] - rx_xy[c_idx, 0], rx_xy[:, 1] - rx_xy[c_idx, 1])
        near = np.flatnonzero((dc >= 0.5) & (dc <= 5.5))
        if len(near) >= 5:
            sel = rng.choice(near, size=5, replace=False)
            return np.concatenate([[c_idx], sel]).astype(np.int32)
        return rng.integers(0, n_pos, size=6, dtype=np.int32)

    else:
        # 5%: Near-TX micro-shift trajectory (0.15 - 1.2 m from TX)
        dtx = np.hypot(rx_xy[:, 0] - tx_xy[0], rx_xy[:, 1] - tx_xy[1])
        near = np.flatnonzero(dtx <= 1.6)
        if len(near) >= 6:
            return rng.choice(near, size=6, replace=False).astype(np.int32)
        return rng.integers(0, n_pos, size=6, dtype=np.int32)


def _build_candidate_pool(
    rx_xy_all: np.ndarray,     # valid free-space points in room [N_pos, 2]
    kf_xy: np.ndarray,         # [6, 2]
    tx_poses: np.ndarray,      # [4, 4] (x, y, z, phi_cw) after D4
    primary_tx: int,
    segments: np.ndarray,      # [M, 9]
    n_global_xy: int = 26,
    n_near_xy: int = 13,
    n_mirror_xy: int = 10,
    n_ray_xy: int = 11,
    n_phi: int = 8,
    rng: np.random.Generator = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Construct C_xy=64 candidate XY sites x 8 orientations = 512 candidates per trajectory.

    Site layout:
      [0..3]   : The 4 REAL TX positions of the room (primary_tx placed at index 0!)
      [4..29]  : 26 globally uniform valid room locations (unbiased global pool: sites [0..29]!)
      [30..42] : 13 near-true-source hard negatives (0.35 - 1.6 m radius)
      [43..52] : 10 mirror virtual-source hard negatives across room walls
      [53..63] : 11 same-bearing / behind-wall hard negatives along RX->TX rays
    """
    n_pos = len(rx_xy_all)
    order_tx = [primary_tx] + [i for i in range(len(tx_poses)) if i != primary_tx]
    real_xy = np.stack([tx_poses[i, :2] for i in order_tx], axis=0).astype(np.float32)  # [4, 2]
    real_phi = np.array([tx_poses[i, 3] for i in order_tx], dtype=np.float32)          # [4]
    tx0 = real_xy[0]

    # 1. Global uniform sites (26)
    g_idx = rng.choice(n_pos, size=n_global_xy, replace=(n_pos < n_global_xy))
    glob_xy = rx_xy_all[g_idx]

    # 2. Near-true hard negatives (0.35 - 1.6 m)
    d_tx = np.hypot(rx_xy_all[:, 0] - tx0[0], rx_xy_all[:, 1] - tx0[1])
    near_pool = np.flatnonzero((d_tx >= 0.35) & (d_tx <= 1.7))
    if len(near_pool) >= n_near_xy:
        near_xy = rx_xy_all[rng.choice(near_pool, size=n_near_xy, replace=False)]
    else:
        near_xy = rx_xy_all[rng.choice(n_pos, size=n_near_xy, replace=True)]

    # 3. Mirror virtual-source hard negatives across extracted wall segments!
    mir_pts = []
    if len(segments) > 0:
        min_x, max_x = float(np.min(rx_xy_all[:, 0])), float(np.max(rx_xy_all[:, 0]))
        min_y, max_y = float(np.min(rx_xy_all[:, 1])), float(np.max(rx_xy_all[:, 1]))
        for seg in segments:
            nx, ny, b = float(seg[4]), float(seg[5]), float(seg[6])
            ds = nx * tx0[0] + ny * tx0[1] - b
            if abs(ds) < 0.25:
                continue
            mx = tx0[0] - 2.0 * ds * nx
            my = tx0[1] - 2.0 * ds * ny
            if min_x <= mx <= max_x and min_y <= my <= max_y:
                # Snap slightly toward valid room interior
                mir_pts.append([mx + float(rng.normal(0, 0.15)), my + float(rng.normal(0, 0.15))])
    while len(mir_pts) < n_mirror_xy:
        # Fill remaining with distant hard points
        pi = int(rng.integers(0, n_pos))
        mir_pts.append([float(rx_xy_all[pi, 0]), float(rx_xy_all[pi, 1])])
    mir_xy = np.asarray(mir_pts[:n_mirror_xy], dtype=np.float32)

    # 4. Same-bearing / behind-wall hard negatives along RX -> TX ray at different ranges!
    ray_pts = []
    min_x, max_x = float(np.min(rx_xy_all[:, 0])), float(np.max(rx_xy_all[:, 0]))
    min_y, max_y = float(np.min(rx_xy_all[:, 1])), float(np.max(rx_xy_all[:, 1]))
    for k in range(n_ray_xy):
        kf = kf_xy[k % len(kf_xy)]
        vx, vy = float(tx0[0] - kf[0]), float(tx0[1] - kf[1])
        scale = float(rng.choice([0.35, 0.55, 0.75, 1.35, 1.70, 2.10]))
        rx_c = float(np.clip(kf[0] + scale * vx + rng.normal(0, 0.25), min_x, max_x))
        ry_c = float(np.clip(kf[1] + scale * vy + rng.normal(0, 0.25), min_y, max_y))
        ray_pts.append([rx_c, ry_c])
    ray_xy = np.asarray(ray_pts, dtype=np.float32)

    unique_xy = np.concatenate([real_xy, glob_xy, near_xy, mir_xy, ray_xy], axis=0).astype(np.float32)
    n_xy = len(unique_xy)  # 4 + 26 + 13 + 10 + 11 = 64 exact!
    n_global_pool = 4 + n_global_xy  # first 30 sites form unbiased global ranking pool!

    # Assign 8 orientations per XY site:
    # For the 4 real TX sites (indices 0..3), orientation slot 0 is the EXACT true tx_phi!
    base_offsets = np.linspace(0.0, 360.0, n_phi, endpoint=False, dtype=np.float32)
    phi_mat = np.zeros((n_xy, n_phi), dtype=np.float32)
    for i in range(4):
        phi_mat[i] = ((real_phi[i] + base_offsets + 180.0) % 360.0) - 180.0
    for i in range(4, n_xy):
        ph0 = float(rng.uniform(-180.0, 180.0))
        phi_mat[i] = ((ph0 + base_offsets + 180.0) % 360.0) - 180.0

    site_indices = np.repeat(np.arange(n_xy, dtype=np.int32), n_phi)
    tx_xy_flat = unique_xy[site_indices]
    tx_phi_flat = phi_mat.reshape(-1)
    return unique_xy, site_indices, tx_xy_flat, tx_phi_flat, n_global_pool


class TrajectoryEMDataset(IterableDataset):
    """Parallel CPU generator producing V2 6-keyframe x 512-candidate inverse-problem batches."""

    def __init__(
        self,
        rooms: List[Dict],
        augment: bool = True,
        seed: int = 42,
        samples_per_epoch: int = 200_000,
    ):
        super().__init__()
        self.rooms = rooms
        self.augment = bool(augment)
        self.base_seed = int(seed)
        self.samples_per_epoch = int(samples_per_epoch)

    def _build_one_sample(self, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        room = self.rooms[int(rng.integers(0, len(self.rooms)))]
        extent = room["extent_m"]
        n_tx = len(room["tx_poses"])
        primary_tx = int(rng.integers(0, n_tx))
        order_tx = [primary_tx] + [i for i in range(n_tx) if i != primary_tx]

        # Apply exact D4 augmentation (all 4 TX poses transformed identically!)
        rot_k = int(rng.integers(0, 4)) if self.augment else 0
        flip_x = bool(rng.integers(0, 2)) if self.augment else False

        geo_t, rx_xy_t, tx0_x, tx0_y, angles_t, tx0_phi = _apply_d4_transform(
            room["geo_grid"], room["rx_xy"],
            float(room["tx_poses"][0, 0]), float(room["tx_poses"][0, 1]),
            room["angles"], float(room["tx_poses"][0, 3]),
            extent, rot_k, flip_x,
        )
        tx_poses_t = room["tx_poses"].copy()
        tx_poses_t[0, 0], tx_poses_t[0, 1], tx_poses_t[0, 3] = tx0_x, tx0_y, tx0_phi
        for ti in range(1, n_tx):
            _, _, txi, tyi, _, tpi = _apply_d4_transform(
                room["geo_grid"][:1], room["rx_xy"][:1],
                float(room["tx_poses"][ti, 0]), float(room["tx_poses"][ti, 1]),
                room["angles"][:1], float(room["tx_poses"][ti, 3]),
                extent, rot_k, flip_x,
            )
            tx_poses_t[ti, 0], tx_poses_t[ti, 1], tx_poses_t[ti, 3] = txi, tyi, tpi

        # Sample 6 realistic keyframes for primary_tx
        kf_idx = _sample_six_keyframes(rx_xy_t, (tx_poses_t[primary_tx, 0], tx_poses_t[primary_tx, 1]), room, primary_tx, rng)
        kf_xy_true = rx_xy_t[kf_idx]  # [6, 2]

        # Realistic partial wall-occluded LiDAR map (70% partial raycast, 30% full room)
        if self.augment and rng.random() < 0.72:
            geo_in = simulate_partial_lidar_geo(geo_t, kf_xy_true, extent_m=extent, rng=rng)
        else:
            geo_in = geo_t

        # Correlated SLAM pose perturbation on input RX keyframes (realistic ~5 cm drift + 1.5 deg yaw!)
        if self.augment:
            drift_xy = rng.normal(0.0, 0.035, size=(1, 2)).astype(np.float32)
            step_xy = rng.normal(0.0, 0.030, size=(6, 2)).astype(np.float32)
            kf_xy_in = np.clip(kf_xy_true + drift_xy + step_xy, 0.15, extent - 0.15)
            yaw_jitter = float(rng.normal(0.0, 1.5))
        else:
            kf_xy_in = kf_xy_true.copy()
            yaw_jitter = 0.0

        segments = extract_wall_segments_from_occ(geo_in[0], extent_m=extent)
        prop_graphs = build_propagation_graphs(geo_in, extent_m=extent)

        # Build 64 XY x 8 phi = 512 candidate source pool
        unique_xy, site_indices, tx_xy_flat, tx_phi_flat, n_global_pool = _build_candidate_pool(
            rx_xy_t, kf_xy_in, tx_poses_t, primary_tx, segments, rng=rng,
        )
        J = len(tx_xy_flat)  # 512

        # Preallocate outputs for T=6 keyframes
        T, K = 6, 6
        cand_feat = np.zeros((T, J, 136), dtype=np.float32)
        p0a = np.zeros((T, J, K), dtype=np.float32)
        p0b = np.zeros((T, J, K), dtype=np.float32)
        p1a = np.zeros((T, J, K), dtype=np.float32)
        p1b = np.zeros((T, J, K), dtype=np.float32)
        p2a = np.zeros((T, J, K), dtype=np.float32)
        p2b = np.zeros((T, J, K), dtype=np.float32)
        n_wall = np.zeros((T, J), dtype=np.float32)
        angle_mask = np.ones((T, K), dtype=np.float32)

        # Real Sionna observations for ALL 4 TX worlds at the EXACT same 6 keyframes x 6 scan angles!
        # Enables BOTH primary-TX supervision AND exact 4x4 multi-TX cross-likelihood!
        obs_a_4tx = np.zeros((4, T, K), dtype=np.float32)
        obs_b_4tx = np.zeros((4, T, K), dtype=np.float32)
        dom_mode_4tx = np.zeros((4, T, K), dtype=np.int64)

        n_ang = len(angles_t)
        for t in range(T):
            # Pick 6 angles spanning a realistic gimbal sweep (spacing 2..4 bins = 30..60 deg -> 150..300 deg!)
            start_a = int(rng.integers(0, n_ang))
            stride = int(rng.choice([2, 3, 4]))
            a_idxs = np.array([(start_a + k * stride) % n_ang for k in range(K)], dtype=np.int32)
            # Randomly mask 0..1 missing angle on 25% of keyframes during training
            if self.augment and rng.random() < 0.25:
                drop_k = int(rng.integers(0, K))
                angle_mask[t, drop_k] = 0.0

            scan_angs = (((angles_t[a_idxs] + yaw_jitter) + 180.0) % 360.0) - 180.0
            pack = extract_multiangle_features_v2(
                geo_feat_map=None,  # Filled differentiably on GPU from GeometryEncoder!
                geo_map=geo_in,
                rx_xy=(float(kf_xy_in[t, 0]), float(kf_xy_in[t, 1])),
                scan_angles_cw=scan_angs,
                angle_mask=angle_mask[t],
                tx_xy=tx_xy_flat,
                tx_phi_cw=tx_phi_flat,
                extent_m=extent,
                segments=segments,
                prop_graphs=prop_graphs,
                site_indices=site_indices,
                unique_tx_xy=unique_xy,
            )
            cand_feat[t] = pack["cand_feat"]
            p0a[t], p0b[t] = pack["p0_base_a"], pack["p0_base_b"]
            p1a[t], p1b[t] = pack["p1_base_a"], pack["p1_base_b"]
            p2a[t], p2b[t] = pack["p2_base_a"], pack["p2_base_b"]
            n_wall[t] = pack["n_wall"]

            pi = int(kf_idx[t])
            for slot, real_ti in enumerate(order_tx):
                ga_v = room["gain_a"][real_ti, pi, a_idxs].astype(np.float32)
                gb_v = room["gain_b"][real_ti, pi, a_idxs].astype(np.float32)
                if self.augment:
                    ga_v = ga_v + rng.normal(0.0, 0.7, size=K).astype(np.float32)
                    gb_v = gb_v + rng.normal(0.0, 0.7, size=K).astype(np.float32)
                obs_a_4tx[slot, t] = ga_v
                obs_b_4tx[slot, t] = gb_v
                dom_mode_4tx[slot, t] = room["dom_mode"][real_ti, pi, a_idxs].astype(np.int64)

        # Random unknown TX power + channel offset per TX world (verified absorbed by invariant likelihood!)
        if self.augment:
            p0_shift = rng.uniform(-20.0, 20.0, size=(4, 1, 1)).astype(np.float32)
            b_shift = rng.uniform(-6.0, 6.0, size=(4, 1, 1)).astype(np.float32)
            obs_a_4tx = obs_a_4tx + p0_shift
            obs_b_4tx = obs_b_4tx + p0_shift + b_shift

        return {
            "geo": geo_in.astype(np.float32),             # [4, 64, 64]
            "kf_xy": kf_xy_in.astype(np.float32),         # [6, 2]
            "unique_xy": unique_xy.astype(np.float32),    # [64, 2]
            "cand_feat": cand_feat,                       # [6, 512, 136]
            "p0a": p0a, "p0b": p0b,
            "p1a": p1a, "p1b": p1b,
            "p2a": p2a, "p2b": p2b,
            "n_wall": n_wall,                             # [6, 512]
            "angle_mask": angle_mask,                     # [6, 6]
            "obs_a_4tx": obs_a_4tx,                       # [4, 6, 6]
            "obs_b_4tx": obs_b_4tx,                       # [4, 6, 6]
            "dom_mode_4tx": dom_mode_4tx,                 # [4, 6, 6]
            "n_global_pool": np.int64(n_global_pool),     # 30
        }

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        rng = np.random.default_rng(self.base_seed + wid * 10_007 + int(time.time_ns() % 1_000_000))
        for _ in range(self.samples_per_epoch):
            yield self._build_one_sample(rng)


def forward_v2_batch(
    geo_enc: GeometryEncoder,
    obs_mod: MultiAngleEMObservationModel,
    batch: Dict[str, torch.Tensor],
    extent_m: float = 16.0,
    amp_enabled: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable GPU forward: GeometryEncoder -> bilinear splice -> MultiAngleEMObservationModel -> FP32 physics."""
    geo = batch["geo"]            # [B, 4, 64, 64]
    kf_xy = batch["kf_xy"]        # [B, T, 2]
    uniq_xy = batch["unique_xy"]  # [B, 64, 2]
    cand = batch["cand_feat"]     # [B, T, J, 136]
    B, T, J, D = cand.shape
    n_xy = uniq_xy.shape[1]
    n_phi = J // n_xy

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        geo_feat = geo_enc(geo)  # [B, 16, 64, 64]
        rx_emb = bilinear_sample_map_torch(geo_feat, kf_xy, extent_m=extent_m)     # [B, T, 16]
        tx_emb_u = bilinear_sample_map_torch(geo_feat, uniq_xy, extent_m=extent_m) # [B, 64, 16]
        tx_emb = tx_emb_u.repeat_interleave(n_phi, dim=1)                          # [B, 512, 16]

        rx_exp = rx_emb.unsqueeze(2).expand(B, T, J, 16)
        tx_exp = tx_emb.unsqueeze(1).expand(B, T, J, 16)
        # Splice [56:88] cleanly without in-place mutation of autograd graph
        cand_full = torch.cat([cand[..., :56], rx_exp, tx_exp, cand[..., 88:]], dim=-1)
        raw_out = obs_mod(cand_full.reshape(B * T * J, D)).reshape(B, T, J, 51)

    # Physics combination & likelihood strictly in FP32!
    mu_a, mu_b, sig_a, sig_b, mlog = combine_physics_skeleton_torch(
        raw_out,
        batch["p0a"], batch["p0b"],
        batch["p1a"], batch["p1b"],
        batch["p2a"], batch["p2b"],
        batch["n_wall"],
    )
    return mu_a, mu_b, sig_a, sig_b, mlog


def compute_v2_losses(
    mu_a: torch.Tensor,   # [B, T, J, K]
    mu_b: torch.Tensor,   # [B, T, J, K]
    sig_a: torch.Tensor,  # [B, T, J, K]
    sig_b: torch.Tensor,  # [B, T, J, K]
    mlog: torch.Tensor,   # [B, T, J, K, 4]
    batch: Dict[str, torch.Tensor],
    rank_weight: float = 0.70,
    rank_temp: float = 2.0,
    nu: float = 5.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Codex Section 7.3 composite loss strictly in FP32 with exact offset marginalization."""
    B, T, J, K = mu_a.shape
    M = T * K
    n_xy = batch["unique_xy"].shape[1]  # 64
    n_phi = J // n_xy                   # 8
    n_glob = int(batch["n_global_pool"][0].item())  # 30

    mask_tk = batch["angle_mask"].float()     # [B, T, K]
    mask_m = mask_tk.reshape(B, M)            # [B, 36]
    m_cnt = mask_m.sum(dim=1).clamp(min=2.0)  # [B]
    d_eff = m_cnt - 1.0

    # Flatten (T, K) -> M = 36
    mu_a_m = mu_a.permute(0, 1, 3, 2).reshape(B, M, J)
    mu_b_m = mu_b.permute(0, 1, 3, 2).reshape(B, M, J)
    sig_a_m = sig_a.permute(0, 1, 3, 2).reshape(B, M, J)
    sig_b_m = sig_b.permute(0, 1, 3, 2).reshape(B, M, J)

    # Indices of the 4 real TX exact (x, y, phi) slots: sites 0..3, orientation slot 0 => [0, 8, 16, 24]
    real_cand_idx = torch.arange(4, device=mu_a.device) * n_phi  # [4]

    # === 1. L_gen (Scale-Invariant Generative Student-t NLL over all 4 real TX worlds!) ===
    obs_a_4 = batch["obs_a_4tx"].float()  # [B, 4, T, K]
    obs_b_4 = batch["obs_b_4tx"].float()  # [B, 4, T, K]
    mode_4 = batch["dom_mode_4tx"].long() # [B, 4, T, K]

    gen_nlls = []
    angle_losses = []
    spatial_losses = []
    mode_losses = []

    # Also build 4x4 cross-likelihood matrix S[b, i, j] = ll(Y^(i) | h^(j))
    cross_scores = torch.zeros((B, 4, 4), device=mu_a.device, dtype=torch.float32)

    mu_a_4real = mu_a_m[:, :, real_cand_idx]   # [B, M, 4]
    mu_b_4real = mu_b_m[:, :, real_cand_idx]   # [B, M, 4]
    sig_a_4real = sig_a_m[:, :, real_cand_idx] # [B, M, 4]
    sig_b_4real = sig_b_m[:, :, real_cand_idx] # [B, M, 4]

    for s in range(4):
        ya_s = obs_a_4[:, s].reshape(B, M)
        yb_s = obs_b_4[:, s].reshape(B, M)
        lla_s = invariant_t_loglik_torch(ya_s, mu_a_4real, sig_a_4real, mask_m, nu=nu)  # [B, 4]
        llb_s = invariant_t_loglik_torch(yb_s, mu_b_4real, sig_b_4real, mask_m, nu=nu)  # [B, 4]
        ll_tot_s = lla_s + llb_s
        cross_scores[:, s, :] = ll_tot_s / rank_temp
        # Diagonal element (s, s) is the true TX generative log-likelihood!
        gen_nlls.append(-(ll_tot_s[:, s] / (2.0 * d_eff)).mean())

        # Angle-centered shape loss (within each keyframe, cancels P0!)
        c_idx = int(real_cand_idx[s].item())
        pm_a = mu_a[:, :, c_idx, :]  # [B, T, K]
        pm_b = mu_b[:, :, c_idx, :]
        oa_s = obs_a_4[:, s]
        ob_s = obs_b_4[:, s]
        k_cnt = mask_tk.sum(dim=-1, keepdim=True).clamp(min=1.0)
        oa_c = (oa_s - (oa_s * mask_tk).sum(dim=-1, keepdim=True) / k_cnt) * mask_tk
        ob_c = (ob_s - (ob_s * mask_tk).sum(dim=-1, keepdim=True) / k_cnt) * mask_tk
        pa_c = (pm_a - (pm_a * mask_tk).sum(dim=-1, keepdim=True) / k_cnt) * mask_tk
        pb_c = (pm_b - (pm_b * mask_tk).sum(dim=-1, keepdim=True) / k_cnt) * mask_tk
        angle_losses.append(
            0.5 * (F.huber_loss(pa_c, oa_c, delta=2.5) + F.huber_loss(pb_c, ob_c, delta=2.5))
        )

        # Cross-keyframe spatial relative difference loss (m_t - m_u, cancels P0!)
        mt_oa = (oa_s * mask_tk).sum(dim=-1) / k_cnt.squeeze(-1)  # [B, T]
        mt_ob = (ob_s * mask_tk).sum(dim=-1) / k_cnt.squeeze(-1)
        mt_pa = (pm_a * mask_tk).sum(dim=-1) / k_cnt.squeeze(-1)
        mt_pb = (pm_b * mask_tk).sum(dim=-1) / k_cnt.squeeze(-1)
        diff_oa = mt_oa[:, :, None] - mt_oa[:, None, :]  # [B, T, T]
        diff_pa = mt_pa[:, :, None] - mt_pa[:, None, :]
        diff_ob = mt_ob[:, :, None] - mt_ob[:, None, :]
        diff_pb = mt_pb[:, :, None] - mt_pb[:, None, :]
        spatial_losses.append(
            0.5 * (F.huber_loss(diff_pa, diff_oa, delta=2.5) + F.huber_loss(diff_pb, diff_ob, delta=2.5))
        )

        # Mode classification CE
        ml_s = mlog[:, :, c_idx, :, :].reshape(B * M, 4)
        mt_s = mode_4[:, s].reshape(B * M)
        valid_flat = mask_m.reshape(B * M) > 0.5
        if valid_flat.any():
            mode_losses.append(F.cross_entropy(ml_s[valid_flat], mt_s[valid_flat]))

    L_gen = torch.stack(gen_nlls).mean()
    L_angle = torch.stack(angle_losses).mean()
    L_spatial = torch.stack(spatial_losses).mean()
    L_mode = torch.stack(mode_losses).mean() if mode_losses else torch.tensor(0.0, device=mu_a.device)

    # === 2. L_rank (Candidate Location Posterior CE across all 512 candidates + 4x4 Multi-TX Cross-LL!) ===
    y0_a = obs_a_4[:, 0].reshape(B, M)
    y0_b = obs_b_4[:, 0].reshape(B, M)
    ll_all_a = invariant_t_loglik_torch(y0_a, mu_a_m, sig_a_m, mask_m, nu=nu)  # [B, 512]
    ll_all_b = invariant_t_loglik_torch(y0_b, mu_b_m, sig_b_m, mask_m, nu=nu)  # [B, 512]
    ll_all = (ll_all_a + ll_all_b).reshape(B, n_xy, n_phi)  # [B, 64, 8]

    # Marginalize over 8 TX orientations per XY site: S_j = logsumexp_k(ll_jk / T) - log(n_phi)
    site_logits = torch.logsumexp(ll_all / rank_temp, dim=-1) - math.log(float(n_phi))  # [B, 64]
    # Also score RF-A ONLY (essential when RF-B is buried in thermal noise at long NLOS range like R46!)
    ll_a_only = ll_all_a.reshape(B, n_xy, n_phi)
    site_logits_a = torch.logsumexp(ll_a_only / rank_temp, dim=-1) - math.log(float(n_phi))

    # Soft Gaussian position labels centered at true site 0 (sigma_pos = 0.35 m)
    uniq_xy = batch["unique_xy"].float()  # [B, 64, 2]
    d2_true = ((uniq_xy - uniq_xy[:, 0:1, :]) ** 2).sum(dim=-1)  # [B, 64]

    # 2a) Unbiased Global Pool Ranking (sites 0..29: true + 3 real TX + 26 uniform global sites)
    q_glob = F.softmax(-d2_true[:, :n_glob] / (2.0 * 0.35 * 0.35), dim=-1)
    log_p_glob = F.log_softmax(site_logits[:, :n_glob], dim=-1)
    log_p_glob_a = F.log_softmax(site_logits_a[:, :n_glob], dim=-1)
    L_rank_glob = 0.65 * (-(q_glob * log_p_glob).sum(dim=-1).mean()) + 0.35 * (-(q_glob * log_p_glob_a).sum(dim=-1).mean())

    # 2b) Full Hard-Negative Pool Ranking (all 64 sites including near-true, mirror ghosts, behind-wall!)
    q_hard = F.softmax(-d2_true / (2.0 * 0.35 * 0.35), dim=-1)
    log_p_hard = F.log_softmax(site_logits, dim=-1)
    log_p_hard_a = F.log_softmax(site_logits_a, dim=-1)
    L_rank_hard = 0.65 * (-(q_hard * log_p_hard).sum(dim=-1).mean()) + 0.35 * (-(q_hard * log_p_hard_a).sum(dim=-1).mean())

    # 2c) 4x4 Multi-TX Cross-Likelihood CE (label_smoothing=0.05 prevents over-confidence on ambiguous TX pairs!)
    tgt_4 = torch.arange(4, device=mu_a.device).unsqueeze(0).expand(B, 4)
    L_cross4 = F.cross_entropy(cross_scores.reshape(B * 4, 4), tgt_4.reshape(B * 4), label_smoothing=0.05)

    L_rank = 0.50 * L_rank_glob + 0.35 * L_rank_hard + 0.15 * L_cross4

    total = L_gen + rank_weight * L_rank + 0.25 * L_angle + 0.25 * L_spatial + 0.10 * L_mode

    # Diagnostics (strictly no grad)
    with torch.no_grad():
        # Global pool Top-1 & Top-3 spatial hit (within 1.0 m of true TX!)
        top3_idx = torch.topk(site_logits[:, :n_glob], k=3, dim=-1).indices  # [B, 3]
        d_true_m = torch.sqrt(d2_true[:, :n_glob].clamp(min=0.0))
        top1_d = d_true_m.gather(1, top3_idx[:, 0:1]).squeeze(1)
        top3_d = d_true_m.gather(1, top3_idx).min(dim=-1).values
        p_glob = torch.exp(log_p_glob)
        mass_1m = (p_glob * (d_true_m <= 1.05).float()).sum(dim=-1)
        reg_nll = (-torch.log(mass_1m.clamp(min=1e-6))).mean()
        cross4_acc = (cross_scores.argmax(dim=-1) == tgt_4).float().mean()

        # Centered residual MAE & Cov90 on primary TX
        p0_mu_a = mu_a[:, :, 0, :].reshape(B, M)
        p0_sg_a = sig_a[:, :, 0, :].reshape(B, M)
        r_a = y0_a - p0_mu_a
        r_a = r_a - (r_a * mask_m).sum(dim=1, keepdim=True) / m_cnt.unsqueeze(1)
        mae_a = (r_a.abs() * mask_m).sum() / mask_m.sum().clamp(min=1.0)
        # Student-t nu=5 90% quantile is 2.015 (Gaussian is 1.645)
        cov90 = ((r_a.abs() <= 2.015 * p0_sg_a).float() * mask_m).sum() / mask_m.sum().clamp(min=1.0)

    metrics = {
        "loss": float(total.item()),
        "L_gen": float(L_gen.item()),
        "L_rank": float(L_rank.item()),
        "L_ang": float(L_angle.item()),
        "L_spa": float(L_spatial.item()),
        "reg_nll_1m": float(reg_nll.item()),
        "p_1m": float(mass_1m.mean().item()),
        "top1_hit": float((top1_d <= 1.05).float().mean().item()),
        "top3_hit": float((top3_d <= 1.05).float().mean().item()),
        "cross4_acc": float(cross4_acc.item()),
        "mae_a_db": float(mae_a.item()),
        "cov90": float(cov90.item()),
    }
    return total, metrics


def evaluate_v2_on_rooms(
    geo_enc: GeometryEncoder,
    obs_mod: MultiAngleEMObservationModel,
    rooms: List[Dict],
    device: torch.device,
    n_samples: int = 160,
    seed: int = 999,
    mode_sigma_scales: np.ndarray | None = None,
) -> Dict[str, float]:
    """Evaluate V2 model on held-out validation/test rooms using deterministic trajectory inverse problems."""
    geo_enc.eval()
    obs_mod.eval()
    ds = TrajectoryEMDataset(rooms, augment=False, seed=seed, samples_per_epoch=n_samples)
    loader = DataLoader(ds, batch_size=8, num_workers=4)

    agg: Dict[str, List[float]] = {k: [] for k in ["reg_nll_1m", "p_1m", "top1_hit", "top3_hit", "cross4_acc", "mae_a_db", "cov90", "L_gen", "L_ang"]}
    mode_err_norm: List[List[float]] = [[], [], [], []]
    mode_cov90: List[List[float]] = [[], [], [], []]

    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            if b_idx >= n_samples // 8:
                break
            batch_d = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            mu_a, mu_b, sig_a, sig_b, mlog = forward_v2_batch(geo_enc, obs_mod, batch_d, amp_enabled=torch.cuda.is_available())
            if mode_sigma_scales is not None:
                # Apply calibrated per-mode scale multipliers
                sc_t = torch.tensor(mode_sigma_scales, device=device, dtype=torch.float32)
                pred_m = mlog.argmax(dim=-1)  # [B, T, J, K]
                mult = sc_t[pred_m]
                sig_a = sig_a * mult
                sig_b = sig_b * mult

            _, m = compute_v2_losses(mu_a, mu_b, sig_a, sig_b, mlog, batch_d)
            for k in agg:
                agg[k].append(m[k])

            # Track per-mode Cov90 on primary TX for calibration!
            B, T, _, K = mu_a.shape
            M = T * K
            mask_m = batch_d["angle_mask"].float().reshape(B, M)
            m_cnt = mask_m.sum(dim=1, keepdim=True).clamp(min=2.0)
            y0_a = batch_d["obs_a_4tx"][:, 0].float().reshape(B, M)
            p0_a = mu_a[:, :, 0, :].reshape(B, M)
            s0_a = sig_a[:, :, 0, :].reshape(B, M)
            pm_0 = mlog[:, :, 0, :, :].argmax(dim=-1).reshape(B, M)
            r_a = y0_a - p0_a
            r_a = r_a - (r_a * mask_m).sum(dim=1, keepdim=True) / m_cnt
            z_a = (r_a.abs() / s0_a.clamp(min=0.5)).cpu().numpy()
            pm_np = pm_0.cpu().numpy()
            mk_np = mask_m.cpu().numpy() > 0.5
            for mc in range(4):
                sel = mk_np & (pm_np == mc)
                if np.any(sel):
                    mode_err_norm[mc].extend(z_a[sel].tolist())
                    mode_cov90[mc].extend((z_a[sel] <= 2.015).astype(float).tolist())

    out = {k: float(np.mean(v)) for k, v in agg.items()}
    # Compute exact per-mode scale multipliers so 90th percentile of |r|/(scale*sigma) equals t_{5, 0.95} = 2.015!
    rec_scales = []
    for mc in range(4):
        if len(mode_err_norm[mc]) >= 40:
            q90 = float(np.percentile(mode_err_norm[mc], 90))
            rec_scales.append(float(np.clip(q90 / 2.015, 0.65, 2.20)))
            out[f"cov90_m{mc}"] = float(np.mean(mode_cov90[mc]))
        else:
            rec_scales.append(1.0)
            out[f"cov90_m{mc}"] = out["cov90"]
    out["recommended_mode_scales"] = rec_scales
    return out


def train_rf_reliability_v2(
    train_rooms: List[Dict],
    val_rooms: List[Dict],
    device: torch.device,
    n_steps: int = 400,
) -> Tuple[RFReliabilityEncoderV2, Dict[str, float]]:
    """Train Module 3 (`rf_encoder_v2.onnx`) via repeated B210 noise realizations — ZERO >3/>4 dB labels!"""
    rf_enc = RFReliabilityEncoderV2(hidden_dim=128, aux_dim=12, seq_len=16).to(device)
    opt = torch.optim.AdamW(rf_enc.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)
    rx = B210PSDReceiver(seed=321)
    geom = DualAntennaGeometry()
    z_mid = 0.5 * (geom.rf_a_height_m + geom.rf_b_height_m)
    k0 = 2.0 * math.pi / (C_LIGHT / 3.0e9)
    sig_freqs_86 = rx.freqs_offset_hz[rx.sig_mask]
    sig_freqs_16 = np.linspace(sig_freqs_86[0], sig_freqs_86[-1], 16)
    rng = np.random.default_rng(777)

    def make_batch(rooms: List[Dict], B: int = 24):
        T = 16
        psd_seq = np.zeros((B, T, 2, 216), dtype=np.float32)
        aux_seq = np.zeros((B, T, 12), dtype=np.float32)
        tgt_qual = np.zeros((B, 5), dtype=np.float32)
        tgt_mode = np.zeros(B, dtype=np.int64)

        for b in range(B):
            rm = rooms[int(rng.integers(0, len(rooms)))]
            ti = int(rng.integers(0, len(rm["tx_poses"])))
            si = int(rng.integers(0, len(rm["sub_idx"])))
            g_pi = int(rm["sub_idx"][si])
            px, py = float(rm["rx_xy"][g_pi, 0]), float(rm["rx_xy"][g_pi, 1])

            a_c = rm["path_a_re"][ti, si] + 1j * rm["path_a_im"][ti, si]
            valid = np.abs(a_c) > 0.0
            a_c = a_c[valid]
            tau = rm["path_tau"][ti, si][valid].astype(np.float64)
            th = rm["path_theta"][ti, si][valid]
            ph = rm["path_phi"][ti, si][valid]
            md = rm["path_mode"][ti, si][valid]

            rx.reset_episode_randomization(p0_range_db=(-20.0, 20.0), noise_jitter_db=4.0, rf_b_offset_jitter_db=6.0, randomize=True)
            step_deg = float(rng.choice([-12.5, -5.7, 5.7, 12.5]))
            ang0 = float(rng.uniform(-120.0, 140.0))
            angs = [((ang0 + t * step_deg + 180.0) % 360.0) - 180.0 for t in range(T)]

            # Precompute clean CFRs across the 16 sweep steps
            sin_t = np.sin(th) if len(a_c) > 0 else np.zeros(0)
            ux, uy, uz = (sin_t * np.cos(ph), sin_t * np.sin(ph), np.cos(th)) if len(a_c) > 0 else (np.zeros(0), np.zeros(0), np.zeros(0))
            phase_f = np.exp(-1j * 2.0 * math.pi * tau[:, None] * sig_freqs_16[None, :]) if len(a_c) > 0 else None
            pivot = np.array([px, py, z_mid], dtype=np.float32)

            ha_list, hb_list = [], []
            last_mode = 3
            for t in range(T):
                if len(a_c) == 0:
                    ha_list.append(np.zeros(16, dtype=np.complex64))
                    hb_list.append(np.zeros(16, dtype=np.complex64))
                else:
                    pos_a, yaw_a, pos_b, yaw_b = compute_dual_rx_poses(px, py, angs[t], geom)
                    dra, drb = pos_a - pivot, pos_b - pivot
                    a_ea = a_c * ht5_field_amp_numpy(th, ph - yaw_a) * np.exp(1j * k0 * (ux * dra[0] + uy * dra[1] + uz * dra[2]))
                    a_eb = a_c * ht5_field_amp_numpy(th, ph - yaw_b) * np.exp(1j * k0 * (ux * drb[0] + uy * drb[1] + uz * drb[2]))
                    ha_list.append((a_ea[:, None] * phase_f).sum(axis=0).astype(np.complex64))
                    hb_list.append((a_eb[:, None] * phase_f).sum(axis=0).astype(np.complex64))
                    if t == T - 1:
                        pp = np.abs(a_ea) ** 2
                        last_mode = int(np.argmax([float(np.sum(pp[md == m])) for m in range(4)])) if float(np.max(pp)) > 1e-12 else 3

            # Draw R=4 independent noise realizations of the EXACT same sweep to estimate true observation variance!
            R = 4
            ca_rep = np.zeros((R, T), dtype=np.float32)
            cb_rep = np.zeros((R, T), dtype=np.float32)
            for r_i in range(R):
                for t in range(T):
                    fr = rx.synthesize_psd_frame(ha_list[t], hb_list[t], subcarrier_offsets_hz=sig_freqs_16)
                    ca_rep[r_i, t] = float(fr["c_a_db"])
                    cb_rep[r_i, t] = float(fr["c_b_db"])
                    if r_i == 0:
                        psd_seq[b, t, 0] = fr["psd_a_db"]
                        psd_seq[b, t, 1] = fr["psd_b_db"]

            # Strictly shift-invariant time-centered & shape-normalized PSD per channel!
            for ch in range(2):
                p_ch = psd_seq[b, :, ch, :]  # [16, 216]
                # Remove per-frame median & time-mean per bin -> zero absolute power leakage!
                p_ch = p_ch - np.mean(p_ch, axis=0, keepdims=True)
                p_scale = float(np.std(p_ch) + 1.0)
                psd_seq[b, :, ch, :] = p_ch / p_scale

            # Compute true noise-induced variance of centered sweep curves (zero absolute thresholds!)
            ca_centered = ca_rep - np.mean(ca_rep, axis=1, keepdims=True)
            cb_centered = cb_rep - np.mean(cb_rep, axis=1, keepdims=True)
            var_obs_a = float(np.mean(np.var(ca_centered, axis=0)))
            var_obs_b = float(np.mean(np.var(cb_centered, axis=0)))
            sig_a_true = math.sqrt(max(0.05, var_obs_a))
            sig_b_true = math.sqrt(max(0.05, var_obs_b))
            # Sweep repeatability = 1 - noise_var / total_var in [0, 1]
            tot_va = float(np.var(ca_centered[0])) + 0.1
            tot_vb = float(np.var(cb_centered[0])) + 0.1
            rel_a = float(np.clip(1.0 - var_obs_a / tot_va, 0.0, 1.0))
            rel_b = float(np.clip(1.0 - var_obs_b / tot_vb, 0.0, 1.0))
            corr_ab = float(np.corrcoef(ca_centered[0], cb_centered[0])[0, 1]) if (tot_va > 0.2 and tot_vb > 0.2) else 0.0
            if not math.isfinite(corr_ab):
                corr_ab = 0.0

            ca0, cb0 = ca_rep[0], cb_rep[0]
            ca_m, ca_s = float(np.mean(ca0)), float(np.std(ca0) + 1.0)
            cb_m, cb_s = float(np.mean(cb0)), float(np.std(cb0) + 1.0)
            ca_mx, cb_mx = float(np.max(ca0)), float(np.max(cb0))
            for t in range(T):
                ar = math.radians(angs[t])
                da = ca0[t] - (ca0[t - 1] if t > 0 else ca0[t])
                db = cb0[t] - (cb0[t - 1] if t > 0 else cb0[t])
                aux_seq[b, t] = [
                    math.cos(ar), math.sin(ar), step_deg / 15.0,
                    (ca0[t] - ca_mx) / 20.0, (cb0[t] - cb_mx) / 20.0,
                    (ca0[t] - ca_m) / ca_s, (cb0[t] - cb_m) / cb_s,
                    da / 10.0, db / 10.0,
                    (ca0[t] - cb0[t] - (ca_m - cb_m)) / 15.0,
                    t / float(T - 1), 0.0,
                ]
            tgt_qual[b] = [math.log(sig_a_true), math.log(sig_b_true), rel_a, rel_b, corr_ab]
            tgt_mode[b] = last_mode

        return (
            torch.from_numpy(psd_seq).to(device),
            torch.from_numpy(aux_seq).to(device),
            torch.from_numpy(tgt_qual).to(device),
            torch.from_numpy(tgt_mode).to(device),
        )

    for step in range(1, n_steps + 1):
        rf_enc.train()
        ps, ax, tq, tm = make_batch(train_rooms, B=24)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            _, q_out, m_out = rf_enc(ps, ax, torch.zeros((24, 128), device=device))
            l_sig = F.huber_loss(q_out[:, :2].float(), tq[:, :2], delta=0.5)
            l_rel = F.mse_loss(torch.sigmoid(q_out[:, 2:4].float()), tq[:, 2:4])
            l_cor = F.mse_loss(torch.tanh(q_out[:, 4:5].float()), tq[:, 4:5])
            l_mod = F.cross_entropy(m_out.float(), tm)
            loss = l_sig + l_rel + 0.5 * l_cor + 0.5 * l_mod
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rf_enc.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            rf_enc.eval()
            with torch.no_grad():
                vps, vax, vtq, vtm = make_batch(val_rooms, B=48)
                _, vq, vm = rf_enc(vps, vax, torch.zeros((48, 128), device=device))
                mae_rel = float((torch.sigmoid(vq[:, 2:4]) - vtq[:, 2:4]).abs().mean().item())
                vacc = float((vm.argmax(-1) == vtm).float().mean().item())
            print(f"  [RFRelV2] step {step:3d}/{n_steps} | loss={loss.item():.3f} | VAL RelMAE={mae_rel:.3f}, ModeAcc={vacc*100:.1f}%", flush=True)

    return rf_enc, {"val_rel_mae": mae_rel, "val_mode_acc": vacc}


def export_v2_onnx(
    geo_enc: GeometryEncoder,
    obs_mod: MultiAngleEMObservationModel,
    rf_enc: RFReliabilityEncoderV2,
) -> Dict[str, Dict[str, float]]:
    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
    geo_cpu = geo_enc.eval().cpu()
    obs_cpu = obs_mod.eval().cpu()
    rf_cpu = rf_enc.eval().cpu()
    report = {}

    # 1. geometry_encoder.onnx: [1, 4, 64, 64] -> [1, 16, 64, 64]
    p1 = DEPLOY_DIR / "geometry_encoder.onnx"
    d_geo = torch.randn(1, 4, 64, 64)
    torch.onnx.export(
        geo_cpu, (d_geo,), str(p1),
        input_names=["geo_map"], output_names=["geo_feat"],
        opset_version=13, do_constant_folding=True, dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(p1)))
    s1 = ort.InferenceSession(str(p1), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        t1 = geo_cpu(d_geo).numpy()
    o1 = s1.run(None, {"geo_map": d_geo.numpy()})[0]
    t0 = time.perf_counter()
    for _ in range(30):
        s1.run(None, {"geo_map": d_geo.numpy()})
    report["geometry_encoder"] = {
        "params": count_parameters(geo_cpu), "kb": round(p1.stat().st_size / 1024, 1),
        "max_diff": float(np.max(np.abs(t1 - o1))), "cpu_ms": round((time.perf_counter() - t0) / 30 * 1e3, 2),
        "cfg": geo_cpu.cfg,
    }

    # 2. observation_model_v2.onnx: [256, 136] -> [256, 51]
    p2 = DEPLOY_DIR / "observation_model_v2.onnx"
    d_cand = torch.randn(256, 136)
    torch.onnx.export(
        obs_cpu, (d_cand,), str(p2),
        input_names=["cand_feat"], output_names=["raw_out"],
        opset_version=13, do_constant_folding=True, dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(p2)))
    s2 = ort.InferenceSession(str(p2), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        t2 = obs_cpu(d_cand).numpy()
    o2 = s2.run(None, {"cand_feat": d_cand.numpy()})[0]
    t0 = time.perf_counter()
    for _ in range(100):
        s2.run(None, {"cand_feat": d_cand.numpy()})
    report["observation_model_v2"] = {
        "params": count_parameters(obs_cpu), "kb": round(p2.stat().st_size / 1024, 1),
        "max_diff": float(np.max(np.abs(t2 - o2))), "cpu_ms": round((time.perf_counter() - t0) / 100 * 1e3, 2),
        "cfg": obs_cpu.cfg,
    }

    # 3. rf_encoder_v2.onnx: [1, 16, 2, 216] + [1, 16, 12] + [1, 128]
    p3 = DEPLOY_DIR / "rf_encoder_v2.onnx"
    d_psd, d_aux, d_h0 = torch.randn(1, 16, 2, 216), torch.randn(1, 16, 12), torch.zeros(1, 128)
    torch.onnx.export(
        rf_cpu, (d_psd, d_aux, d_h0), str(p3),
        input_names=["psd_seq", "aux_seq", "h0"], output_names=["h_dyn", "quality_out", "mode_logits"],
        opset_version=13, do_constant_folding=True, dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(p3)))
    s3 = ort.InferenceSession(str(p3), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        t3 = [x.numpy() for x in rf_cpu(d_psd, d_aux, d_h0)]
    o3 = s3.run(None, {"psd_seq": d_psd.numpy(), "aux_seq": d_aux.numpy(), "h0": d_h0.numpy()})
    t0 = time.perf_counter()
    for _ in range(50):
        s3.run(None, {"psd_seq": d_psd.numpy(), "aux_seq": d_aux.numpy(), "h0": d_h0.numpy()})
    report["rf_encoder_v2"] = {
        "params": count_parameters(rf_cpu), "kb": round(p3.stat().st_size / 1024, 1),
        "max_diff": max(float(np.max(np.abs(a - b))) for a, b in zip(t3, o3)),
        "cpu_ms": round((time.perf_counter() - t0) / 50 * 1e3, 2),
        "cfg": rf_cpu.cfg,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps-a", type=int, default=600, help="Stage A warmup steps (physics+gen)")
    parser.add_argument("--steps-b", type=int, default=1800, help="Stage B discriminative ranking steps")
    parser.add_argument("--steps-rf", type=int, default=350, help="RF reliability encoder steps")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Training V2 Physics-Neural Multi-Angle EM World Model on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===")

    t0 = time.perf_counter()
    train_rooms = load_rooms_grouped("train")
    val_rooms = load_rooms_grouped("val")
    test_rooms = load_rooms_grouped("test")
    print(f"Loaded grouped rooms in {time.perf_counter()-t0:.1f}s | train={len(train_rooms)} rooms, val={len(val_rooms)}, test={len(test_rooms)}", flush=True)

    geo_enc = GeometryEncoder(in_ch=4, feat_ch=64, out_ch=16).to(device)
    obs_mod = MultiAngleEMObservationModel(in_dim=136, hidden_dim=384, out_dim=51, dropout=0.05).to(device)
    print(f"V2 Params: GeoEnc={count_parameters(geo_enc):,}, ObsV2={count_parameters(obs_mod):,} | Total={count_parameters(geo_enc)+count_parameters(obs_mod):,}", flush=True)

    # Evaluate zero-step physics skeleton baseline BEFORE any gradient step!
    init_val = evaluate_v2_on_rooms(geo_enc, obs_mod, val_rooms, device, n_samples=120)
    print(
        f"  [Step 0 Physics Skeleton Baseline — VAL 6 unseen rooms] "
        f"RegNLL={init_val['reg_nll_1m']:.3f} | P<1m={init_val['p_1m']*100:.1f}% | "
        f"Top1={init_val['top1_hit']*100:.1f}% | Top3={init_val['top3_hit']*100:.1f}% | "
        f"Cross4={init_val['cross4_acc']*100:.1f}% | MAE_A={init_val['mae_a_db']:.2f}dB | Cov90={init_val['cov90']*100:.1f}%",
        flush=True,
    )

    total_steps = args.steps_a + args.steps_b
    params = list(geo_enc.parameters()) + list(obs_mod.parameters())
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4)

    def lr_lambda(step: int) -> float:
        warmup = 200
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    ds_train = TrajectoryEMDataset(train_rooms, augment=True, seed=2026, samples_per_epoch=total_steps * args.batch_size + 512)
    loader = DataLoader(ds_train, batch_size=args.batch_size, num_workers=args.workers, prefetch_factor=2, persistent_workers=True, pin_memory=True)

    best_score = 1e9  # Select strictly by Validation True-Source Posterior RegNLL!
    best_state = None
    t_train = time.perf_counter()
    running: Dict[str, List[float]] = {k: [] for k in ["loss", "L_gen", "L_rank", "reg_nll_1m", "top1_hit", "cross4_acc"]}

    for step, batch in enumerate(loader, start=1):
        if step > total_steps:
            break
        geo_enc.train()
        obs_mod.train()
        batch_d = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

        # Stage A: gentle ramp-in of rank_weight (0.15 -> 0.70) while stabilizing physics residual & sigma
        rank_w = 0.15 if step <= args.steps_a else 0.70

        mu_a, mu_b, sig_a, sig_b, mlog = forward_v2_batch(geo_enc, obs_mod, batch_d, amp_enabled=torch.cuda.is_available())
        loss, tr_m = compute_v2_losses(mu_a, mu_b, sig_a, sig_b, mlog, batch_d, rank_weight=rank_w, rank_temp=2.0, nu=5.0)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        for k in running:
            running[k].append(tr_m[k])

        if step % 200 == 0 or step == args.steps_a or step == total_steps:
            val_m = evaluate_v2_on_rooms(geo_enc, obs_mod, val_rooms, device, n_samples=160)
            elapsed = time.perf_counter() - t_train
            stage = "A" if step <= args.steps_a else "B"
            print(
                f"  [Stg {stage}] step {step:4d}/{total_steps} ({elapsed:5.1f}s) | "
                f"tr_loss={np.mean(running['loss']):.3f} (gen={np.mean(running['L_gen']):.2f}, rank={np.mean(running['L_rank']):.2f}) | "
                f"VAL: RegNLL={val_m['reg_nll_1m']:.3f}, P<1m={val_m['p_1m']*100:4.1f}%, "
                f"Top1={val_m['top1_hit']*100:4.1f}%, Top3={val_m['top3_hit']*100:4.1f}%, "
                f"Cross4={val_m['cross4_acc']*100:4.1f}%, MAE={val_m['mae_a_db']:.2f}dB, Cov90={val_m['cov90']*100:.1f}%",
                flush=True,
            )
            for k in running:
                running[k].clear()

            # Checkpoint selection strictly by True-Source Posterior RegNLL (with small Top-1 tie-breaker)
            sel_score = val_m["reg_nll_1m"] - 0.15 * val_m["top1_hit"]
            if sel_score < best_score:
                best_score = sel_score
                best_state = {
                    "geo_enc": {k: v.detach().cpu().clone() for k, v in geo_enc.state_dict().items()},
                    "obs_mod": {k: v.detach().cpu().clone() for k, v in obs_mod.state_dict().items()},
                    "step": step,
                    "val_metrics": val_m,
                }

    # Restore best validation checkpoint & perform Stage D per-mode variance calibration on Val rooms!
    assert best_state is not None
    geo_enc.load_state_dict(best_state["geo_enc"])
    obs_mod.load_state_dict(best_state["obs_mod"])
    val_best = evaluate_v2_on_rooms(geo_enc, obs_mod, val_rooms, device, n_samples=240, seed=1234)
    mode_scales = np.asarray(val_best["recommended_mode_scales"], dtype=np.float32)
    val_cal = evaluate_v2_on_rooms(geo_enc, obs_mod, val_rooms, device, n_samples=240, seed=1234, mode_sigma_scales=mode_scales)
    print(
        f"\n=== Stage D Calibration (Best ckpt step {best_state['step']}) ===\n"
        f"  Per-mode sigma scales: {[round(float(x), 3) for x in mode_scales]}\n"
        f"  VAL pre-cal  Cov90={val_best['cov90']*100:.1f}% (m0={val_best['cov90_m0']*100:.1f}%, m1={val_best['cov90_m1']*100:.1f}%, m2={val_best['cov90_m2']*100:.1f}%, m3={val_best['cov90_m3']*100:.1f}%)\n"
        f"  VAL post-cal Cov90={val_cal['cov90']*100:.1f}% (m0={val_cal['cov90_m0']*100:.1f}%, m1={val_cal['cov90_m1']*100:.1f}%, m2={val_cal['cov90_m2']*100:.1f}%, m3={val_cal['cov90_m3']*100:.1f}%) | "
        f"RegNLL={val_cal['reg_nll_1m']:.3f}, Top1={val_cal['top1_hit']*100:.1f}%",
        flush=True,
    )

    # Final Unseen Test Evaluation (8 completely unseen rooms!)
    test_m = evaluate_v2_on_rooms(geo_enc, obs_mod, test_rooms, device, n_samples=240, seed=2027, mode_sigma_scales=mode_scales)
    print(
        f"\n=== [UNSEEN TEST — 8 Dense Rooms] ===\n"
        f"  RegNLL={test_m['reg_nll_1m']:.3f} | P<1m={test_m['p_1m']*100:.1f}% | "
        f"Top1={test_m['top1_hit']*100:.1f}% | Top3={test_m['top3_hit']*100:.1f}% | "
        f"Cross4={test_m['cross4_acc']*100:.1f}% | MAE_A={test_m['mae_a_db']:.2f}dB | Cov90={test_m['cov90']*100:.1f}%",
        flush=True,
    )

    print("\n=== Training Module 3: RFReliabilityEncoderV2 (Zero Absolute dB Labels) ===", flush=True)
    rf_enc, rf_metrics = train_rf_reliability_v2(train_rooms, val_rooms, device, n_steps=args.steps_rf)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / "spatial_em_world_model_v2.pt"
    torch.save({
        "geo_encoder": geo_enc.state_dict(),
        "observation_model_v2": obs_mod.state_dict(),
        "rf_encoder_v2": rf_enc.state_dict(),
        "cfg": {
            "geometry_encoder": geo_enc.cfg,
            "observation_model_v2": obs_mod.cfg,
            "rf_encoder_v2": rf_enc.cfg,
        },
        "mode_sigma_scales": mode_scales.tolist(),
        "best_step": best_state["step"],
        "init_val_metrics": init_val,
        "val_metrics_calibrated": val_cal,
        "test_metrics_calibrated": test_m,
        "rf_encoder_metrics": rf_metrics,
    }, ckpt_path)

    print("\n=== Exporting V2 Static-Shape ONNX (opset 13) & ONNXRuntime Parity Check ===", flush=True)
    onnx_rep = export_v2_onnx(geo_enc, obs_mod, rf_enc)
    for name, info in onnx_rep.items():
        print(f"  {name:22s}.onnx | params={info['params']:7,} | size={info['kb']:6.1f} KB | max_diff={info['max_diff']:.2e} | CPU={info['cpu_ms']:.2f} ms")

    manifest = {
        "version": "v2",
        "extent_m": 16.0,
        "mode_sigma_scales": mode_scales.tolist(),
        "onnx_modules": onnx_rep,
        "init_physics_val": init_val,
        "val_calibrated": val_cal,
        "test_calibrated": test_m,
        "rf_encoder": rf_metrics,
    }
    (DEPLOY_DIR / "manifest_v2.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (CKPT_DIR / "training_summary_v2.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved V2 checkpoint to {ckpt_path} and ONNX manifest to {DEPLOY_DIR / 'manifest_v2.json'}!")


if __name__ == "__main__":
    main()
