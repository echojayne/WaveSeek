"""Train V3-Omni Physics-Neural Multi-Height Spatial EM World Model on `dataset_48rooms_dense_omni`.

Implements Codex V3-Omni Training Pipeline (Sections 7, 10, 18):
  - Hard-asserts Omnidirectional TX manifest (`tx_pattern == "iso"`, `rx_pattern == "dual_staggered_ht5"`).
  - Module 1: `GeometryEncoder` (`[1, 4, 64, 64] -> [1, 16, 64, 64]`, 374,096 params, warm-started from V2).
  - Module 2: `MultiAngleOmniObsModel` (`[256, 104] -> [256, 3, 51]`, 700,697 params, 3 height GL nodes).
  - Module 3: `RFReliabilityEncoderV2` (`[1, 16, 2, 216] + [1, 16, 12]`, 209,033 params, retrained on Omni paths).
  - 512 INDEPENDENT 2D XY candidates per trajectory (8x V2 spatial coverage: 4 real TX + 316 global uniform +
    64 near-true + 32 same-bearing radial + 32 mirror ghosts + 64 behind-wall/hard)!
  - Continuous true-height `tx_z` supervision for generative losses + exact trajectory-level 3-node GL height
    marginalization for `L_rank`, `L_radial`, and `L_cross4`!
  - Includes 10% pass-by trajectories to train near-field pass-by & bearing-flip physics.
  - Validation-set calibration of per-mode sigma scales + branch-collapse height-marginalization check!
  - Exports static-shape opset-13 ONNX (`geometry_encoder_v3_omni.onnx`, `observation_model_v3_omni.onnx`,
    `rf_encoder_v3_omni.onnx`) and `deployment/manifest_v3_omni.json`.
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
from models.em_features_v2 import build_propagation_graphs, extract_wall_segments_from_occ
from models.em_features_v3_omni import (
    compute_omni_physics_bases_for_heights,
    extract_multiangle_features_v3_omni,
)
from models.em_world_model import count_parameters
from models.em_world_model_v2 import (
    GeometryEncoder,
    RFReliabilityEncoderV2,
    bilinear_sample_map_torch,
    invariant_t_loglik_torch,
)
from models.em_world_model_v3_omni import (
    MultiAngleOmniObsModel,
    combine_physics_skeleton_omni_torch,
    height_interp_weights_torch,
)
from models.omni_physics import (
    DEFAULT_DUAL_GEOM,
    LOG_Z_PRIOR_OMNI,
    OMNI_FEATURE_VERSION,
    OMNI_HEIGHT_NODES,
    OMNI_INPUT_DIM,
    Z_NODES_OMNI,
    Z_PRIOR_OMNI,
    assert_omni_dataset_manifest,
    load_omni_physics_spec,
)
from scripts.train_world_model import _apply_d4_transform
from scripts.train_world_model_v2 import simulate_partial_lidar_geo, train_rf_reliability_v2

DATA_DIR = ROOT / "data" / "dataset_48rooms_dense_omni"
CKPT_DIR = ROOT / "data" / "checkpoints"
DEPLOY_DIR = ROOT / "deployment"


def load_omni_rooms_grouped(split: str, data_dir: Path = DATA_DIR) -> List[Dict]:
    """Load dense Omni rooms keeping all 4 TX worlds per room grouped together."""
    paths = sorted((data_dir / split).glob("room_*.npz"))
    assert len(paths) > 0, f"No room_*.npz files found in {data_dir / split}"
    rooms: List[Dict] = []
    for p in paths:
        d = np.load(p, allow_pickle=False)
        geo = recompute_geo_clearance(d["geo_grid"].astype(np.float32), extent_m=float(d["grid_extent_m"]))
        rx_xy = d["rx_xy"].astype(np.float32)
        angles = d["sweep_angles_cw"].astype(np.float32)
        tx_poses = d["tx_poses"].astype(np.float32)  # [4, 4] (x, y, z, unused_phi)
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


def _sample_six_omni_keyframes(
    rx_xy: np.ndarray,
    tx_xy: Tuple[float, float],
    room: Dict,
    tx_idx: int,
    rng: np.random.Generator,
    terminal_boost: bool = False,
) -> np.ndarray:
    """Sample 6 diverse Omni trajectories including 10% pass-by trajectories (Codex Section 18)."""
    n_pos = len(rx_xy)
    u = float(rng.random())
    # Stage 3 boosts near-TX & pass-by trajectories cleanly
    p_cross = 0.25 if terminal_boost else 0.32
    p_door = 0.22 if terminal_boost else 0.25
    p_refl = 0.15 if terminal_boost else 0.18
    p_near = 0.23 if terminal_boost else 0.15
    # Remaining = pass-by (15% in stage 3, 10% normal)

    if u < p_cross:
        # Cross-room long-baseline navigation (2.0 - 6.5 m)
        i0 = int(rng.integers(0, n_pos))
        d0 = np.hypot(rx_xy[:, 0] - rx_xy[i0, 0], rx_xy[:, 1] - rx_xy[i0, 1])
        far = np.flatnonzero((d0 >= 2.0) & (d0 <= 6.5))
        i1 = int(rng.choice(far)) if len(far) > 0 else int(rng.integers(0, n_pos))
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

    elif u < p_cross + p_door:
        # Doorway / corner LOS-NLOS boundary crossing
        pool = room["boundary_idx"][tx_idx]
        c_idx = int(rng.choice(pool))
        dc = np.hypot(rx_xy[:, 0] - rx_xy[c_idx, 0], rx_xy[:, 1] - rx_xy[c_idx, 1])
        near = np.flatnonzero((dc >= 0.25) & (dc <= 2.6))
        if len(near) >= 5:
            sel = rng.choice(near, size=5, replace=False)
            return np.concatenate([[c_idx], sel]).astype(np.int32)
        return rng.integers(0, n_pos, size=6, dtype=np.int32)

    elif u < p_cross + p_door + p_refl:
        # Strong reflection / occluded direct path
        pool = room["refl_idx"][tx_idx]
        c_idx = int(rng.choice(pool))
        dc = np.hypot(rx_xy[:, 0] - rx_xy[c_idx, 0], rx_xy[:, 1] - rx_xy[c_idx, 1])
        near = np.flatnonzero((dc >= 0.35) & (dc <= 3.8))
        if len(near) >= 5:
            sel = rng.choice(near, size=5, replace=False)
            return np.concatenate([[c_idx], sel]).astype(np.int32)
        return rng.integers(0, n_pos, size=6, dtype=np.int32)

    elif u < p_cross + p_door + p_refl + p_near:
        # Near-TX terminal & lateral parallax micro-shift trajectory (0.15 - 1.6 m)
        dtx = np.hypot(rx_xy[:, 0] - tx_xy[0], rx_xy[:, 1] - tx_xy[1])
        near = np.flatnonzero(dtx <= 1.8)
        if len(near) >= 6:
            return rng.choice(near, size=6, replace=False).astype(np.int32)
        return rng.integers(0, n_pos, size=6, dtype=np.int32)

    else:
        # Pass-by trajectory: passes within 0.15 - 0.50 m of TX and continues past it (R51-like!)
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        u_dir = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32)
        u_perp = np.array([-u_dir[1], u_dir[0]], dtype=np.float32)
        miss_offset = float(rng.uniform(-0.45, 0.45))
        s_vals = np.linspace(-1.6, 1.4, 6)
        tx_v = np.array([tx_xy[0], tx_xy[1]], dtype=np.float32)
        kf_idx = []
        for s in s_vals:
            target = tx_v + float(s) * u_dir + miss_offset * u_perp
            d_t = (rx_xy[:, 0] - target[0]) ** 2 + (rx_xy[:, 1] - target[1]) ** 2
            kf_idx.append(int(np.argmin(d_t)))
        return np.asarray(kf_idx, dtype=np.int32)


def _build_omni_candidate_pool_512(
    rx_xy_all: np.ndarray,   # valid free-space points in room [N_pos, 2]
    kf_xy: np.ndarray,       # [6, 2]
    tx_poses: np.ndarray,    # [N_tx, 4] (x, y, z, _) after D4
    order_tx: List[int],     # exactly 4 TX indices, primary_tx at slot 0
    segments: np.ndarray,    # [M, 9]
    rng: np.random.Generator,
) -> Tuple[np.ndarray, int, int, int]:
    """Construct 512 INDEPENDENT 2D XY candidate positions per trajectory (8x V2 spatial coverage!).

    Exact slice layout (`J = 512`):
      [  0:  4]  4 REAL TX positions of the room (primary_tx at index 0 -> 4x4 cross-likelihood!)
      [  4:320]  316 globally uniform valid room sites -> [0:320] = unbiased 320-site global ranking pool!
      [320:384]  64 near-true local neighborhood (0.25 - 1.8 m around true TX)
      [384:416]  32 same-bearing radial negatives s^- = r + alpha * (s* - r) (explicit `L_radial` slice!)
      [416:448]  32 mirror virtual-source ghosts across extracted wall segments
      [448:512]  64 behind-wall / mid-range hard negatives
    """
    n_pos = len(rx_xy_all)
    assert len(order_tx) == 4, f"Expected 4 TX slots, got {len(order_tx)}"
    real_xy = np.stack([tx_poses[i, :2] for i in order_tx], axis=0).astype(np.float32)  # [4, 2]
    tx0 = real_xy[0]

    min_x, max_x = float(np.min(rx_xy_all[:, 0])), float(np.max(rx_xy_all[:, 0]))
    min_y, max_y = float(np.min(rx_xy_all[:, 1])), float(np.max(rx_xy_all[:, 1]))

    # 1. 316 global uniform sites
    g_idx = rng.choice(n_pos, size=316, replace=(n_pos < 316))
    glob_xy = rx_xy_all[g_idx]

    # 2. 64 near-true hard negatives (0.25 - 1.8 m)
    d_tx = np.hypot(rx_xy_all[:, 0] - tx0[0], rx_xy_all[:, 1] - tx0[1])
    near_pool = np.flatnonzero((d_tx >= 0.25) & (d_tx <= 1.85))
    if len(near_pool) >= 64:
        near_xy = rx_xy_all[rng.choice(near_pool, size=64, replace=False)]
    else:
        near_xy = rx_xy_all[rng.choice(n_pos, size=64, replace=True)]

    # 3. 32 same-bearing radial negatives s^- = r + alpha * (s* - r)
    radial_pts = []
    alphas = np.array([0.30, 0.45, 0.60, 0.78, 1.28, 1.55, 1.90, 2.35], dtype=np.float32)
    for k in range(32):
        kf = kf_xy[k % len(kf_xy)]
        vx, vy = float(tx0[0] - kf[0]), float(tx0[1] - kf[1])
        a = float(alphas[k % len(alphas)] * rng.uniform(0.90, 1.10))
        rx_c = float(np.clip(kf[0] + a * vx + rng.normal(0.0, 0.14), min_x, max_x))
        ry_c = float(np.clip(kf[1] + a * vy + rng.normal(0.0, 0.14), min_y, max_y))
        radial_pts.append([rx_c, ry_c])
    radial_xy = np.asarray(radial_pts, dtype=np.float32)

    # 4. 32 mirror virtual-source ghosts across wall segments
    mir_pts = []
    if len(segments) > 0:
        for seg in segments:
            nx, ny, b = float(seg[4]), float(seg[5]), float(seg[6])
            ds = nx * tx0[0] + ny * tx0[1] - b
            if abs(ds) < 0.22:
                continue
            mx = tx0[0] - 2.0 * ds * nx
            my = tx0[1] - 2.0 * ds * ny
            if min_x - 0.5 <= mx <= max_x + 0.5 and min_y - 0.5 <= my <= max_y + 0.5:
                for _ in range(2):
                    mir_pts.append([
                        float(np.clip(mx + rng.normal(0.0, 0.22), min_x, max_x)),
                        float(np.clip(my + rng.normal(0.0, 0.22), min_y, max_y)),
                    ])
    while len(mir_pts) < 32:
        pi = int(rng.integers(0, n_pos))
        mir_pts.append([float(rx_xy_all[pi, 0]), float(rx_xy_all[pi, 1])])
    mir_xy = np.asarray(mir_pts[:32], dtype=np.float32)

    # 5. 64 behind-wall / mid-range hard sites (1.5 - 5.5 m ring around true TX & keyframes)
    ring_pool = np.flatnonzero((d_tx >= 1.4) & (d_tx <= 5.5))
    if len(ring_pool) >= 64:
        hard_xy = rx_xy_all[rng.choice(ring_pool, size=64, replace=False)]
    else:
        hard_xy = rx_xy_all[rng.choice(n_pos, size=64, replace=True)]

    cand_xy = np.concatenate([real_xy, glob_xy, near_xy, radial_xy, mir_xy, hard_xy], axis=0).astype(np.float32)
    assert cand_xy.shape == (512, 2), f"Expected (512, 2), got {cand_xy.shape}"
    return cand_xy, 320, 384, 416


class TrajectoryOmniDataset(IterableDataset):
    """Parallel CPU generator producing V3-Omni 6-keyframe x 512-independent-XY inverse-problem batches."""

    def __init__(
        self,
        rooms: List[Dict],
        augment: bool = True,
        terminal_boost: bool = False,
        seed: int = 42,
        samples_per_epoch: int = 200_000,
        rx_delta_std: float = 0.025,
        partial_angle_aug: bool = False,
    ):
        super().__init__()
        self.rooms = rooms
        self.augment = bool(augment)
        self.terminal_boost = bool(terminal_boost)
        self.base_seed = int(seed)
        self.samples_per_epoch = int(samples_per_epoch)
        self.rx_delta_std = float(rx_delta_std)
        self.partial_angle_aug = bool(partial_angle_aug)

    def _build_one_sample(self, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        room = self.rooms[int(rng.integers(0, len(self.rooms)))]
        extent = room["extent_m"]
        n_tx = len(room["tx_poses"])
        primary_tx = int(rng.integers(0, n_tx))
        others = [i for i in range(n_tx) if i != primary_tx]
        if len(others) > 3:
            chosen_others = rng.choice(others, size=3, replace=False).tolist()
        else:
            chosen_others = others
        order_tx = [primary_tx] + [int(x) for x in chosen_others]

        rot_k = int(rng.integers(0, 4)) if self.augment else 0
        flip_x = bool(rng.integers(0, 2)) if self.augment else False

        geo_t, rx_xy_t, tx0_x, tx0_y, angles_t, _ = _apply_d4_transform(
            room["geo_grid"], room["rx_xy"],
            float(room["tx_poses"][0, 0]), float(room["tx_poses"][0, 1]),
            room["angles"], 0.0, extent, rot_k, flip_x,
        )
        tx_poses_t = room["tx_poses"].copy()
        tx_poses_t[0, 0], tx_poses_t[0, 1] = tx0_x, tx0_y
        for ti in range(1, n_tx):
            _, _, txi, tyi, _, _ = _apply_d4_transform(
                room["geo_grid"][:1], room["rx_xy"][:1],
                float(room["tx_poses"][ti, 0]), float(room["tx_poses"][ti, 1]),
                room["angles"][:1], 0.0, extent, rot_k, flip_x,
            )
            tx_poses_t[ti, 0], tx_poses_t[ti, 1] = txi, tyi

        tx_z_4 = np.array([tx_poses_t[i, 2] for i in order_tx], dtype=np.float32)  # [4] exact continuous TX heights!

        kf_idx = _sample_six_omni_keyframes(
            rx_xy_t, (tx_poses_t[primary_tx, 0], tx_poses_t[primary_tx, 1]),
            room, primary_tx, rng, terminal_boost=self.terminal_boost,
        )
        kf_xy_true = rx_xy_t[kf_idx]  # [6, 2]

        if self.augment and rng.random() < 0.72:
            geo_in = simulate_partial_lidar_geo(geo_t, kf_xy_true, extent_m=extent, rng=rng)
        else:
            geo_in = geo_t

        if self.augment:
            drift_xy = rng.normal(0.0, 0.032, size=(1, 2)).astype(np.float32)
            step_xy = rng.normal(0.0, 0.028, size=(6, 2)).astype(np.float32)
            kf_xy_in = np.clip(kf_xy_true + drift_xy + step_xy, 0.15, extent - 0.15)
            yaw_jitter = float(rng.normal(0.0, 1.5))
        else:
            kf_xy_in = kf_xy_true.copy()
            yaw_jitter = 0.0

        # Spatial baseline parallax span of trajectory (only apply L_radial when >= 1.2 m!)
        kf_dmat = np.hypot(kf_xy_true[:, 0:1] - kf_xy_true[None, :, 0], kf_xy_true[:, 1:2] - kf_xy_true[None, :, 1])
        has_parallax = np.float32(1.0 if float(np.max(kf_dmat)) >= 1.2 else 0.0)

        segments = extract_wall_segments_from_occ(geo_in[0], extent_m=extent)
        prop_graphs = build_propagation_graphs(geo_in, extent_m=extent)

        cand_xy, n_glob, rad_start, rad_end = _build_omni_candidate_pool_512(
            rx_xy_t, kf_xy_in, tx_poses_t, order_tx, segments, rng=rng,
        )
        J = len(cand_xy)  # 512
        T, K, Z = 6, 6, OMNI_HEIGHT_NODES

        cand_feat = np.zeros((T, J, OMNI_INPUT_DIM), dtype=np.float32)
        lp0a = np.zeros((T, J, Z, K), dtype=np.float32)
        lp0b = np.zeros((T, J, Z, K), dtype=np.float32)
        lp1a = np.zeros((T, J, Z, K), dtype=np.float32)
        lp1b = np.zeros((T, J, Z, K), dtype=np.float32)
        lp2a = np.zeros((T, J, Z, K), dtype=np.float32)
        lp2b = np.zeros((T, J, Z, K), dtype=np.float32)
        n_wall = np.zeros((T, J), dtype=np.float32)
        angle_mask = np.ones((T, K), dtype=np.float32)

        # Exact continuous-height physics bases for the 4 real TXs [T, 4, K]
        lp0a_4true = np.zeros((T, 4, K), dtype=np.float32)
        lp0b_4true = np.zeros((T, 4, K), dtype=np.float32)
        lp1a_4true = np.zeros((T, 4, K), dtype=np.float32)
        lp1b_4true = np.zeros((T, 4, K), dtype=np.float32)
        lp2a_4true = np.zeros((T, 4, K), dtype=np.float32)
        lp2b_4true = np.zeros((T, 4, K), dtype=np.float32)

        obs_a_4tx = np.zeros((4, T, K), dtype=np.float32)
        obs_b_4tx = np.zeros((4, T, K), dtype=np.float32)
        dom_mode_4tx = np.zeros((4, T, K), dtype=np.int64)

        n_ang = len(angles_t)
        for t in range(T):
            start_a = int(rng.integers(0, n_ang))
            stride = int(rng.choice([2, 3, 4]))
            a_idxs = np.array([(start_a + k * stride) % n_ang for k in range(K)], dtype=np.int32)
            if self.augment:
                if self.partial_angle_aug and rng.random() < 0.30:
                    n_keep = int(rng.integers(2, K))
                    k0 = int(rng.integers(0, K - n_keep + 1))
                    angle_mask[t, :] = 0.0
                    angle_mask[t, k0 : k0 + n_keep] = 1.0
                elif rng.random() < 0.25:
                    angle_mask[t, int(rng.integers(0, K))] = 0.0

            scan_angs = (((angles_t[a_idxs] + yaw_jitter) + 180.0) % 360.0) - 180.0
            rx_dxy = (
                np.clip(rng.normal(0.0, self.rx_delta_std, size=(K, 2)), -0.08, 0.08).astype(np.float32)
                if self.augment else np.zeros((K, 2), dtype=np.float32)
            )

            pack = extract_multiangle_features_v3_omni(
                geo_feat_map=None,
                geo_map=geo_in,
                rx_xy=(float(kf_xy_in[t, 0]), float(kf_xy_in[t, 1])),
                scan_angles_cw=scan_angs,
                angle_mask=angle_mask[t],
                tx_xy=cand_xy,
                rx_delta_xy=rx_dxy,
                extent_m=extent,
                segments=segments,
                prop_graphs=prop_graphs,
                z_nodes=Z_NODES_OMNI,
                return_mir=True,
            )
            cand_feat[t] = pack["cand_feat"]
            lp0a[t], lp0b[t] = pack["log_p0_a"], pack["log_p0_b"]
            lp1a[t], lp1b[t] = pack["log_p1_a"], pack["log_p1_b"]
            lp2a[t], lp2b[t] = pack["log_p2_a"], pack["log_p2_b"]
            n_wall[t] = pack["n_wall"]

            # Exact continuous true-height bases for the 4 real TXs (`cand_xy[:4]`, `tx_z_4`)!
            mir_4 = {k: v[:4] for k, v in pack["mir"].items()}
            p4 = compute_omni_physics_bases_for_heights(
                rx_xy=(float(kf_xy_in[t, 0]), float(kf_xy_in[t, 1])),
                scan_angles_cw=scan_angs,
                tx_xy=cand_xy[:4],
                z_heights=tx_z_4,
                mir=mir_4,
                rx_delta_xy=rx_dxy,
                geom=DEFAULT_DUAL_GEOM,
                per_cand_z=True,
            )
            lp0a_4true[t], lp0b_4true[t] = p4["log_p0_a"], p4["log_p0_b"]
            lp1a_4true[t], lp1b_4true[t] = p4["log_p1_a"], p4["log_p1_b"]
            lp2a_4true[t], lp2b_4true[t] = p4["log_p2_a"], p4["log_p2_b"]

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

        if self.augment:
            p0_shift = rng.uniform(-20.0, 20.0, size=(4, 1, 1)).astype(np.float32)
            b_shift = rng.uniform(-6.0, 6.0, size=(4, 1, 1)).astype(np.float32)
            obs_a_4tx = obs_a_4tx + p0_shift
            obs_b_4tx = obs_b_4tx + p0_shift + b_shift

        return {
            "geo": geo_in.astype(np.float32),             # [4, 64, 64]
            "kf_xy": kf_xy_in.astype(np.float32),         # [6, 2]
            "cand_xy": cand_xy,                           # [512, 2]
            "tx_z_4": tx_z_4,                             # [4]
            "has_parallax": has_parallax,                 # scalar float32
            "cand_feat": cand_feat,                       # [6, 512, 104]
            "lp0a": lp0a, "lp0b": lp0b,                   # [6, 512, 3, 6]
            "lp1a": lp1a, "lp1b": lp1b,
            "lp2a": lp2a, "lp2b": lp2b,
            "lp0a_4true": lp0a_4true, "lp0b_4true": lp0b_4true,  # [6, 4, 6]
            "lp1a_4true": lp1a_4true, "lp1b_4true": lp1b_4true,
            "lp2a_4true": lp2a_4true, "lp2b_4true": lp2b_4true,
            "n_wall": n_wall,                             # [6, 512]
            "angle_mask": angle_mask,                     # [6, 6]
            "obs_a_4tx": obs_a_4tx,                       # [4, 6, 6]
            "obs_b_4tx": obs_b_4tx,                       # [4, 6, 6]
            "dom_mode_4tx": dom_mode_4tx,                 # [4, 6, 6]
            "n_glob": np.int64(n_glob),
            "rad_start": np.int64(rad_start),
            "rad_end": np.int64(rad_end),
        }

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        n_w = info.num_workers if info is not None else 1
        if self.augment:
            seed = self.base_seed + wid * 10_007 + int(time.time_ns() % 1_000_000)
            count = self.samples_per_epoch
        else:
            # Strictly deterministic validation/test streams across all checkpoints!
            seed = self.base_seed + wid * 10_007
            count = int(math.ceil(self.samples_per_epoch / max(1, n_w)))
        rng = np.random.default_rng(seed)
        for _ in range(count):
            yield self._build_one_sample(rng)


def forward_v3_omni_batch(
    geo_enc: GeometryEncoder,
    obs_mod: MultiAngleOmniObsModel,
    batch: Dict[str, torch.Tensor],
    extent_m: float = 16.0,
    amp_enabled: bool = True,
) -> Dict[str, torch.Tensor]:
    """Differentiable GPU forward: GeometryEncoder -> splice [42:74] -> MultiAngleOmniObsModel -> FP32 physics."""
    geo = batch["geo"]            # [B, 4, 64, 64]
    kf_xy = batch["kf_xy"]        # [B, T, 2]
    cand_xy = batch["cand_xy"]    # [B, J, 2]
    cand = batch["cand_feat"]     # [B, T, J, 104]
    B, T, J, D = cand.shape

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        geo_feat = geo_enc(geo)  # [B, 16, 64, 64]
        rx_emb = bilinear_sample_map_torch(geo_feat, kf_xy, extent_m=extent_m)    # [B, T, 16]
        tx_emb = bilinear_sample_map_torch(geo_feat, cand_xy, extent_m=extent_m)  # [B, J, 16]

        rx_exp = rx_emb.unsqueeze(2).expand(B, T, J, 16)
        tx_exp = tx_emb.unsqueeze(1).expand(B, T, J, 16)
        cand_full = torch.cat([cand[..., :42], rx_exp, tx_exp, cand[..., 74:]], dim=-1)
        raw_out = obs_mod(cand_full.reshape(B * T * J, D)).reshape(B, T, J, OMNI_HEIGHT_NODES, 51)

    # 1. Exact 3-height quadrature outputs across ALL 512 candidates [B, T, 512, 3, 6]
    mu_a, mu_b, sig_a, sig_b, mlog = combine_physics_skeleton_omni_torch(
        raw_out,
        batch["lp0a"], batch["lp0b"],
        batch["lp1a"], batch["lp1b"],
        batch["lp2a"], batch["lp2b"],
        batch["n_wall"],
    )

    # 2. Exact continuous-height interpolated outputs for the 4 real TXs [B, T, 4, 6]
    #    (prevents height branch collapse & eliminates quadrature discretization bias in L_gen!)
    w_z4 = height_interp_weights_torch(batch["tx_z_4"])  # [B, 4, 3]
    raw_4 = raw_out[:, :, :4, :, :].float()              # [B, T, 4, 3, 51]
    raw_4_interp = (raw_4 * w_z4[:, None, :, :, None]).sum(dim=3)  # [B, T, 4, 51]
    mu_a_4t, mu_b_4t, sig_a_4t, sig_b_4t, mlog_4t = combine_physics_skeleton_omni_torch(
        raw_4_interp,
        batch["lp0a_4true"], batch["lp0b_4true"],
        batch["lp1a_4true"], batch["lp1b_4true"],
        batch["lp2a_4true"], batch["lp2b_4true"],
        batch["n_wall"][:, :, :4],
    )

    return {
        "mu_a": mu_a, "mu_b": mu_b, "sig_a": sig_a, "sig_b": sig_b, "mlog": mlog,
        "mu_a_4t": mu_a_4t, "mu_b_4t": mu_b_4t, "sig_a_4t": sig_a_4t, "sig_b_4t": sig_b_4t, "mlog_4t": mlog_4t,
    }


def compute_v3_omni_losses(
    out: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    rank_weight: float = 0.80,
    radial_weight: float = 0.15,
    cross_weight: float = 0.20,
    rank_temp: float = 2.0,
    nu: float = 5.0,
    mode_sigma_scales: torch.Tensor | None = None,
    gen_weight: float = 1.5,
    ang_weight: float = 0.30,
    spa_weight: float = 0.30,
    mode_weight: float = 0.10,
    sig_rk_grad: float = 1.0,
    clean_outage: bool = False,
    prefix_rank_weight: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Codex Section 10.6 composite scale-invariant FP32 loss with trajectory-level height marginalization."""
    mu_a, mu_b = out["mu_a"], out["mu_b"]        # [B, T, J, 3, K]
    sig_a, sig_b = out["sig_a"], out["sig_b"]    # [B, T, J, 3, K]
    mlog = out["mlog"]                           # [B, T, J, 3, K, 4]
    mu_a_4t, mu_b_4t = out["mu_a_4t"], out["mu_b_4t"]    # [B, T, 4, K]
    sig_a_4t, sig_b_4t = out["sig_a_4t"], out["sig_b_4t"]
    mlog_4t = out["mlog_4t"]

    if mode_sigma_scales is not None:
        mult = mode_sigma_scales[mlog.argmax(dim=-1)]
        sig_a = sig_a * mult
        sig_b = sig_b * mult
        mult4 = mode_sigma_scales[mlog_4t.argmax(dim=-1)]
        sig_a_4t = sig_a_4t * mult4
        sig_b_4t = sig_b_4t * mult4

    B, T, J, Z, K = mu_a.shape
    M = T * K
    device = mu_a.device
    n_glob = int(batch["n_glob"][0].item())
    rad_start = int(batch["rad_start"][0].item())
    rad_end = int(batch["rad_end"][0].item())

    mask_tk = batch["angle_mask"].float()     # [B, T, K]
    mask_m = mask_tk.reshape(B, M)            # [B, 36]
    m_cnt = mask_m.sum(dim=1).clamp(min=2.0)  # [B]
    d_eff = m_cnt - 1.0
    log_q_z = torch.tensor(LOG_Z_PRIOR_OMNI, device=device, dtype=torch.float32)  # [3]

    obs_a_4 = batch["obs_a_4tx"].float()   # [B, 4, T, K]
    obs_b_4 = batch["obs_b_4tx"].float()   # [B, 4, T, K]
    mode_4 = batch["dom_mode_4tx"].long()  # [B, 4, T, K]

    if clean_outage:
        # Strictly shift-invariant dynamic-range floor (48 dB below trajectory peak) matching USRP B210
        # so unphysical -140 dB Sionna zero-path sentinels do not corrupt ranking gradients!
        valid_a_4 = (mask_tk[:, None, :, :] > 0.5) & (mode_4 != 3)
        neg_inf = torch.full_like(obs_a_4, -1e9)
        max_a_4 = torch.where(valid_a_4, obs_a_4, neg_inf).amax(dim=(2, 3), keepdim=True)
        max_b_4 = torch.where(valid_a_4, obs_b_4, neg_inf).amax(dim=(2, 3), keepdim=True)
        has_any = valid_a_4.any(dim=(2, 3), keepdim=True)
        obs_a_rk = torch.where(has_any & (mode_4 == 3), torch.maximum(obs_a_4, max_a_4 - 48.0), obs_a_4)
        obs_b_rk = torch.where(has_any & (mode_4 == 3), torch.maximum(obs_b_4, max_b_4 - 48.0), obs_b_4)
    else:
        obs_a_rk = obs_a_4
        obs_b_rk = obs_b_4

    # === 1. Exact Continuous-Height Generative Losses over ALL 4 Real TX Worlds ===
    gen_nlls, angle_losses, spatial_losses, mode_losses = [], [], [], []
    mu_a_4m = mu_a_4t.permute(0, 1, 3, 2).reshape(B, M, 4)
    mu_b_4m = mu_b_4t.permute(0, 1, 3, 2).reshape(B, M, 4)
    sig_a_4m = sig_a_4t.permute(0, 1, 3, 2).reshape(B, M, 4)
    sig_b_4m = sig_b_4t.permute(0, 1, 3, 2).reshape(B, M, 4)

    for s in range(4):
        if clean_outage:
            valid_tk_s = mask_tk * (mode_4[:, s] != 3).float()
        else:
            valid_tk_s = mask_tk
        valid_m_s = valid_tk_s.reshape(B, M)
        m_cnt_s = valid_m_s.sum(dim=1)
        ok_b = m_cnt_s >= 4.0

        ya_s = obs_a_4[:, s].reshape(B, M)
        yb_s = obs_b_4[:, s].reshape(B, M)
        if ok_b.any():
            lla_s = invariant_t_loglik_torch(ya_s, mu_a_4m[:, :, s : s + 1], sig_a_4m[:, :, s : s + 1], valid_m_s, nu=nu)[:, 0]
            llb_s = invariant_t_loglik_torch(yb_s, mu_b_4m[:, :, s : s + 1], sig_b_4m[:, :, s : s + 1], valid_m_s, nu=nu)[:, 0]
            d_eff_s = (m_cnt_s[ok_b] - 1.0).clamp(min=1.0)
            gen_nlls.append(-((lla_s[ok_b] + llb_s[ok_b]) / (2.0 * d_eff_s)).mean())

        pm_a = mu_a_4t[:, :, s, :]  # [B, T, K]
        pm_b = mu_b_4t[:, :, s, :]
        oa_s, ob_s = obs_a_4[:, s], obs_b_4[:, s]
        k_cnt = valid_tk_s.sum(dim=-1, keepdim=True)
        k_denom = k_cnt.clamp(min=1.0)
        kf_ang_ok = (k_cnt >= 2.0).float() * valid_tk_s
        oa_c = (oa_s - (oa_s * valid_tk_s).sum(dim=-1, keepdim=True) / k_denom) * kf_ang_ok
        ob_c = (ob_s - (ob_s * valid_tk_s).sum(dim=-1, keepdim=True) / k_denom) * kf_ang_ok
        pa_c = (pm_a - (pm_a * valid_tk_s).sum(dim=-1, keepdim=True) / k_denom) * kf_ang_ok
        pb_c = (pm_b - (pm_b * valid_tk_s).sum(dim=-1, keepdim=True) / k_denom) * kf_ang_ok
        ang_w_sum = kf_ang_ok.sum().clamp(min=1.0)
        if kf_ang_ok.sum() > 0.5:
            la = (F.huber_loss(pa_c, oa_c, delta=2.5, reduction="none") * kf_ang_ok).sum() / ang_w_sum
            lb = (F.huber_loss(pb_c, ob_c, delta=2.5, reduction="none") * kf_ang_ok).sum() / ang_w_sum
            angle_losses.append(0.5 * (la + lb))

        has_kf = (k_cnt.squeeze(-1) >= 1.0).float()
        pair_ok = has_kf[:, :, None] * has_kf[:, None, :]
        mt_oa = (oa_s * valid_tk_s).sum(dim=-1) / k_denom.squeeze(-1)
        mt_ob = (ob_s * valid_tk_s).sum(dim=-1) / k_denom.squeeze(-1)
        mt_pa = (pm_a * valid_tk_s).sum(dim=-1) / k_denom.squeeze(-1)
        mt_pb = (pm_b * valid_tk_s).sum(dim=-1) / k_denom.squeeze(-1)
        if pair_ok.sum() > 0.5:
            pw_sum = pair_ok.sum().clamp(min=1.0)
            spa_a = (F.huber_loss(mt_pa[:, :, None] - mt_pa[:, None, :], mt_oa[:, :, None] - mt_oa[:, None, :], delta=2.5, reduction="none") * pair_ok).sum() / pw_sum
            spa_b = (F.huber_loss(mt_pb[:, :, None] - mt_pb[:, None, :], mt_ob[:, :, None] - mt_ob[:, None, :], delta=2.5, reduction="none") * pair_ok).sum() / pw_sum
            spatial_losses.append(0.5 * (spa_a + spa_b))

        ml_s = mlog_4t[:, :, s, :, :].reshape(B * M, 4)
        mt_s = mode_4[:, s].reshape(B * M)
        vflat = mask_m.reshape(B * M) > 0.5
        if vflat.any():
            mode_losses.append(F.cross_entropy(ml_s[vflat], mt_s[vflat]))

    zero_t = torch.tensor(0.0, device=device)
    L_gen = torch.stack(gen_nlls).mean() if gen_nlls else zero_t
    L_angle = torch.stack(angle_losses).mean() if angle_losses else zero_t
    L_spatial = torch.stack(spatial_losses).mean() if spatial_losses else zero_t
    L_mode = torch.stack(mode_losses).mean() if mode_losses else zero_t

    # === 2. Trajectory-Level Height-Marginalized 4x4 Multi-TX Cross-Likelihood ===
    # Control sigma gradient leakage into discriminative ranking so L_rank cannot cheat by inflating LOS sigma!
    if sig_rk_grad <= 0.0:
        sig_a_rk = sig_a.detach()
        sig_b_rk = sig_b.detach()
    elif sig_rk_grad >= 1.0:
        sig_a_rk = sig_a
        sig_b_rk = sig_b
    else:
        sig_a_rk = sig_rk_grad * sig_a + (1.0 - sig_rk_grad) * sig_a.detach()
        sig_b_rk = sig_rk_grad * sig_b + (1.0 - sig_rk_grad) * sig_b.detach()

    mu_a_4z = mu_a[:, :, :4, :, :].permute(0, 1, 4, 2, 3).reshape(B, M, 4 * Z)
    mu_b_4z = mu_b[:, :, :4, :, :].permute(0, 1, 4, 2, 3).reshape(B, M, 4 * Z)
    sig_a_4z = sig_a_rk[:, :, :4, :, :].permute(0, 1, 4, 2, 3).reshape(B, M, 4 * Z)
    sig_b_4z = sig_b_rk[:, :, :4, :, :].permute(0, 1, 4, 2, 3).reshape(B, M, 4 * Z)

    cross_scores = torch.zeros((B, 4, 4), device=device, dtype=torch.float32)
    for s in range(4):
        ya_s = obs_a_rk[:, s].reshape(B, M)
        yb_s = obs_b_rk[:, s].reshape(B, M)
        lla = invariant_t_loglik_torch(ya_s, mu_a_4z, sig_a_4z, mask_m, nu=nu).reshape(B, 4, Z)
        llb = invariant_t_loglik_torch(yb_s, mu_b_4z, sig_b_4z, mask_m, nu=nu).reshape(B, 4, Z)
        cross_scores[:, s, :] = torch.logsumexp((lla + llb) / rank_temp + log_q_z[None, None, :], dim=-1)

    tgt_4 = torch.arange(4, device=device).unsqueeze(0).expand(B, 4)
    L_cross4 = F.cross_entropy(cross_scores.reshape(B * 4, 4), tgt_4.reshape(B * 4), label_smoothing=0.05)

    # === 3. Trajectory-Level Height-Marginalized 512-Site Spatial Ranking + Radial Distance Loss ===
    mu_a_m = mu_a.permute(0, 1, 4, 2, 3).reshape(B, M, J * Z)
    mu_b_m = mu_b.permute(0, 1, 4, 2, 3).reshape(B, M, J * Z)
    sig_a_m = sig_a_rk.permute(0, 1, 4, 2, 3).reshape(B, M, J * Z)
    sig_b_m = sig_b_rk.permute(0, 1, 4, 2, 3).reshape(B, M, J * Z)

    y0_a = obs_a_rk[:, 0].reshape(B, M)
    y0_b = obs_b_rk[:, 0].reshape(B, M)
    ll_all_a = invariant_t_loglik_torch(y0_a, mu_a_m, sig_a_m, mask_m, nu=nu).reshape(B, J, Z)
    ll_all_b = invariant_t_loglik_torch(y0_b, mu_b_m, sig_b_m, mask_m, nu=nu).reshape(B, J, Z)
    ll_all_xz = ll_all_a + ll_all_b

    # Exact trajectory-level height marginalization!
    site_logits = torch.logsumexp(ll_all_xz / rank_temp + log_q_z[None, None, :], dim=-1)   # [B, 512]
    site_logits_a = torch.logsumexp(ll_all_a / rank_temp + log_q_z[None, None, :], dim=-1)  # [B, 512] (RF-A only)

    cand_xy = batch["cand_xy"].float()  # [B, 512, 2]
    d2_true = ((cand_xy - cand_xy[:, 0:1, :]) ** 2).sum(dim=-1)  # [B, 512]

    # 3a) Unbiased 320-site global pool ranking (sigma_pos = 0.30 m)
    q_glob = F.softmax(-d2_true[:, :n_glob] / (2.0 * 0.30 * 0.30), dim=-1)
    log_p_glob = F.log_softmax(site_logits[:, :n_glob], dim=-1)
    log_p_glob_a = F.log_softmax(site_logits_a[:, :n_glob], dim=-1)
    L_rank_glob = 0.65 * (-(q_glob * log_p_glob).sum(dim=-1).mean()) + 0.35 * (-(q_glob * log_p_glob_a).sum(dim=-1).mean())

    # 3b) Full 512-site hard-negative pool ranking (near + radial + mirror + behind-wall)
    q_hard = F.softmax(-d2_true / (2.0 * 0.25 * 0.25), dim=-1)
    log_p_hard = F.log_softmax(site_logits, dim=-1)
    log_p_hard_a = F.log_softmax(site_logits_a, dim=-1)
    L_rank_hard = 0.65 * (-(q_hard * log_p_hard).sum(dim=-1).mean()) + 0.35 * (-(q_hard * log_p_hard_a).sum(dim=-1).mean())

    L_rank = 0.55 * L_rank_glob + 0.45 * L_rank_hard

    # 3b-ii) Auxiliary early-episode 2-keyframe prefix ranking (sharpens early heading/SPL!)
    if prefix_rank_weight > 0.0 and T >= 2:
        M_pre = 2 * K
        mask_pre = mask_tk[:, :2, :].reshape(B, M_pre)
        y0_a_pre = obs_a_rk[:, 0, :2, :].reshape(B, M_pre)
        y0_b_pre = obs_b_rk[:, 0, :2, :].reshape(B, M_pre)
        ll_pre_a = invariant_t_loglik_torch(y0_a_pre, mu_a_m[:, :M_pre, :], sig_a_m[:, :M_pre, :], mask_pre, nu=nu).reshape(B, J, Z)
        ll_pre_b = invariant_t_loglik_torch(y0_b_pre, mu_b_m[:, :M_pre, :], sig_b_m[:, :M_pre, :], mask_pre, nu=nu).reshape(B, J, Z)
        pre_logits = torch.logsumexp((ll_pre_a + ll_pre_b) / rank_temp + log_q_z[None, None, :], dim=-1)
        log_p_pre = F.log_softmax(pre_logits[:, :n_glob], dim=-1)
        L_rank_pre = -(q_glob * log_p_pre).sum(dim=-1).mean()
    else:
        L_rank_pre = zero_t

    # 3c) Explicit Same-Bearing Radial Distance Ranking (ONLY on trajectories with >= 1.2 m spatial parallax!)
    has_par = batch["has_parallax"].float()  # [B]
    rad_scores = site_logits[:, rad_start:rad_end]         # [B, 32]
    rad_d = torch.sqrt(d2_true[:, rad_start:rad_end].clamp(min=0.0))
    rad_far_mask = (rad_d >= 0.60).float() * has_par[:, None]
    rad_margin = F.softplus(rad_scores - site_logits[:, 0:1])
    L_radial = (rad_margin * rad_far_mask).sum() / rad_far_mask.sum().clamp(min=1.0)

    total = (
        gen_weight * L_gen
        + rank_weight * (L_rank + prefix_rank_weight * L_rank_pre)
        + ang_weight * L_angle
        + spa_weight * L_spatial
        + radial_weight * L_radial
        + cross_weight * L_cross4
        + mode_weight * L_mode
    )

    with torch.no_grad():
        top3_idx = torch.topk(site_logits[:, :n_glob], k=3, dim=-1).indices
        d_true_m = torch.sqrt(d2_true[:, :n_glob].clamp(min=0.0))
        top1_d = d_true_m.gather(1, top3_idx[:, 0:1]).squeeze(1)
        top3_d = d_true_m.gather(1, top3_idx).min(dim=-1).values
        p_glob = torch.exp(log_p_glob)
        mass_1m = (p_glob * (d_true_m <= 1.05).float()).sum(dim=-1)
        reg_nll = (-torch.log(mass_1m.clamp(min=1e-6))).mean()
        cross4_acc = (cross_scores.argmax(dim=-1) == tgt_4).float().mean()

        # Compare fixed mid-height (z_idx=1) RegNLL vs 3-height marginalized RegNLL (branch-collapse check!)
        fixed_logits = ll_all_xz[:, :n_glob, 1] / rank_temp
        p_fixed = F.softmax(fixed_logits, dim=-1)
        mass_1m_fix = (p_fixed * (d_true_m <= 1.05).float()).sum(dim=-1)
        reg_nll_fix = (-torch.log(mass_1m_fix.clamp(min=1e-6))).mean()

        # Centered residual MAE & Cov90 on primary TX at true continuous height!
        y0_raw_a = obs_a_4[:, 0].reshape(B, M)
        p0_mu_a = mu_a_4t[:, :, 0, :].reshape(B, M)
        p0_sg_a = sig_a_4t[:, :, 0, :].reshape(B, M)
        r_a = y0_raw_a - p0_mu_a
        r_a = r_a - (r_a * mask_m).sum(dim=1, keepdim=True) / m_cnt.unsqueeze(1)
        mae_a = (r_a.abs() * mask_m).sum() / mask_m.sum().clamp(min=1.0)
        cov90 = ((r_a.abs() <= 2.015 * p0_sg_a).float() * mask_m).sum() / mask_m.sum().clamp(min=1.0)

        # Clean physical MAE & Cov90 excluding -140 dB Sionna zero-path sentinel (mode == 3)
        gt_m0 = mode_4[:, 0].reshape(B, M)
        v_no3 = mask_m * (gt_m0 != 3).float()
        c_no3 = v_no3.sum(dim=1, keepdim=True).clamp(min=1.0)
        r_no3 = y0_raw_a - p0_mu_a
        r_no3 = r_no3 - (r_no3 * v_no3).sum(dim=1, keepdim=True) / c_no3
        mae_valid = (r_no3.abs() * v_no3).sum() / v_no3.sum().clamp(min=1.0)
        cov90_valid = ((r_no3.abs() <= 2.015 * p0_sg_a).float() * v_no3).sum() / v_no3.sum().clamp(min=1.0)

    metrics = {
        "loss": float(total.item()),
        "L_gen": float(L_gen.item()),
        "L_rank": float(L_rank.item()),
        "L_rad": float(L_radial.item()),
        "L_cross": float(L_cross4.item()),
        "L_ang": float(L_angle.item()),
        "L_spa": float(L_spatial.item()),
        "reg_nll_1m": float(reg_nll.item()),
        "reg_nll_fixz": float(reg_nll_fix.item()),
        "p_1m": float(mass_1m.mean().item()),
        "top1_hit": float((top1_d <= 1.05).float().mean().item()),
        "top3_hit": float((top3_d <= 1.05).float().mean().item()),
        "cross4_acc": float(cross4_acc.item()),
        "mae_a_db": float(mae_a.item()),
        "mae_valid_db": float(mae_valid.item()),
        "cov90": float(cov90.item()),
        "cov90_valid": float(cov90_valid.item()),
    }
    return total, metrics


def evaluate_v3_omni_on_rooms(
    geo_enc: GeometryEncoder,
    obs_mod: MultiAngleOmniObsModel,
    rooms: List[Dict],
    device: torch.device,
    n_samples: int = 160,
    seed: int = 999,
    mode_sigma_scales: np.ndarray | None = None,
) -> Dict[str, object]:
    geo_enc.eval()
    obs_mod.eval()
    ds = TrajectoryOmniDataset(rooms, augment=False, seed=seed, samples_per_epoch=n_samples)
    loader = DataLoader(ds, batch_size=8, num_workers=4)

    sc_t = torch.tensor(mode_sigma_scales, device=device, dtype=torch.float32) if mode_sigma_scales is not None else None
    agg_keys = ["reg_nll_1m", "reg_nll_fixz", "p_1m", "top1_hit", "top3_hit", "cross4_acc", "mae_a_db", "mae_valid_db", "cov90", "cov90_valid", "L_gen", "L_ang"]
    agg: Dict[str, List[float]] = {k: [] for k in agg_keys}
    mode_err_norm: List[List[float]] = [[], [], [], []]
    mode_cov90: List[List[float]] = [[], [], [], []]
    gt_mode_sig: List[List[float]] = [[], [], [], []]
    gt_mode_err: List[List[float]] = [[], [], [], []]

    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            if b_idx >= max(1, n_samples // 8):
                break
            batch_d = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            out = forward_v3_omni_batch(geo_enc, obs_mod, batch_d, amp_enabled=torch.cuda.is_available())
            _, m = compute_v3_omni_losses(out, batch_d, mode_sigma_scales=sc_t, clean_outage=True)
            for k in agg:
                agg[k].append(m[k])

            # Per-mode Cov90 calibration stats on primary TX at continuous true height (excluding -140 dB sentinel!)
            B, T, _, K = out["mu_a_4t"].shape
            M = T * K
            mask_m = batch_d["angle_mask"].float().reshape(B, M)
            gt_m = batch_d["dom_mode_4tx"][:, 0].reshape(B, M)
            valid_no3 = mask_m * (gt_m != 3).float()
            m_cnt = valid_no3.sum(dim=1, keepdim=True).clamp(min=2.0)
            y0_a = batch_d["obs_a_4tx"][:, 0].float().reshape(B, M)
            p0_a = out["mu_a_4t"][:, :, 0, :].reshape(B, M)
            s0_a = out["sig_a_4t"][:, :, 0, :].reshape(B, M)
            pm_0 = out["mlog_4t"][:, :, 0, :, :].argmax(dim=-1).reshape(B, M)
            if sc_t is not None:
                s0_a = s0_a * sc_t[pm_0]
            r_a = y0_a - p0_a
            r_a = r_a - (r_a * valid_no3).sum(dim=1, keepdim=True) / m_cnt
            z_a = (r_a.abs() / s0_a.clamp(min=0.5)).cpu().numpy()
            pm_np = pm_0.cpu().numpy()
            gt_np = gt_m.cpu().numpy()
            mk_np = (valid_no3 > 0.5).cpu().numpy()
            s0_np = s0_a.cpu().numpy()
            ea_np = r_a.abs().cpu().numpy()
            for mc in range(4):
                sel = mk_np & (pm_np == mc)
                if np.any(sel):
                    mode_err_norm[mc].extend(z_a[sel].tolist())
                    mode_cov90[mc].extend((z_a[sel] <= 2.015).astype(float).tolist())
                sel_gt = mk_np & (gt_np == mc)
                if np.any(sel_gt):
                    gt_mode_sig[mc].extend(s0_np[sel_gt].tolist())
                    gt_mode_err[mc].extend(ea_np[sel_gt].tolist())

    res: Dict[str, object] = {k: float(np.mean(v)) for k, v in agg.items()}
    rec_scales = []
    all_err_norm = [z for lst in mode_err_norm for z in lst]
    fallback_s = float(np.clip(np.percentile(all_err_norm, 90) / 2.015, 0.65, 1.40)) if len(all_err_norm) >= 40 else 1.0
    for mc in range(4):
        if len(mode_err_norm[mc]) >= 40:
            q90 = float(np.percentile(mode_err_norm[mc], 90))
            rec_scales.append(float(np.clip(q90 / 2.015, 0.65, 1.40)))
            res[f"cov90_m{mc}"] = float(np.mean(mode_cov90[mc]))
        else:
            rec_scales.append(fallback_s)
            res[f"cov90_m{mc}"] = float(res["cov90"])
        if len(gt_mode_sig[mc]) >= 10:
            res[f"sig_gt_m{mc}"] = float(np.mean(gt_mode_sig[mc]))
            res[f"mae_gt_m{mc}"] = float(np.mean(gt_mode_err[mc]))
    res["recommended_mode_scales"] = rec_scales
    return res


def export_v3_omni_onnx(
    geo_enc: GeometryEncoder,
    obs_mod: MultiAngleOmniObsModel,
    rf_enc: RFReliabilityEncoderV2,
    deploy_dir: Path = DEPLOY_DIR,
) -> Dict[str, Dict[str, object]]:
    deploy_dir.mkdir(parents=True, exist_ok=True)
    geo_cpu = geo_enc.eval().cpu()
    obs_cpu = obs_mod.eval().cpu()
    rf_cpu = rf_enc.eval().cpu()
    report: Dict[str, Dict[str, object]] = {}

    # 1. geometry_encoder_v3_omni.onnx: [1, 4, 64, 64] -> [1, 16, 64, 64]
    p1 = deploy_dir / "geometry_encoder_v3_omni.onnx"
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
    report["geometry_encoder_v3_omni"] = {
        "params": count_parameters(geo_cpu), "kb": round(p1.stat().st_size / 1024, 1),
        "input_shape": [1, 4, 64, 64], "output_shape": list(o1.shape),
        "max_diff": float(np.max(np.abs(t1 - o1))), "cpu_ms": round((time.perf_counter() - t0) / 30 * 1e3, 2),
    }

    # 2. observation_model_v3_omni.onnx: [256, 134] -> [256, 3, 51]
    p2 = deploy_dir / "observation_model_v3_omni.onnx"
    d_cand = torch.randn(256, OMNI_INPUT_DIM)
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
    report["observation_model_v3_omni"] = {
        "params": count_parameters(obs_cpu), "kb": round(p2.stat().st_size / 1024, 1),
        "input_shape": [256, OMNI_INPUT_DIM], "output_shape": list(o2.shape),
        "max_diff": float(np.max(np.abs(t2 - o2))), "cpu_ms": round((time.perf_counter() - t0) / 100 * 1e3, 2),
    }

    # 3. rf_encoder_v3_omni.onnx: [1, 16, 2, 216] + [1, 16, 12] + [1, 128]
    p3 = deploy_dir / "rf_encoder_v3_omni.onnx"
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
    report["rf_encoder_v3_omni"] = {
        "params": count_parameters(rf_cpu), "kb": round(p3.stat().st_size / 1024, 1),
        "max_diff": max(float(np.max(np.abs(a - b))) for a, b in zip(t3, o3)),
        "cpu_ms": round((time.perf_counter() - t0) / 50 * 1e3, 2),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=str(DATA_DIR))
    parser.add_argument("--deploy-dir", type=str, default=str(DEPLOY_DIR))
    parser.add_argument("--ckpt-name", type=str, default="spatial_em_world_model_v3_omni.pt")
    parser.add_argument("--summary-name", type=str, default="training_summary_v3_omni.json")
    parser.add_argument("--steps-s1", type=int, default=600, help="Stage 1 warmup steps")
    parser.add_argument("--steps-s2", type=int, default=2000, help="Stage 2 full 512-XY spatial ranking steps")
    parser.add_argument("--steps-s3", type=int, default=600, help="Stage 3 terminal & pass-by fine-tune steps")
    parser.add_argument("--steps-rf", type=int, default=350, help="Module 3 Omni RF reliability encoder steps")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--val-samples", type=int, default=240)
    parser.add_argument("--lr-geo", type=float, default=8e-5)
    parser.add_argument("--lr-obs", type=float, default=3e-4)
    parser.add_argument("--wd-geo", type=float, default=5e-4)
    parser.add_argument("--wd-obs", type=float, default=2e-4)
    parser.add_argument("--dropout", type=float, default=0.12)
    parser.add_argument("--rx-delta-std", type=float, default=0.025)
    parser.add_argument("--gen-weight", type=float, default=1.5)
    parser.add_argument("--ang-weight", type=float, default=0.30)
    parser.add_argument("--spa-weight", type=float, default=0.30)
    parser.add_argument("--mode-weight", type=float, default=0.10)
    parser.add_argument("--rank-weight-s2", type=float, default=0.50)
    parser.add_argument("--radial-weight-s2", type=float, default=0.10)
    parser.add_argument("--cross-weight-s2", type=float, default=0.15)
    parser.add_argument("--rank-temp", type=float, default=2.0)
    parser.add_argument("--sig-rk-grad", type=float, default=1.0, help="Fraction of sigma gradient passed into ranking losses (0.0 = pure detach)")
    parser.add_argument("--prefix-rank-weight", type=float, default=0.0, help="Auxiliary 2-keyframe prefix ranking weight")
    parser.add_argument("--clean-outage", action="store_true", help="Exclude -140 dB Sionna zero-path sentinel from L_gen and clamp ranking to 48 dB dynamic range")
    parser.add_argument("--partial-angle-aug", action="store_true", help="Simulate moving-robot partial gimbal sweeps (2..5 slots) during training")
    parser.add_argument("--uniform-stage4-cal", action="store_true", help="Restrict Stage 4 sigma calibration to uniform scale across modes (avoids LOS logdet bias)")
    parser.add_argument("--skip-test-eval", action="store_true", help="Skip test-room evaluation during Val-only hyperparameter selection")
    parser.add_argument("--warmstart-v3-ckpt", type=str, default="", help="Optional V3-Omni checkpoint to warm-start both geo_enc and obs_mod")
    parser.add_argument("--ema-decay", type=float, default=0.0, help="Exponential moving average decay over weights (e.g. 0.995; 0 disables)")
    parser.add_argument("--use-final-s3", action="store_true", help="Keep Stage-3 EMA/final terminal-boosted weights instead of reverting to Stage-2 checkpoint")
    parser.add_argument("--no-warmstart-geo", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    deploy_dir = Path(args.deploy_dir)

    # Hard Omni Physics Alignment Checks BEFORE loading data!
    phys_spec = load_omni_physics_spec()
    ds_manifest, ds_hash = assert_omni_dataset_manifest(data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"=== Training V3-Omni Multi-Height EM World Model on {device} "
        f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===\n"
        f"  Dataset: {data_dir} (tx={ds_manifest['tx_pattern']}, rx={ds_manifest['rx_pattern']}, hash={ds_hash})\n"
        f"  Deploy:  {deploy_dir} | ckpt={args.ckpt_name}\n"
        f"  Height GL-3 nodes: {np.round(Z_NODES_OMNI, 4).tolist()} | weights: {np.round(Z_PRIOR_OMNI, 4).tolist()}",
        flush=True,
    )

    t0 = time.perf_counter()
    train_rooms = load_omni_rooms_grouped("train", data_dir=data_dir)
    val_rooms = load_omni_rooms_grouped("val", data_dir=data_dir)
    test_rooms = load_omni_rooms_grouped("test", data_dir=data_dir)
    print(
        f"Loaded Omni grouped rooms in {time.perf_counter() - t0:.1f}s | "
        f"train={len(train_rooms)} ({sum(len(r['tx_poses']) for r in train_rooms)} worlds), "
        f"val={len(val_rooms)}, test={len(test_rooms)}",
        flush=True,
    )

    geo_enc = GeometryEncoder(in_ch=4, feat_ch=64, out_ch=16).to(device)
    obs_mod = MultiAngleOmniObsModel(in_dim=OMNI_INPUT_DIM, hidden_dim=384, height_nodes=OMNI_HEIGHT_NODES, out_per_height=51, dropout=args.dropout).to(device)
    if args.warmstart_v3_ckpt and Path(args.warmstart_v3_ckpt).exists():
        ck_ws = torch.load(args.warmstart_v3_ckpt, map_location=device, weights_only=False)
        geo_enc.load_state_dict(ck_ws["geo_encoder"])
        obs_mod.load_state_dict(ck_ws["observation_model_v3_omni"])
        print(f"  Warm-started BOTH GeoEnc + ObsV3Omni from {args.warmstart_v3_ckpt}!", flush=True)
    else:
        v2_ckpt_p = CKPT_DIR / "spatial_em_world_model_v2.pt"
        if (not args.no_warmstart_geo) and v2_ckpt_p.exists():
            ck_v2 = torch.load(v2_ckpt_p, map_location=device, weights_only=False)
            geo_enc.load_state_dict(ck_v2["geo_encoder"])
            print("  Warm-started pure-LiDAR GeometryEncoder from V2 checkpoint!", flush=True)

    print(
        f"  V3-Omni Params: GeoEnc={count_parameters(geo_enc):,}, ObsV3Omni={count_parameters(obs_mod):,} | "
        f"Subtotal={count_parameters(geo_enc) + count_parameters(obs_mod):,}\n"
        f"  HParams: lr_geo={args.lr_geo}, lr_obs={args.lr_obs}, drop={args.dropout}, bs={args.batch_size}, "
        f"gen={args.gen_weight}, ang={args.ang_weight}, spa={args.spa_weight}, rk={args.rank_weight_s2}, "
        f"rad={args.radial_weight_s2}, x4={args.cross_weight_s2}, T={args.rank_temp}, "
        f"sig_rk_grad={args.sig_rk_grad}, pre_rk={args.prefix_rank_weight}, clean_out={args.clean_outage}, part_ang={args.partial_angle_aug}",
        flush=True,
    )

    # Zero-step exact Omni physics skeleton baseline
    init_val = evaluate_v3_omni_on_rooms(geo_enc, obs_mod, val_rooms, device, n_samples=args.val_samples, seed=999)
    print(
        f"  [Step 0 Omni Physics Skeleton — VAL {len(val_rooms)} rooms] "
        f"RegNLL={init_val['reg_nll_1m']:.3f} (FixZ={init_val['reg_nll_fixz']:.3f}) | "
        f"P<1m={init_val['p_1m']*100:.1f}% | Top1={init_val['top1_hit']*100:.1f}% | Top3={init_val['top3_hit']*100:.1f}% | "
        f"Cross4={init_val['cross4_acc']*100:.1f}% | MAE={init_val['mae_a_db']:.2f}dB | Cov90={init_val['cov90']*100:.1f}%",
        flush=True,
    )

    total_s12 = args.steps_s1 + args.steps_s2
    total_steps = total_s12 + args.steps_s3
    params = list(geo_enc.parameters()) + list(obs_mod.parameters())
    opt = torch.optim.AdamW([
        {"params": list(geo_enc.parameters()), "lr": args.lr_geo, "weight_decay": args.wd_geo},
        {"params": list(obs_mod.parameters()), "lr": args.lr_obs, "weight_decay": args.wd_obs},
    ])

    def lr_lambda(step: int) -> float:
        warmup = min(180, max(10, args.steps_s1 // 3))
        if step < warmup:
            return float(step + 1) / float(warmup)
        if step < total_s12:
            prog = float(step - warmup) / float(max(1, total_s12 - warmup))
            return 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog))
        # Stage 3 gentle cosine decay from 6e-5 -> 2e-5
        prog3 = float(step - total_s12) / float(max(1, args.steps_s3))
        return 0.067 + 0.133 * 0.5 * (1.0 + math.cos(math.pi * prog3))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_score = 1e9
    best_state = None
    ema_geo = {k: v.detach().clone() for k, v in geo_enc.state_dict().items()} if args.ema_decay > 0.0 else None
    ema_obs = {k: v.detach().clone() for k, v in obs_mod.state_dict().items()} if args.ema_decay > 0.0 else None
    t_train = time.perf_counter()

    def _update_ema() -> None:
        if ema_geo is None or ema_obs is None:
            return
        d = float(args.ema_decay)
        with torch.no_grad():
            for k, v in geo_enc.state_dict().items():
                if v.is_floating_point():
                    ema_geo[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
                else:
                    ema_geo[k].copy_(v)
            for k, v in obs_mod.state_dict().items():
                if v.is_floating_point():
                    ema_obs[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
                else:
                    ema_obs[k].copy_(v)

    def _eval_with_ema() -> Dict[str, object]:
        if ema_geo is None or ema_obs is None:
            return evaluate_v3_omni_on_rooms(geo_enc, obs_mod, val_rooms, device, n_samples=args.val_samples, seed=999)
        sav_g = {k: v.detach().clone() for k, v in geo_enc.state_dict().items()}
        sav_o = {k: v.detach().clone() for k, v in obs_mod.state_dict().items()}
        geo_enc.load_state_dict(ema_geo)
        obs_mod.load_state_dict(ema_obs)
        vm = evaluate_v3_omni_on_rooms(geo_enc, obs_mod, val_rooms, device, n_samples=args.val_samples, seed=999)
        geo_enc.load_state_dict(sav_g)
        obs_mod.load_state_dict(sav_o)
        return vm

    def _run_stage(ds: TrajectoryOmniDataset, step_start: int, n_steps: int, stage_name: str) -> None:
        nonlocal best_score, best_state
        if n_steps <= 0:
            return
        loader = DataLoader(
            ds, batch_size=args.batch_size, num_workers=args.workers,
            prefetch_factor=2, persistent_workers=True, pin_memory=True,
        )
        running: Dict[str, List[float]] = {k: [] for k in ["loss", "L_gen", "L_rank", "L_rad", "L_cross"]}
        for local_i, batch in enumerate(loader, start=1):
            if local_i > n_steps:
                break
            step = step_start + local_i
            geo_enc.train()
            obs_mod.train()
            batch_d = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            if step <= args.steps_s1:
                # Stage 1: gentle ranking ramp-in while warming up physics residual & calibrated sigma
                rw = min(0.20, 0.30 * args.rank_weight_s2)
                radw = min(0.06, 0.40 * args.radial_weight_s2)
                cw = min(0.10, 0.50 * args.cross_weight_s2)
            else:
                rw, radw, cw = args.rank_weight_s2, args.radial_weight_s2, args.cross_weight_s2

            out = forward_v3_omni_batch(geo_enc, obs_mod, batch_d, amp_enabled=torch.cuda.is_available())
            loss, tr_m = compute_v3_omni_losses(
                out, batch_d,
                rank_weight=rw, radial_weight=radw, cross_weight=cw,
                rank_temp=args.rank_temp, nu=5.0,
                gen_weight=args.gen_weight, ang_weight=args.ang_weight,
                spa_weight=args.spa_weight, mode_weight=args.mode_weight,
                sig_rk_grad=args.sig_rk_grad,
                clean_outage=args.clean_outage,
                prefix_rank_weight=args.prefix_rank_weight,
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            _update_ema()

            for k in running:
                running[k].append(tr_m[k])

            if (step % args.eval_every == 0) or (local_i == n_steps):
                val_m = _eval_with_ema()
                elapsed = time.perf_counter() - t_train
                print(
                    f"  [Stg {stage_name}] step {step:4d}/{total_steps} ({elapsed:5.1f}s) | "
                    f"tr={np.mean(running['loss']):.3f} (gen={np.mean(running['L_gen']):.2f}, rk={np.mean(running['L_rank']):.2f}, rad={np.mean(running['L_rad']):.2f}) | "
                    f"VAL: RegNLL={val_m['reg_nll_1m']:.3f} (FixZ={val_m['reg_nll_fixz']:.3f}), "
                    f"P<1m={val_m['p_1m']*100:4.1f}%, Top1={val_m['top1_hit']*100:4.1f}%, Top3={val_m['top3_hit']*100:4.1f}%, "
                    f"X4={val_m['cross4_acc']*100:4.1f}%, MAE={val_m['mae_valid_db']:.2f}dB, "
                    f"sig=[{val_m.get('sig_gt_m0',0):.1f},{val_m.get('sig_gt_m1',0):.1f},{val_m.get('sig_gt_m2',0):.1f}], "
                    f"Cov90={val_m['cov90']*100:.1f}%",
                    flush=True,
                )
                for k in running:
                    running[k].clear()

                sel_score = (
                    float(val_m["reg_nll_1m"])
                    - 0.25 * float(val_m["top1_hit"])
                    - 0.20 * float(val_m["p_1m"])
                    + 0.04 * float(val_m["mae_valid_db"])
                )
                if sel_score < best_score:
                    best_score = sel_score
                    src_g = ema_geo if ema_geo is not None else geo_enc.state_dict()
                    src_o = ema_obs if ema_obs is not None else obs_mod.state_dict()
                    best_state = {
                        "geo_enc": {k: v.detach().cpu().clone() for k, v in src_g.items()},
                        "obs_mod": {k: v.detach().cpu().clone() for k, v in src_o.items()},
                        "step": step,
                        "val_metrics": val_m,
                    }

    # Stages 1 & 2: General + Ranking training
    ds_s12 = TrajectoryOmniDataset(
        train_rooms, augment=True, terminal_boost=False, seed=202603,
        samples_per_epoch=total_s12 * args.batch_size + 512,
        rx_delta_std=args.rx_delta_std,
        partial_angle_aug=args.partial_angle_aug,
    )
    _run_stage(ds_s12, 0, total_s12, "1-2")

    # Stage 3: Terminal + Pass-By boosted fine-tuning (restore best S1-2 weights first if Stage 2 overfit slightly)
    if args.steps_s3 > 0:
        assert best_state is not None
        geo_enc.load_state_dict(best_state["geo_enc"])
        obs_mod.load_state_dict(best_state["obs_mod"])
        ds_s3 = TrajectoryOmniDataset(
            train_rooms, augment=True, terminal_boost=True, seed=202609,
            samples_per_epoch=args.steps_s3 * args.batch_size + 512,
            rx_delta_std=args.rx_delta_std,
            partial_angle_aug=args.partial_angle_aug,
        )
        _run_stage(ds_s3, total_s12, args.steps_s3, "3-T")

    # Stage 4: Restore best validation checkpoint (or final Stage-3 EMA if --use-final-s3) & calibrate uncertainty scales on Val rooms!
    assert best_state is not None
    if args.use_final_s3 and args.steps_s3 > 0:
        src_g = ema_geo if ema_geo is not None else geo_enc.state_dict()
        src_o = ema_obs if ema_obs is not None else obs_mod.state_dict()
        geo_enc.load_state_dict(src_g)
        obs_mod.load_state_dict(src_o)
        best_state["step"] = total_steps
    else:
        geo_enc.load_state_dict(best_state["geo_enc"])
        obs_mod.load_state_dict(best_state["obs_mod"])
    val_best = evaluate_v3_omni_on_rooms(geo_enc, obs_mod, val_rooms, device, n_samples=args.val_samples, seed=1234)
    raw_scales = np.asarray(val_best["recommended_mode_scales"], dtype=np.float32)
    best_alpha, best_cal_nll, mode_scales, val_cal = 0.0, float(val_best["reg_nll_1m"]), np.ones(4, dtype=np.float32), val_best
    if args.uniform_stage4_cal:
        cand_list = [np.full(4, s, dtype=np.float32) for s in (0.65, 0.72, 0.80, 0.88, 0.95, 1.00, 1.08)]
        best_obj = float(val_best["reg_nll_1m"]) + 0.35 * abs(float(val_best["cov90_valid"]) - 0.90)
        for cand_sc in cand_list:
            vc = evaluate_v3_omni_on_rooms(geo_enc, obs_mod, val_rooms, device, n_samples=args.val_samples, seed=1234, mode_sigma_scales=cand_sc)
            obj = float(vc["reg_nll_1m"]) + 0.35 * abs(float(vc["cov90_valid"]) - 0.90)
            if obj < best_obj:
                best_obj = obj
                mode_scales = cand_sc
                val_cal = vc
    else:
        cand_list = [(1.0 - a) * np.ones(4, dtype=np.float32) + a * raw_scales for a in (0.0, 0.35, 0.65, 1.0)]
        for idx_c, cand_sc in enumerate(cand_list):
            vc = evaluate_v3_omni_on_rooms(geo_enc, obs_mod, val_rooms, device, n_samples=args.val_samples, seed=1234, mode_sigma_scales=cand_sc)
            if float(vc["reg_nll_1m"]) <= best_cal_nll + 0.02 and abs(float(vc["cov90_valid"]) - 0.90) <= abs(float(val_cal["cov90_valid"]) - 0.90) + 0.04:
                if float(vc["reg_nll_1m"]) < best_cal_nll or idx_c > best_alpha:
                    best_alpha = idx_c
                    best_cal_nll = float(vc["reg_nll_1m"])
                    mode_scales = cand_sc
                    val_cal = vc
    print(
        f"\n=== Stage 4 Validation Calibration (Best ckpt step {best_state['step']}) ===\n"
        f"  Per-mode sigma scales: {[round(float(x), 3) for x in mode_scales]}\n"
        f"  VAL pre-cal  Cov90={val_best['cov90']*100:.1f}% (m0={val_best['cov90_m0']*100:.1f}%, m1={val_best['cov90_m1']*100:.1f}%, m2={val_best['cov90_m2']*100:.1f}%, m3={val_best['cov90_m3']*100:.1f}%)\n"
        f"  VAL post-cal Cov90={val_cal['cov90']*100:.1f}% (m0={val_cal['cov90_m0']*100:.1f}%, m1={val_cal['cov90_m1']*100:.1f}%, m2={val_cal['cov90_m2']*100:.1f}%, m3={val_cal['cov90_m3']*100:.1f}%) | "
        f"RegNLL={val_cal['reg_nll_1m']:.3f} (FixZ={val_cal['reg_nll_fixz']:.3f}), Top1={val_cal['top1_hit']*100:.1f}%",
        flush=True,
    )

    test_m: Dict[str, object] = {}
    if not args.skip_test_eval:
        # Unseen Test Rooms (split into standard vs hard if present!)
        test_m = evaluate_v3_omni_on_rooms(geo_enc, obs_mod, test_rooms, device, n_samples=max(320, args.val_samples), seed=2027, mode_sigma_scales=mode_scales)
        print(
            f"\n=== [UNSEEN OMNI TEST — {len(test_rooms)} Rooms] ===\n"
            f"  RegNLL={test_m['reg_nll_1m']:.3f} (FixZ={test_m['reg_nll_fixz']:.3f}) | P<1m={test_m['p_1m']*100:.1f}% | "
            f"Top1={test_m['top1_hit']*100:.1f}% | Top3={test_m['top3_hit']*100:.1f}% | "
            f"Cross4={test_m['cross4_acc']*100:.1f}% | MAE_A={test_m['mae_a_db']:.2f}dB | MAE_v={test_m['mae_valid_db']:.2f}dB | Cov90={test_m['cov90']*100:.1f}%",
            flush=True,
        )
        std_test = [r for r in test_rooms if int(r["room_id"]) < 100]
        hard_test = [r for r in test_rooms if int(r["room_id"]) >= 100]
        if std_test and hard_test:
            tm_s = evaluate_v3_omni_on_rooms(geo_enc, obs_mod, std_test, device, n_samples=240, seed=2028, mode_sigma_scales=mode_scales)
            tm_h = evaluate_v3_omni_on_rooms(geo_enc, obs_mod, hard_test, device, n_samples=240, seed=2029, mode_sigma_scales=mode_scales)
            print(
                f"  [UNSEEN STD  ({len(std_test):2d} rooms)] RegNLL={tm_s['reg_nll_1m']:.3f} | P<1m={tm_s['p_1m']*100:.1f}% | Top1={tm_s['top1_hit']*100:.1f}% | X4={tm_s['cross4_acc']*100:.1f}% | MAE_v={tm_s['mae_valid_db']:.2f}dB\n"
                f"  [UNSEEN HARD ({len(hard_test):2d} rooms)] RegNLL={tm_h['reg_nll_1m']:.3f} | P<1m={tm_h['p_1m']*100:.1f}% | Top1={tm_h['top1_hit']*100:.1f}% | X4={tm_h['cross4_acc']*100:.1f}% | MAE_v={tm_h['mae_valid_db']:.2f}dB",
                flush=True,
            )

    print("\n=== Training Module 3: RFReliabilityEncoder on Omni Complex Paths ===", flush=True)
    rf_enc, rf_metrics = train_rf_reliability_v2(train_rooms, val_rooms, device, n_steps=args.steps_rf)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / args.ckpt_name
    torch.save({
        "geo_encoder": geo_enc.state_dict(),
        "observation_model_v3_omni": obs_mod.state_dict(),
        "rf_encoder_v3_omni": rf_enc.state_dict(),
        "cfg": {
            "geometry_encoder": geo_enc.cfg,
            "observation_model_v3_omni": obs_mod.cfg,
            "rf_encoder_v3_omni": rf_enc.cfg,
        },
        "physics_config_hash": phys_spec["physics_config_hash"],
        "dataset_manifest_hash": ds_hash,
        "tx_pattern": "iso",
        "rx_pattern": "dual_staggered_ht5",
        "z_nodes_m": Z_NODES_OMNI.tolist(),
        "z_prior_weights": Z_PRIOR_OMNI.tolist(),
        "mode_sigma_scales": mode_scales.tolist(),
        "best_step": best_state["step"],
        "init_val_metrics": init_val,
        "val_metrics_calibrated": val_cal,
        "test_metrics_calibrated": test_m,
        "rf_encoder_metrics": rf_metrics,
    }, ckpt_path)

    print("\n=== Exporting V3-Omni Static-Shape ONNX (opset 13) & ONNXRuntime Parity Check ===", flush=True)
    onnx_rep = export_v3_omni_onnx(geo_enc, obs_mod, rf_enc, deploy_dir=deploy_dir)
    tot_params = 0
    for name, info in onnx_rep.items():
        tot_params += int(info["params"])
        print(f"  {name:28s}.onnx | params={info['params']:7,} | size={info['kb']:6.1f} KB | max_diff={info['max_diff']:.2e} | CPU={info['cpu_ms']:.2f} ms")
    print(f"  TOTAL V3-Omni deployed params: {tot_params:,} (~{tot_params * 2 / 1e6:.2f} MB FP16)", flush=True)

    manifest = {
        "version": "v3_omni",
        "profile_name": "omni_iso_h",
        "tx_pattern": "iso",
        "tx_polarization": "H",
        "rx_pattern": "dual_staggered_ht5",
        "rx_polarization": "H",
        "feature_version": OMNI_FEATURE_VERSION,
        "input_features": OMNI_INPUT_DIM,
        "height_nodes": OMNI_HEIGHT_NODES,
        "z_nodes_m": Z_NODES_OMNI.tolist(),
        "z_prior_weights": Z_PRIOR_OMNI.tolist(),
        "extent_m": 16.0,
        "physics_config_hash": phys_spec["physics_config_hash"],
        "dataset_manifest_hash": ds_hash,
        "mode_sigma_scales": mode_scales.tolist(),
        "onnx_files": {
            "geometry_encoder": "geometry_encoder_v3_omni.onnx",
            "observation_model": "observation_model_v3_omni.onnx",
            "rf_encoder": "rf_encoder_v3_omni.onnx",
        },
        "onnx_modules": onnx_rep,
        "init_physics_val": init_val,
        "val_calibrated": val_cal,
        "test_calibrated": test_m,
        "rf_encoder": rf_metrics,
    }
    (deploy_dir / "manifest_v3_omni.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (CKPT_DIR / args.summary_name).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved V3-Omni checkpoint to {ckpt_path} and ONNX manifest to {deploy_dir / 'manifest_v3_omni.json'}!", flush=True)


if __name__ == "__main__":
    main()
