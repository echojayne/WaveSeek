"""Train the 3-Module Spatial EM World Model on the Dense (<0.1 m) 48-Room Sionna RT Dataset,
and export static-shape Jetson-Xavier-NX-ready ONNX models (`opset 13`).

Exploits the dense <0.1 m hexagonal lattice (~2M positions, ~45M directional observations):
- Strict room-level isolation: train=rooms 0..33 (34 rooms), val=34..39 (6 rooms), test=40..47 (8 rooms).
- Explicitly mines & oversamples DOORWAY LOS/NLOS transition boundaries + 0.095 m Mecanum micro-shift
  fading pairs so the World Model learns sharp doorway transitions and lambda/2 anti-fading!
- Zero absolute power dependence: unknown TX power P0 randomized +-20 dB and analytically marginalized.
- Exports `deployment/rf_encoder.onnx`, `deployment/map_update.onnx`, `deployment/observation_model.onnx`.
"""

from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.em_features import (
    build_rf_stamp_numpy,
    extract_candidate_features_numpy,
    recompute_geo_clearance,
)
from models.em_world_model import (
    EMObservationModel,
    RFTemporalEncoder,
    SpatialEMMapUpdater,
    count_parameters,
    sample_em_features_torch,
)
from sim.antenna_ht5 import ht5_field_amp_numpy
from sim.propagation_sionna import C_LIGHT, DualAntennaGeometry, compute_dual_rx_poses
from sim.receiver_b210 import B210PSDReceiver

DATA_DIR = ROOT / "data" / "dataset_48rooms_dense"
CKPT_DIR = ROOT / "data" / "checkpoints"
DEPLOY_DIR = ROOT / "deployment"


def load_dense_worlds(split: str) -> List[Dict]:
    """Load dense (<0.1m) room archives into RAM and pre-index doorway/shadow transition cells."""
    paths = sorted((DATA_DIR / split).glob("room_*.npz"))
    worlds: List[Dict] = []

    for p in paths:
        d = np.load(p, allow_pickle=False)
        geo = d["geo_grid"].astype(np.float32)            # (4, 64, 64)
        extent = float(d["grid_extent_m"])
        rx_xy = d["rx_xy"].astype(np.float32)             # (N_pos, 2) shared dense <0.1m hex grid!
        angles = d["sweep_angles_cw"].astype(np.float32)  # (24,)
        tx_poses = d["tx_poses"].astype(np.float32)       # (n_tx, 4)
        ga_all = d["gain_a_db"]                           # (n_tx, N_pos, 24) float16
        gb_all = d["gain_b_db"]                           # (n_tx, N_pos, 24) float16
        dm_all = d["dom_mode"]                            # (n_tx, N_pos, 24) int8
        los_all = d["has_los_pos"]                        # (n_tx, N_pos) bool
        sub_idx = d["path_sub_idx"].astype(np.int32)      # (n_sub,)

        # Build fast KD-tree once per room to identify adjacent <0.18m neighbors (micro-shifts + doorways!)
        tree = cKDTree(rx_xy)
        # Query 6 nearest hex neighbors for every point (takes ~4 ms per room!)
        _, nbrs = tree.query(rx_xy, k=min(7, len(rx_xy)))
        nbrs_6 = nbrs[:, 1:]  # (N_pos, 6)

        n_tx = len(tx_poses)
        for t_idx in range(n_tx):
            los_vec = los_all[t_idx]  # (N_pos,)
            # Boundary / doorway transition positions: points whose 6 hex neighbors (<0.1m away!)
            # contain BOTH LOS and NLOS cells!
            nbr_los = los_vec[nbrs_6]
            is_boundary = np.any(nbr_los != los_vec[:, None], axis=1)
            boundary_idx = np.flatnonzero(is_boundary).astype(np.int32)

            # High fading-gradient positions: adjacent <0.1m neighbor differs by >= 6 dB in peak gain!
            peak_a = np.max(ga_all[t_idx].astype(np.float32), axis=1)
            nbr_diff = np.max(np.abs(peak_a[nbrs_6] - peak_a[:, None]), axis=1)
            fade_idx = np.flatnonzero(nbr_diff >= 6.0).astype(np.int32)

            hard_idx = np.unique(np.concatenate([boundary_idx, fade_idx])) if (len(boundary_idx) + len(fade_idx) > 0) else np.arange(len(rx_xy), dtype=np.int32)

            worlds.append({
                "room_id": int(d["room_id"]),
                "geo_grid": geo,
                "extent_m": extent,
                "rx_xy": rx_xy,
                "nbrs_6": nbrs_6.astype(np.int32),
                "angles": angles,
                "tx_pose": tx_poses[t_idx],
                "gain_a": ga_all[t_idx],      # (N_pos, 24) float16 (tiny RAM!)
                "gain_b": gb_all[t_idx],      # (N_pos, 24) float16
                "dom_mode": dm_all[t_idx],    # (N_pos, 24) int8
                "hard_idx": hard_idx,         # doorway transitions + >6dB micro-shift fades!
                "sub_idx": sub_idx,
                "path_a_re": d["path_a_re"][t_idx],
                "path_a_im": d["path_a_im"][t_idx],
                "path_tau": d["path_tau"][t_idx],
                "path_theta": d["path_theta"][t_idx],
                "path_phi": d["path_phi"][t_idx],
                "path_mode": d["path_mode"][t_idx],
            })
    return worlds


def _apply_d4_transform(
    geo: np.ndarray,           # (4, 64, 64) indexed [ch, ix, iy]
    rx_xy: np.ndarray,         # (M, 2)
    tx_x: float,
    tx_y: float,
    angles_cw: np.ndarray,     # (A,)
    tx_phi_cw: float,
    extent: float,
    rot_k: int,
    flip_x: bool,
) -> Tuple[np.ndarray, np.ndarray, float, float, np.ndarray, float]:
    """Apply exact isometric D4 symmetry (reflection + 90-deg rotations) to 2D room, poses, and CW angles."""
    g = geo.copy()
    pts = rx_xy.copy()
    txp = np.array([tx_x, tx_y], dtype=np.float32)
    angs = angles_cw.copy()
    tphi = float(tx_phi_cw)

    # 1. Optional flip across X (x -> extent - x): CCW angle a -> 180 - a => CW angle c -> 180 - c
    if flip_x:
        g = g[:, ::-1, :].copy()
        pts[:, 0] = extent - pts[:, 0]
        txp[0] = extent - txp[0]
        angs = (((180.0 - angs) + 180.0) % 360.0) - 180.0
        tphi = (((180.0 - tphi) + 180.0) % 360.0) - 180.0

    # 2. Apply rot_k * 90-deg CW rotation around center (E/2, E/2):
    # (x, y) -> (y, E - x) is CW 90 deg; for grid indexed [ch, ix, iy],
    # np.rot90(g, k=-1, axes=(1, 2)) maps (ix, iy) -> (iy, G-1-ix), matching (y, E - x) EXACTLY!
    for _ in range(rot_k % 4):
        g = np.rot90(g, k=-1, axes=(1, 2)).copy()
        new_x = pts[:, 1].copy()
        new_y = extent - pts[:, 0].copy()
        pts[:, 0], pts[:, 1] = new_x, new_y
        txp = np.array([txp[1], extent - txp[0]], dtype=np.float32)
        angs = (((angs + 90.0) + 180.0) % 360.0) - 180.0
        tphi = (((tphi + 90.0) + 180.0) % 360.0) - 180.0

    return g, pts, float(txp[0]), float(txp[1]), angs, tphi


def sample_dense_spatial_batch(
    worlds: List[Dict],
    batch_size: int,
    n_queries: int,
    rng: np.random.Generator,
    device: torch.device,
    augment: bool = True,
) -> Dict[str, torch.Tensor]:
    """Sample a training/eval batch exploiting dense <0.1m doorway transitions, micro-shifts, and D4 augmentation."""
    B = batch_size
    geos = np.zeros((B, 4, 64, 64), dtype=np.float32)
    stamps1 = np.zeros((B, 8, 64, 64), dtype=np.float32)
    stamps2 = np.zeros((B, 8, 64, 64), dtype=np.float32)

    geom_ray = np.zeros((B, n_queries, 30), dtype=np.float32)
    idx_rx = np.zeros((B, n_queries, 2), dtype=np.int64)
    idx_tx = np.zeros((B, n_queries, 2), dtype=np.int64)
    idx_rb = np.zeros((B, n_queries, 2), dtype=np.int64)
    idx_tb = np.zeros((B, n_queries, 2), dtype=np.int64)
    tgt_res = np.zeros((B, n_queries, 2), dtype=np.float32)
    tgt_mode = np.zeros((B, n_queries), dtype=np.int64)
    dummy_em = np.zeros((16, 64, 64), dtype=np.float32)

    for b in range(B):
        w = worlds[int(rng.integers(0, len(worlds)))]
        extent = w["extent_m"]
        res = extent / 64.0
        tx_x, tx_y, _, tx_phi = w["tx_pose"]
        if augment:
            rot_k = int(rng.integers(0, 4))
            flip_x = bool(rng.integers(0, 2))
            geo, rx_xy, tx_x, tx_y, angles, tx_phi = _apply_d4_transform(
                w["geo_grid"], w["rx_xy"], float(tx_x), float(tx_y), w["angles"], float(tx_phi), extent, rot_k, flip_x
            )
        else:
            geo = w["geo_grid"].copy()
            rx_xy = w["rx_xy"]
            angles = w["angles"]

        n_pos = len(rx_xy)
        n_ang = len(angles)

        # Build a realistic contiguous exploration walk (with Mecanum micro-shifts!) along the <0.1m hex lattice
        n_walk = int(rng.integers(14, 36))
        cur = int(rng.integers(0, n_pos))
        walk = [cur]
        for step_i in range(n_walk - 1):
            nbrs = w["nbrs_6"][cur]
            if step_i % 5 == 0:
                for _ in range(4):
                    cur = int(w["nbrs_6"][cur][int(rng.integers(0, len(nbrs)))])
            else:
                cur = int(nbrs[int(rng.integers(0, len(nbrs)))])
            walk.append(cur)
        vis_idx = np.asarray(walk, dtype=np.int32)
        mid = max(4, len(vis_idx) // 2)

        if rng.random() < 0.65:
            xs = (np.arange(64, dtype=np.float32) + 0.5) * res
            XX, YY = np.meshgrid(xs, xs, indexing="ij")
            vis_pts = rx_xy[vis_idx[::2]]
            min_d = np.min(
                np.hypot(XX[:, :, None] - vis_pts[None, None, :, 0], YY[:, :, None] - vis_pts[None, None, :, 1]),
                axis=-1,
            )
            unseen = min_d > float(rng.uniform(4.5, 9.0))
            geo[0, unseen] = 0.0
            geo[1, unseen] = 0.0
            geo[3, unseen] = 1.0
            geo = recompute_geo_clearance(geo, extent_m=extent)

        p0_rand = float(rng.uniform(-20.0, 20.0))
        rfb_rand = float(rng.uniform(-5.0, 5.0))

        def make_stamp(pos_indices: np.ndarray) -> np.ndarray:
            ox, oy, oang, oca, ocb = [], [], [], [], []
            for pi in pos_indices:
                a_sel = rng.choice(n_ang, size=3, replace=False)
                for ai in a_sel:
                    ox.append(rx_xy[pi, 0])
                    oy.append(rx_xy[pi, 1])
                    oang.append(angles[ai])
                    ca = float(w["gain_a"][pi, ai]) + 82.5 + p0_rand + float(rng.normal(0.0, 1.0))
                    cb = float(w["gain_b"][pi, ai]) + 82.5 + p0_rand - 17.5 + rfb_rand + float(rng.normal(0.0, 1.0))
                    oca.append(ca)
                    ocb.append(cb)
            return build_rf_stamp_numpy(
                np.stack([ox, oy], axis=-1).astype(np.float32),
                np.asarray(oang, dtype=np.float32),
                np.asarray(oca, dtype=np.float32),
                np.asarray(ocb, dtype=np.float32),
                geo, grid_size=64, extent_m=extent,
            )

        geos[b] = geo
        stamps1[b] = make_stamp(vis_idx[:mid])
        stamps2[b] = make_stamp(vis_idx)

        n_hard_pairs = int(0.35 * n_queries) // 2
        n_hard = 2 * n_hard_pairs
        n_unif = n_queries - n_hard

        hard_pool = w["hard_idx"]
        h_p0 = rng.choice(hard_pool, size=n_hard_pairs, replace=(len(hard_pool) < n_hard_pairs))
        h_p1 = np.array([w["nbrs_6"][pi][int(rng.integers(0, w["nbrs_6"].shape[1]))] for pi in h_p0], dtype=np.int32)
        u_p = rng.integers(0, n_pos, size=n_unif, dtype=np.int32)

        q_pos = np.concatenate([h_p0, h_p1, u_p])
        a_hard = rng.integers(0, n_ang, size=n_hard_pairs, dtype=np.int32)
        a_unif = rng.integers(0, n_ang, size=n_unif, dtype=np.int32)
        q_ang = np.concatenate([a_hard, a_hard, a_unif])

        q_rx_xy = rx_xy[q_pos]
        q_ang_cw = angles[q_ang]
        q_tx_xy = np.broadcast_to(np.array([[tx_x, tx_y]], np.float32), (n_queries, 2))
        q_tx_phi = np.full(n_queries, tx_phi, dtype=np.float32)

        feat64, base_a, base_b = extract_candidate_features_numpy(
            dummy_em, geo, q_rx_xy, q_ang_cw, q_tx_xy, q_tx_phi, extent_m=extent
        )
        geom_ray[b] = feat64[:, :30]

        ix_r = np.clip(np.floor(q_rx_xy[:, 0] / res).astype(np.int64), 0, 63)
        iy_r = np.clip(np.floor(q_rx_xy[:, 1] / res).astype(np.int64), 0, 63)
        ix_t = np.clip(np.floor(q_tx_xy[:, 0] / res).astype(np.int64), 0, 63)
        iy_t = np.clip(np.floor(q_tx_xy[:, 1] / res).astype(np.int64), 0, 63)
        yaw_a_ccw = -np.deg2rad(q_ang_cw)
        yaw_t_ccw = -np.deg2rad(q_tx_phi)
        ix_rb_i = np.clip(np.floor((q_rx_xy[:, 0] + 2.0 * np.cos(yaw_a_ccw)) / res).astype(np.int64), 0, 63)
        iy_rb_i = np.clip(np.floor((q_rx_xy[:, 1] + 2.0 * np.sin(yaw_a_ccw)) / res).astype(np.int64), 0, 63)
        ix_tb_i = np.clip(np.floor((q_tx_xy[:, 0] + 2.0 * np.cos(yaw_t_ccw)) / res).astype(np.int64), 0, 63)
        iy_tb_i = np.clip(np.floor((q_tx_xy[:, 1] + 2.0 * np.sin(yaw_t_ccw)) / res).astype(np.int64), 0, 63)

        idx_rx[b] = np.stack([ix_r, iy_r], axis=-1)
        idx_tx[b] = np.stack([ix_t, iy_t], axis=-1)
        idx_rb[b] = np.stack([ix_rb_i, iy_rb_i], axis=-1)
        idx_tb[b] = np.stack([ix_tb_i, iy_tb_i], axis=-1)

        ga_q = w["gain_a"][q_pos, q_ang].astype(np.float32)
        gb_q = w["gain_b"][q_pos, q_ang].astype(np.float32)
        # Residual over smooth FSPL (clamped [-50, +30] dB)
        tgt_res[b, :, 0] = np.clip(ga_q - base_a, -50.0, 30.0)
        tgt_res[b, :, 1] = np.clip(gb_q - base_b, -50.0, 30.0)
        tgt_mode[b] = w["dom_mode"][q_pos, q_ang].astype(np.int64)

    return {
        "geo": torch.from_numpy(geos).to(device),
        "stamp1": torch.from_numpy(stamps1).to(device),
        "stamp2": torch.from_numpy(stamps2).to(device),
        "geom_ray": torch.from_numpy(geom_ray).to(device),
        "idx_rx": torch.from_numpy(idx_rx).to(device),
        "idx_tx": torch.from_numpy(idx_tx).to(device),
        "idx_rb": torch.from_numpy(idx_rb).to(device),
        "idx_tb": torch.from_numpy(idx_tb).to(device),
        "tgt_res": torch.from_numpy(tgt_res).to(device),
        "tgt_mode": torch.from_numpy(tgt_mode).to(device),
    }


def synthesize_psd_sequence_batch(
    worlds: List[Dict],
    batch_size: int,
    rng: np.random.Generator,
    device: torch.device,
    receiver: B210PSDReceiver,
) -> Dict[str, torch.Tensor]:
    """Synthesize 16-frame dual-channel 216-bin SNR-normalized B210 PSD sweeps from saved stratified paths."""
    B, T = batch_size, 16
    psd_seq = np.zeros((B, T, 2, 216), dtype=np.float32)
    aux_seq = np.zeros((B, T, 16), dtype=np.float32)
    tgt_mode = np.zeros(B, dtype=np.int64)
    tgt_qual = np.zeros((B, 2), dtype=np.float32)

    geom = DualAntennaGeometry()
    z_mid = 0.5 * (geom.rf_a_height_m + geom.rf_b_height_m)
    k0 = 2.0 * math.pi / (C_LIGHT / 3.0e9)
    sig_freqs_86 = receiver.freqs_offset_hz[receiver.sig_mask]
    sig_freqs_16 = np.linspace(sig_freqs_86[0], sig_freqs_86[-1], 16)

    for b in range(B):
        w = worlds[int(rng.integers(0, len(worlds)))]
        n_sub = len(w["sub_idx"])
        si = int(rng.integers(0, n_sub))
        g_pi = int(w["sub_idx"][si])
        px, py = float(w["rx_xy"][g_pi, 0]), float(w["rx_xy"][g_pi, 1])

        a_c = w["path_a_re"][si] + 1j * w["path_a_im"][si]
        valid = np.abs(a_c) > 0.0
        a_c = a_c[valid]
        tau = w["path_tau"][si][valid].astype(np.float64)
        th = w["path_theta"][si][valid]
        ph = w["path_phi"][si][valid]
        md = w["path_mode"][si][valid]

        receiver.reset_episode_randomization(
            p0_range_db=(-20.0, 20.0), noise_jitter_db=4.0, rf_b_offset_jitter_db=6.0, randomize=True
        )
        step_deg = float(rng.choice([-12.5, -5.7, 5.7, 12.5]))
        ang0 = float(rng.uniform(-120.0, 140.0))
        angles_t = [((ang0 + t * step_deg + 180.0) % 360.0) - 180.0 for t in range(T)]

        sin_t = np.sin(th) if len(a_c) > 0 else np.zeros(0)
        ux = sin_t * np.cos(ph) if len(a_c) > 0 else np.zeros(0)
        uy = sin_t * np.sin(ph) if len(a_c) > 0 else np.zeros(0)
        uz = np.cos(th) if len(a_c) > 0 else np.zeros(0)
        phase_f = np.exp(-1j * 2.0 * math.pi * tau[:, None] * sig_freqs_16[None, :]) if len(a_c) > 0 else None
        pivot = np.array([px, py, z_mid], dtype=np.float32)

        ca_list, cb_list = [], []
        last_mode = 3
        for t in range(T):
            ang_cw = angles_t[t]
            if len(a_c) == 0:
                h_a = np.zeros(16, dtype=np.complex64)
                h_b = np.zeros(16, dtype=np.complex64)
                last_mode = 3
            else:
                pos_a, yaw_a, pos_b, yaw_b = compute_dual_rx_poses(px, py, ang_cw, geom)
                dra, drb = pos_a - pivot, pos_b - pivot
                ga_f = ht5_field_amp_numpy(th, ph - yaw_a)
                gb_f = ht5_field_amp_numpy(th, ph - yaw_b)
                a_ea = a_c * ga_f * np.exp(1j * k0 * (ux * dra[0] + uy * dra[1] + uz * dra[2]))
                a_eb = a_c * gb_f * np.exp(1j * k0 * (ux * drb[0] + uy * drb[1] + uz * drb[2]))
                h_a = (a_ea[:, None] * phase_f).sum(axis=0).astype(np.complex64)
                h_b = (a_eb[:, None] * phase_f).sum(axis=0).astype(np.complex64)
                if t == T - 1:
                    pp = np.abs(a_ea) ** 2
                    last_mode = int(np.argmax([float(np.sum(pp[md == m])) for m in range(4)])) if float(np.max(pp)) > 1e-12 else 3

            frame = receiver.synthesize_psd_frame(h_a, h_b, subcarrier_offsets_hz=sig_freqs_16)
            psd_seq[b, t, 0] = (frame["psd_a_db"] - float(frame["ref_a_db"])) / 25.0
            psd_seq[b, t, 1] = (frame["psd_b_db"] - float(frame["ref_b_db"])) / 25.0
            ca_list.append(float(frame["c_a_db"]))
            cb_list.append(float(frame["c_b_db"]))

        ca_arr = np.asarray(ca_list, dtype=np.float32)
        cb_arr = np.asarray(cb_list, dtype=np.float32)
        ca_mean, ca_std = float(np.mean(ca_arr)), float(np.std(ca_arr) + 1.0)
        cb_mean, cb_std = float(np.mean(cb_arr)), float(np.std(cb_arr) + 1.0)
        ca_max, cb_max = float(np.max(ca_arr)), float(np.max(cb_arr))

        psd_seq[b, :, 0] -= (ca_mean / 25.0)
        psd_seq[b, :, 1] -= (cb_mean / 25.0)

        for t in range(T):
            ang_rad = math.radians(angles_t[t])
            da = ca_arr[t] - (ca_arr[t - 1] if t > 0 else ca_arr[t])
            db = cb_arr[t] - (cb_arr[t - 1] if t > 0 else cb_arr[t])
            aux_seq[b, t] = [
                math.cos(ang_rad), math.sin(ang_rad), step_deg / 15.0,
                (ca_arr[t] - ca_max) / 20.0, (cb_arr[t] - cb_max) / 20.0,
                (ca_arr[t] - ca_mean) / ca_std, (cb_arr[t] - cb_mean) / cb_std,
                da / 10.0, db / 10.0,
                float(ca_arr[t] > 3.0), float(cb_arr[t] > 3.0),
                (ca_arr[t] - cb_arr[t] - (ca_mean - cb_mean)) / 15.0,
                t / float(T - 1), 0.0, 0.0, 0.0,
            ]

        tgt_mode[b] = last_mode
        tgt_qual[b, 0] = 1.0 if ca_arr[-1] > 4.0 else 0.0
        tgt_qual[b, 1] = 1.0 if cb_arr[-1] > 4.0 else 0.0

    return {
        "psd_seq": torch.from_numpy(psd_seq).to(device),
        "aux_seq": torch.from_numpy(aux_seq).to(device),
        "tgt_mode": torch.from_numpy(tgt_mode).to(device),
        "tgt_qual": torch.from_numpy(tgt_qual).to(device),
    }


def evaluate_spatial_world_model(
    map_updater: SpatialEMMapUpdater,
    obs_model: EMObservationModel,
    worlds: List[Dict],
    device: torch.device,
    n_batches: int = 24,
) -> Dict[str, float]:
    map_updater.eval()
    obs_model.eval()
    rng = np.random.default_rng(999)
    nll_l, mae_a_l, mae_b_l, naive_l, mode_l, cov90_l, hard_mae_l = [], [], [], [], [], [], []

    with torch.no_grad():
        for _ in range(n_batches):
            batch = sample_dense_spatial_batch(worlds, batch_size=16, n_queries=192, rng=rng, device=device, augment=False)
            z0 = torch.zeros((16, 16, 64, 64), device=device)
            z1 = map_updater(z0, batch["geo"], batch["stamp1"])
            z2 = map_updater(z1, batch["geo"], batch["stamp2"])
            cand = sample_em_features_torch(z2, batch["geom_ray"], batch["idx_rx"], batch["idx_tx"], batch["idx_rb"], batch["idx_tb"])
            B, Q, D = cand.shape
            dmu, lsig, mlog = obs_model(cand.reshape(B * Q, D))
            dmu = dmu.reshape(B, Q, 2)
            sig = torch.exp(lsig).reshape(B, Q, 2)
            mlog = mlog.reshape(B, Q, 4)

            tgt = batch["tgt_res"]
            err = tgt - dmu
            err_prof = err - err.mean(dim=1, keepdim=True)
            nll = 0.5 * ((err_prof / sig) ** 2 + 2.0 * torch.log(sig)).mean()
            nll_l.append(float(nll.item()))
            mae_a_l.append(float(err_prof[:, :, 0].abs().mean().item()))
            mae_b_l.append(float(err_prof[:, :, 1].abs().mean().item()))
            hard_mae_l.append(float(err_prof[:, :66, 0].abs().mean().item()))

            # Fair comparison vs Phase-1 analytical heuristic: g_rx_a + g_tx - 9.0 * walls (over FSPL!)
            g_rx_tx = batch["geom_ray"][:, :, 15] * 20.0
            trans = batch["geom_ray"][:, :, 27] * 3.0
            naive_pred = g_rx_tx - 9.0 * torch.clamp(trans, 0.0, 2.5)
            naive_err = tgt[:, :, 0] - naive_pred
            naive_err_prof = naive_err - naive_err.mean(dim=1, keepdim=True)
            naive_l.append(float(naive_err_prof.abs().mean().item()))

            cov90_l.append(float((err_prof.abs() <= 1.645 * sig).float().mean().item()))
            mode_l.append(float((mlog.argmax(dim=-1) == batch["tgt_mode"]).float().mean().item()))

    return {
        "nll": float(np.mean(nll_l)),
        "mae_rf_a_db": float(np.mean(mae_a_l)),
        "mae_rf_b_db": float(np.mean(mae_b_l)),
        "hard_doorway_mae_db": float(np.mean(hard_mae_l)),
        "naive_wall_mae_db": float(np.mean(naive_l)),
        "mode_acc": float(np.mean(mode_l)),
        "cov90": float(np.mean(cov90_l)),
    }


def export_and_verify_onnx(
    rf_enc: RFTemporalEncoder,
    map_upd: SpatialEMMapUpdater,
    obs_mod: EMObservationModel,
) -> Dict[str, Dict[str, float]]:
    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
    rf_enc_cpu = rf_enc.eval().cpu()
    map_upd_cpu = map_upd.eval().cpu()
    obs_mod_cpu = obs_mod.eval().cpu()

    report = {}

    p1 = DEPLOY_DIR / "rf_encoder.onnx"
    d_psd, d_aux, d_h0 = torch.randn(1, 16, 2, 216), torch.randn(1, 16, 16), torch.zeros(1, 128)
    torch.onnx.export(
        rf_enc_cpu, (d_psd, d_aux, d_h0), str(p1),
        input_names=["psd_seq", "aux_seq", "h0"],
        output_names=["h_dyn", "mode_logits", "quality_logits"],
        opset_version=13, do_constant_folding=True, dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(p1)))
    sess1 = ort.InferenceSession(str(p1), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        t_out = [x.numpy() for x in rf_enc_cpu(d_psd, d_aux, d_h0)]
    o_out = sess1.run(None, {"psd_seq": d_psd.numpy(), "aux_seq": d_aux.numpy(), "h0": d_h0.numpy()})
    diff1 = max(float(np.max(np.abs(a - b))) for a, b in zip(t_out, o_out))
    t0 = time.perf_counter()
    for _ in range(50):
        sess1.run(None, {"psd_seq": d_psd.numpy(), "aux_seq": d_aux.numpy(), "h0": d_h0.numpy()})
    report["rf_encoder"] = {"params": count_parameters(rf_enc_cpu), "kb": round(p1.stat().st_size / 1024, 1), "max_diff": diff1, "cpu_ms": round((time.perf_counter() - t0) / 50.0 * 1e3, 2)}

    p2 = DEPLOY_DIR / "map_update.onnx"
    d_z, d_geo, d_st = torch.zeros(1, 16, 64, 64), torch.randn(1, 4, 64, 64), torch.randn(1, 8, 64, 64)
    torch.onnx.export(
        map_upd_cpu, (d_z, d_geo, d_st), str(p2),
        input_names=["prev_em_map", "geo_map", "rf_stamp"],
        output_names=["next_em_map"],
        opset_version=13, do_constant_folding=True, dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(p2)))
    sess2 = ort.InferenceSession(str(p2), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        t2 = map_upd_cpu(d_z, d_geo, d_st).numpy()
    o2 = sess2.run(None, {"prev_em_map": d_z.numpy(), "geo_map": d_geo.numpy(), "rf_stamp": d_st.numpy()})[0]
    diff2 = float(np.max(np.abs(t2 - o2)))
    t0 = time.perf_counter()
    for _ in range(30):
        sess2.run(None, {"prev_em_map": d_z.numpy(), "geo_map": d_geo.numpy(), "rf_stamp": d_st.numpy()})
    report["map_update"] = {"params": count_parameters(map_upd_cpu), "kb": round(p2.stat().st_size / 1024, 1), "max_diff": diff2, "cpu_ms": round((time.perf_counter() - t0) / 30.0 * 1e3, 2)}

    p3 = DEPLOY_DIR / "observation_model.onnx"
    d_cand = torch.randn(256, 64)
    torch.onnx.export(
        obs_mod_cpu, (d_cand,), str(p3),
        input_names=["cand_feat"],
        output_names=["delta_mu", "log_sigma", "mode_logits"],
        opset_version=13, do_constant_folding=True, dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(p3)))
    sess3 = ort.InferenceSession(str(p3), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        t3 = [x.numpy() for x in obs_mod_cpu(d_cand)]
    o3 = sess3.run(None, {"cand_feat": d_cand.numpy()})
    diff3 = max(float(np.max(np.abs(a - b))) for a, b in zip(t3, o3))
    t0 = time.perf_counter()
    for _ in range(100):
        sess3.run(None, {"cand_feat": d_cand.numpy()})
    report["observation_model"] = {"params": count_parameters(obs_mod_cpu), "kb": round(p3.stat().st_size / 1024, 1), "max_diff": diff3, "cpu_ms": round((time.perf_counter() - t0) / 100.0 * 1e3, 2)}

    return report


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Spatial EM World Model (Dense <0.1m Dataset) on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    t0 = time.perf_counter()
    train_worlds = load_dense_worlds("train")
    val_worlds = load_dense_worlds("val")
    test_worlds = load_dense_worlds("test")
    n_train_pos = sum(len(w["rx_xy"]) for w in train_worlds)
    n_test_pos = sum(len(w["rx_xy"]) for w in test_worlds)
    print(
        f"Loaded dense (<0.1m) dataset in {time.perf_counter()-t0:.1f}s | "
        f"train={len(train_worlds)} worlds ({n_train_pos:,} pos), val={len(val_worlds)} worlds, "
        f"test={len(test_worlds)} worlds ({n_test_pos:,} pos)"
    )

    rf_enc = RFTemporalEncoder(hidden_dim=128).to(device)
    map_upd = SpatialEMMapUpdater(map_ch=16, geo_ch=4, rf_stamp_ch=8, feat_ch=96).to(device)
    obs_mod = EMObservationModel(in_dim=64, hidden_dim=384).to(device)

    total_params = count_parameters(rf_enc) + count_parameters(map_upd) + count_parameters(obs_mod)
    print(
        f"Model params: rf_enc={count_parameters(rf_enc):,}, map_upd={count_parameters(map_upd):,}, "
        f"obs_mod={count_parameters(obs_mod):,} | TOTAL={total_params:,} ({total_params*2/1e6:.2f} MB FP16)"
    )

    print("\n=== Stage A: Training SpatialEMMapUpdater + EMObservationModel (34 Dense Rooms) ===")
    opt_sp = torch.optim.AdamW(list(map_upd.parameters()) + list(obs_mod.parameters()), lr=1.5e-3, weight_decay=1e-4)
    n_steps_sp = 2000
    sched_sp = torch.optim.lr_scheduler.CosineAnnealingLR(opt_sp, T_max=n_steps_sp, eta_min=1e-4)
    rng = np.random.default_rng(42)

    best_val_nll = 1e9
    best_state = None
    t_train = time.perf_counter()

    for step in range(1, n_steps_sp + 1):
        map_upd.train()
        obs_mod.train()
        batch = sample_dense_spatial_batch(train_worlds, batch_size=24, n_queries=192, rng=rng, device=device, augment=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            z0 = torch.zeros((24, 16, 64, 64), device=device)
            z1 = map_upd(z0, batch["geo"], batch["stamp1"])
            z2 = map_upd(z1, batch["geo"], batch["stamp2"])
            cand = sample_em_features_torch(z2, batch["geom_ray"], batch["idx_rx"], batch["idx_tx"], batch["idx_rb"], batch["idx_tb"])
            B, Q, D = cand.shape
            dmu, lsig, mlog = obs_mod(cand.reshape(B * Q, D))
            dmu = dmu.reshape(B, Q, 2)
            lsig = lsig.reshape(B, Q, 2)
            sig = torch.exp(lsig)
            mlog = mlog.reshape(B, Q, 4)

            err = batch["tgt_res"] - dmu
            err_prof = err - err.mean(dim=1, keepdim=True)
            nu = 4.0
            nll_loss = (0.5 * (nu + 1.0) * torch.log1p((err_prof / sig) ** 2 / nu) + lsig).mean()
            anchor_loss = 0.02 * (err.mean(dim=1) ** 2).mean()
            mode_loss = F.cross_entropy(mlog.reshape(B * Q, 4), batch["tgt_mode"].reshape(B * Q))
            loss = nll_loss + anchor_loss + 0.65 * mode_loss

        opt_sp.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(map_upd.parameters()) + list(obs_mod.parameters()), 1.0)
        opt_sp.step()
        sched_sp.step()

        if step % 250 == 0 or step == 1:
            val_m = evaluate_spatial_world_model(map_upd, obs_mod, val_worlds, device, n_batches=16)
            print(
                f"  step {step:4d}/{n_steps_sp} | loss={loss.item():.3f} | "
                f"VAL(6 unseen): NLL={val_m['nll']:.3f}, MAE_A={val_m['mae_rf_a_db']:.2f}dB "
                f"(doorway/fade={val_m['hard_doorway_mae_db']:.2f}dB vs naive {val_m['naive_wall_mae_db']:.2f}dB), "
                f"ModeAcc={val_m['mode_acc']*100:.1f}%, Cov90={val_m['cov90']*100:.1f}%",
                flush=True,
            )
            if val_m["nll"] < best_val_nll:
                best_val_nll = val_m["nll"]
                best_state = {
                    "map_upd": {k: v.detach().cpu().clone() for k, v in map_upd.state_dict().items()},
                    "obs_mod": {k: v.detach().cpu().clone() for k, v in obs_mod.state_dict().items()},
                }

    map_upd.load_state_dict(best_state["map_upd"])
    obs_mod.load_state_dict(best_state["obs_mod"])
    test_m = evaluate_spatial_world_model(map_upd, obs_mod, test_worlds, device, n_batches=32)
    print(
        f"\n  [UNSEEN TEST — 8 dense rooms] NLL={test_m['nll']:.3f} | "
        f"WorldModel MAE_A={test_m['mae_rf_a_db']:.2f}dB (doorway/fade={test_m['hard_doorway_mae_db']:.2f}dB), "
        f"MAE_B={test_m['mae_rf_b_db']:.2f}dB vs Naive Wall={test_m['naive_wall_mae_db']:.2f}dB "
        f"(Gain: {test_m['naive_wall_mae_db']-test_m['mae_rf_a_db']:+.2f} dB!) | "
        f"ModeAcc={test_m['mode_acc']*100:.1f}% | Cov90={test_m['cov90']*100:.1f}% | time={time.perf_counter()-t_train:.1f}s"
    )

    print("\n=== Stage B: Training RFTemporalEncoder (216-bin Scale-Invariant B210 PSD sweeps) ===")
    opt_rf = torch.optim.AdamW(rf_enc.parameters(), lr=1.5e-3, weight_decay=1e-4)
    n_steps_rf = 500
    sched_rf = torch.optim.lr_scheduler.CosineAnnealingLR(opt_rf, T_max=n_steps_rf, eta_min=1e-4)
    rx_b210 = B210PSDReceiver(seed=123)
    t_rf = time.perf_counter()

    for step in range(1, n_steps_rf + 1):
        rf_enc.train()
        b_rf = synthesize_psd_sequence_batch(train_worlds, batch_size=32, rng=rng, device=device, receiver=rx_b210)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            _, mlog, qlog = rf_enc(b_rf["psd_seq"], b_rf["aux_seq"], torch.zeros((32, 128), device=device))
            loss = F.cross_entropy(mlog, b_rf["tgt_mode"]) + 0.5 * F.binary_cross_entropy_with_logits(qlog, b_rf["tgt_qual"])
        opt_rf.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rf_enc.parameters(), 1.0)
        opt_rf.step()
        sched_rf.step()
        if step % 125 == 0:
            rf_enc.eval()
            with torch.no_grad():
                vb = synthesize_psd_sequence_batch(val_worlds, batch_size=64, rng=rng, device=device, receiver=rx_b210)
                _, vml, vql = rf_enc(vb["psd_seq"], vb["aux_seq"], torch.zeros((64, 128), device=device))
                vacc = float((vml.argmax(-1) == vb["tgt_mode"]).float().mean().item())
                qacc = float(((torch.sigmoid(vql) > 0.5).float() == vb["tgt_qual"]).float().mean().item())
            print(f"  step {step:3d}/{n_steps_rf} | loss={loss.item():.3f} | VAL ModeAcc={vacc*100:.1f}%, QualAcc={qacc*100:.1f}%", flush=True)

    rf_enc.eval()
    with torch.no_grad():
        tb = synthesize_psd_sequence_batch(test_worlds, batch_size=128, rng=np.random.default_rng(777), device=device, receiver=rx_b210)
        _, tml, tql = rf_enc(tb["psd_seq"], tb["aux_seq"], torch.zeros((128, 128), device=device))
        rf_test_acc = float((tml.argmax(-1) == tb["tgt_mode"]).float().mean().item())
        rf_qual_acc = float(((torch.sigmoid(tql) > 0.5).float() == tb["tgt_qual"]).float().mean().item())
    print(f"  [UNSEEN TEST — 8 rooms] RFTemporalEncoder ModeAcc={rf_test_acc*100:.1f}%, QualAcc={rf_qual_acc*100:.1f}% | time={time.perf_counter()-t_rf:.1f}s")

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / "spatial_em_world_model.pt"
    torch.save({
        "rf_encoder": rf_enc.state_dict(),
        "map_update": map_upd.state_dict(),
        "observation_model": obs_mod.state_dict(),
        "test_metrics": test_m,
        "rf_enc_test_acc": rf_test_acc,
        "rf_enc_qual_acc": rf_qual_acc,
    }, ckpt_path)

    print("\n=== Stage C: Exporting Static-Shape ONNX (opset 13) & ONNXRuntime Verification ===")
    onnx_rep = export_and_verify_onnx(rf_enc, map_upd, obs_mod)
    for name, info in onnx_rep.items():
        print(f"  {name:18s}.onnx | params={info['params']:7,} | size={info['kb']:6.1f} KB | max_diff={info['max_diff']:.2e} | CPU={info['cpu_ms']:.2f} ms")

    summary = {
        "total_params": total_params,
        "dense_dataset_train_positions": n_train_pos,
        "dense_dataset_test_positions": n_test_pos,
        "spatial_test_metrics": test_m,
        "rf_encoder_test_mode_acc": rf_test_acc,
        "rf_encoder_test_qual_acc": rf_qual_acc,
        "onnx_export": onnx_rep,
    }
    (CKPT_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved checkpoint to {ckpt_path} and ONNX models to {DEPLOY_DIR}/!")


if __name__ == "__main__":
    main()
