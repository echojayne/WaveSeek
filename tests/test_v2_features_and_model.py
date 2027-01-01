"""Unit tests verifying V2 Physics-Neural Multi-Angle feature extractor, mirror reflections,
Torch<->NumPy bilinear sampling & physics skeleton parity, and invariant Student-t Torch loss."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.invariant_likelihood import invariant_t_loglik
from models.em_features import recompute_geo_clearance
from models.em_features_v2 import (
    bilinear_sample_map_numpy,
    combine_physics_skeleton_numpy,
    compute_top2_mirror_paths_xy,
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


def test_bilinear_parity() -> None:
    rng = np.random.default_rng(7)
    feat = rng.normal(0.0, 1.0, size=(16, 64, 64)).astype(np.float32)
    xy = rng.uniform(0.1, 15.9, size=(128, 2)).astype(np.float32)
    np_out = bilinear_sample_map_numpy(feat, xy, extent_m=16.0)
    th_out = bilinear_sample_map_torch(
        torch.from_numpy(feat[None, ...]), torch.from_numpy(xy[None, ...]), extent_m=16.0
    )[0].numpy()
    err = float(np.max(np.abs(np_out - th_out)))
    assert err < 1e-5, f"Bilinear parity error: {err}"
    print(f"  Bilinear NumPy vs Torch max_diff = {err:.2e}")


def test_mirror_reflection_law() -> None:
    E, G = 16.0, 64
    res = E / G
    geo = np.zeros((4, G, G), dtype=np.float32)
    # Place a long north wall at y = 8.0 m (iy = 32), x in [1.0, 15.0]
    geo[0, 4:60, 32] = 1.0
    # Place a blocking partition between RX=(4, 5) and TX=(10, 5) at x = 7.0 (ix = 28, iy = 8..24)
    geo[0, 28, 8:25] = 1.0
    geo[1] = 1.0 - geo[0]
    geo = recompute_geo_clearance(geo, extent_m=E)

    segs = extract_wall_segments_from_occ(geo[0], extent_m=E)
    assert len(segs) >= 2
    rx_xy = (4.0, 5.0)
    tx_xy = np.array([[10.0, 5.0]], dtype=np.float32)
    mir = compute_top2_mirror_paths_xy(rx_xy, tx_xy, segs, geo, extent_m=E)
    assert mir["valid"][0, 0] == 1.0, "Failed to find clear 1-bounce reflection off north wall!"
    # Wall plane is at y = (32+0.5)*0.25 = 8.125 m; specular bounce from (4,5) to (10,5) hits (7, 8.125):
    # path length = 2 * hypot(3, 3.125) = 8.664 m!
    expected_d = 2.0 * math.hypot(3.0, 8.125 - 5.0)
    assert abs(float(mir["d_refl"][0, 0]) - expected_d) < 0.05, f"Wrong mirror path length: {mir['d_refl'][0,0]} vs {expected_d}"
    assert float(mir["n_wall"][0, 0]) == 0.0, f"Clear mirror bounce reported wall hits: {mir['n_wall'][0,0]}"
    print(f"  Mirror reflection law verified: d_refl={mir['d_refl'][0,0]:.3f}m (expected {expected_d:.3f}m), n_wall=0")


def test_v2_feature_speed_and_torch_parity() -> None:
    E, G = 16.0, 64
    geo = np.zeros((4, G, G), dtype=np.float32)
    geo[0, 0, :] = geo[0, -1, :] = geo[0, :, 0] = geo[0, :, -1] = 1.0
    geo[0, 28, 4:32] = 1.0
    geo[0, 28, 40:60] = 1.0
    geo[1] = 1.0 - geo[0]
    geo = recompute_geo_clearance(geo, extent_m=E)

    g_enc = GeometryEncoder().eval()
    obs_m = MultiAngleEMObservationModel().eval()
    rf_m = RFReliabilityEncoderV2().eval()
    p1, p2, p3 = count_parameters(g_enc), count_parameters(obs_m), count_parameters(rf_m)
    print(f"  V2 Params: GeoEnc={p1:,}, ObsV2={p2:,}, RFRelV2={p3:,} | Total(1+2)={p1+p2:,}, All3={p1+p2+p3:,}")

    with torch.no_grad():
        g_feat = g_enc(torch.from_numpy(geo[None, ...]))[0].numpy()

    # Benchmark 1536 candidates (192 unique XY x 8 phi)
    xs = np.linspace(1.0, 15.0, 16)
    ys = np.linspace(1.0, 15.0, 12)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    uniq_xy = np.stack([X.ravel(), Y.ravel()], axis=-1).astype(np.float32)  # [192, 2]
    site_idx = np.repeat(np.arange(192, dtype=np.int32), 8)
    tx_xy = uniq_xy[site_idx]
    tx_phi = np.tile(np.linspace(-180, 180, 8, endpoint=False), 192).astype(np.float32)
    angs = np.array([-100, -50, 0, 45, 90, 130], dtype=np.float32)
    amask = np.array([1, 1, 1, 1, 1, 1], dtype=np.float32)

    t0 = time.perf_counter()
    pack = extract_multiangle_features_v2(
        g_feat, geo, (3.5, 4.0), angs, amask, tx_xy, tx_phi,
        extent_m=E, site_indices=site_idx, unique_tx_xy=uniq_xy,
    )
    dt_ms = (time.perf_counter() - t0) * 1e3
    print(f"  1536-cand (192 XY x 8 phi x 6 angles) V2 feature extraction: {dt_ms:.2f} ms")

    with torch.no_grad():
        raw = obs_m(torch.from_numpy(pack["cand_feat"])).numpy()
        mu_a_n, mu_b_n, sa_n, sb_n, ml_n = combine_physics_skeleton_numpy(raw, pack)
        mu_a_t, mu_b_t, sa_t, sb_t, ml_t = combine_physics_skeleton_torch(
            torch.from_numpy(raw),
            torch.from_numpy(pack["p0_base_a"]), torch.from_numpy(pack["p0_base_b"]),
            torch.from_numpy(pack["p1_base_a"]), torch.from_numpy(pack["p1_base_b"]),
            torch.from_numpy(pack["p2_base_a"]), torch.from_numpy(pack["p2_base_b"]),
            torch.from_numpy(pack["n_wall"]),
        )
    diff = max(
        float(np.max(np.abs(mu_a_n - mu_a_t.numpy()))),
        float(np.max(np.abs(mu_b_n - mu_b_t.numpy()))),
        float(np.max(np.abs(sa_n - sa_t.numpy()))),
        float(np.max(np.abs(sb_n - sb_t.numpy()))),
    )
    assert diff < 1e-4, f"Physics skeleton NumPy vs Torch mismatch: {diff}"
    print(f"  Physics skeleton NumPy vs Torch max_diff = {diff:.2e}")

    # Verify invariant_t_loglik_torch matches NumPy and is strictly shift-invariant
    rng = np.random.default_rng(99)
    y = rng.normal(-25.0, 10.0, size=(36,)).astype(np.float32)
    mu = rng.normal(-40.0, 10.0, size=(36, 64)).astype(np.float32)
    sig = rng.uniform(2.0, 12.0, size=(36, 64)).astype(np.float32)
    mask = np.ones((36,), dtype=np.float32)
    mask[5] = 0.0
    mask[19] = 0.0
    ll_np = invariant_t_loglik(y[mask > 0.5], mu[mask > 0.5], sig[mask > 0.5], nu=5.0)
    ll_th = invariant_t_loglik_torch(
        torch.from_numpy(y[None]), torch.from_numpy(mu[None]),
        torch.from_numpy(sig[None]), torch.from_numpy(mask[None]), nu=5.0,
    )[0].numpy()
    ll_th_sh = invariant_t_loglik_torch(
        torch.from_numpy((y + 18.5)[None]), torch.from_numpy(mu[None]),
        torch.from_numpy(sig[None]), torch.from_numpy(mask[None]), nu=5.0,
    )[0].numpy()
    assert float(np.max(np.abs(ll_np - ll_th))) < 1e-4
    assert float(np.max(np.abs(ll_th - ll_th_sh))) < 1e-4
    print(f"  Torch invariant_t_loglik parity={float(np.max(np.abs(ll_np - ll_th))):.2e}, shift_diff={float(np.max(np.abs(ll_th - ll_th_sh))):.2e}")


if __name__ == "__main__":
    test_bilinear_parity()
    test_mirror_reflection_law()
    test_v2_feature_speed_and_torch_parity()
    print("[PASS] All V2 feature, mirror-reflection, physics-skeleton, and Torch parity tests passed!")
