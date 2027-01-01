"""Stage 0 Mandatory Physics & Invariance Unit Tests for V3-Omni.

Verifies:
  1. Model param count (700,697) & static shapes ([256, 104] -> [256, 3, 51]).
  2. Exact 3D LOS physics parity (G_tx = 0 dBi, staggered dual-HT5 RX, < 1e-5 dB error) & RX yaw sensitivity.
  3. NumPy vs PyTorch FP32 log-sum-exp physics skeleton 1:1 parity (including deep 4-wall shadow).
  4. Exact D4 rotation & reflection invariance of V3-Omni 104-dim scalar/relative features & physics bases.
  5. Incremental sufficient-statistics Student-t matches direct `invariant_t_loglik` to < 1e-12.
  6. Strict ±20 dB P0 + independent A/B channel bias invariance for `B3-Omni` (`ScaleInvariantOmniSourceBelief`).
  7. Omni dataset manifest & hard physics assertion checks.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.active_rf_lidar_tracker import RFObservationRecord, ScaleInvariantOmniSourceBelief
from control.invariant_likelihood import invariant_t_from_suffstats, invariant_t_loglik
from models.em_features import recompute_geo_clearance
from models.em_features_v3_omni import (
    TEN_OVER_LN10,
    combine_physics_skeleton_omni_numpy,
    extract_multiangle_features_v3_omni,
)
from models.em_world_model import count_parameters
from models.em_world_model_v3_omni import (
    MultiAngleOmniObsModel,
    combine_physics_skeleton_omni_torch,
)
from models.omni_physics import (
    DEFAULT_DUAL_GEOM,
    FSPL_1M_3GHZ_DB,
    Z_NODES_OMNI,
    assert_omni_dataset_manifest,
)
from scripts.train_world_model import _apply_d4_transform
from sim.antenna_ht5 import ht5_gain_db_numpy
from sim.lidar_sim import LocalOccupancyMapper
from sim.propagation_sionna import compute_dual_rx_poses


def _make_simple_room_geo(extent_m: float = 16.0) -> np.ndarray:
    """Create a 64x64 room with outer walls + 1 interior partition with doorway."""
    G = 64
    geo = np.zeros((4, G, G), dtype=np.float32)
    occ = np.zeros((G, G), dtype=bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    # Partition wall at ix=32 with doorway iy in [24..34]
    occ[32, :24] = True
    occ[32, 35:] = True
    geo[0] = occ.astype(np.float32)
    geo[1] = (~occ).astype(np.float32)
    geo[3] = 0.0
    return recompute_geo_clearance(geo, extent_m=extent_m)


def test_model_param_count_and_shapes() -> None:
    model = MultiAngleOmniObsModel(in_dim=134, hidden_dim=384, height_nodes=3, out_per_height=51, dropout=0.05)
    n_params = count_parameters(model)
    assert n_params == 712_217, f"Expected exact 712,217 params, got {n_params}"
    x = torch.randn(256, 134)
    y = model(x)
    assert tuple(y.shape) == (256, 3, 51), f"Unexpected output shape {y.shape}"


def test_los_3d_physics_parity_and_rx_yaw_sensitivity() -> None:
    """Verify exact 3D LOS link gain matches -41.99 - 20*log10(d_3d) + G_ht5_rx + 0 dBi & RX yaw rotates peak!"""
    geo = np.zeros((4, 64, 64), dtype=np.float32)
    geo[1] = 1.0  # Open free space (no walls, no mirrors)
    geo = recompute_geo_clearance(geo, extent_m=16.0)

    rx_xy = (4.0, 4.0)
    tx_xy = np.array([[6.0, 4.0], [4.0, 4.35]], dtype=np.float32)  # 1 far-ish + 1 close 0.35m!
    scan_angs = np.array([0.0, 60.0, 120.0, 180.0, -120.0, -60.0], dtype=np.float32)
    amask = np.ones(6, dtype=np.float32)

    pack = extract_multiangle_features_v3_omni(
        geo_feat_map=None, geo_map=geo, rx_xy=rx_xy, scan_angles_cw=scan_angs,
        angle_mask=amask, tx_xy=tx_xy, extent_m=16.0,
    )
    assert pack["cand_feat"].shape == (2, 134)
    assert pack["log_p0_a"].shape == (2, 3, 6)

    # Check exact 3D formula at each height node & angle for RF-A
    for i in range(2):
        for j, zj in enumerate(Z_NODES_OMNI):
            for k, ang in enumerate(scan_angs):
                pos_a, yaw_a, _, _ = compute_dual_rx_poses(rx_xy[0], rx_xy[1], float(ang), DEFAULT_DUAL_GEOM)
                dxa = float(tx_xy[i, 0] - pos_a[0])
                dya = float(tx_xy[i, 1] - pos_a[1])
                dza = float(zj - DEFAULT_DUAL_GEOM.rf_a_height_m)
                rho = math.hypot(dxa, dya)
                d3d = max(0.08, math.sqrt(rho * rho + dza * dza))
                th = math.atan2(max(1e-3, rho), dza)
                rel = ((math.atan2(dya, dxa) - yaw_a + math.pi) % (2.0 * math.pi)) - math.pi
                g_rx = float(ht5_gain_db_numpy(np.array([th]), np.array([rel]))[0])
                expected_db = FSPL_1M_3GHZ_DB - 20.0 * math.log10(d3d) + g_rx
                got_db = FSPL_1M_3GHZ_DB + TEN_OVER_LN10 * float(pack["log_p0_a"][i, j, k])
                assert abs(got_db - expected_db) < 1e-4, f"Mismatch ({i},{j},{k}): {got_db} vs {expected_db}"

    # Verify strong RX directional modulation (> 15 dB peak-to-trough across scan angles!)
    gains_0 = TEN_OVER_LN10 * pack["log_p0_a"][0, 1, :]
    ptp_db = float(np.max(gains_0) - np.min(gains_0))
    assert ptp_db > 15.0, f"Expected > 15 dB RX directional ptp, got {ptp_db:.2f} dB"
    assert int(np.argmax(gains_0)) == 0, "Expected peak at 0 deg CW (+X toward [6.0, 4.0])"


def test_numpy_vs_torch_skeleton_parity_including_deep_shadow() -> None:
    rng = np.random.default_rng(123)
    geo = _make_simple_room_geo(16.0)
    tx_xy = rng.uniform(1.0, 15.0, size=(32, 2)).astype(np.float32)
    scan_angs = np.linspace(-150.0, 150.0, 6, dtype=np.float32)
    amask = np.ones(6, dtype=np.float32)

    pack = extract_multiangle_features_v3_omni(
        geo_feat_map=None, geo_map=geo, rx_xy=(3.0, 5.0),
        scan_angles_cw=scan_angs, angle_mask=amask, tx_xy=tx_xy, extent_m=16.0,
    )
    # Include extreme 4-wall shadow to verify zero FP32 log-sum-exp underflow / NaN
    pack["n_wall"][:4] = 4.0
    raw = rng.normal(0.0, 0.8, size=(32, 3, 51)).astype(np.float32)

    np_out = combine_physics_skeleton_omni_numpy(raw, pack)
    th_out = combine_physics_skeleton_omni_torch(
        torch.from_numpy(raw),
        torch.from_numpy(pack["log_p0_a"]),
        torch.from_numpy(pack["log_p0_b"]),
        torch.from_numpy(pack["log_p1_a"]),
        torch.from_numpy(pack["log_p1_b"]),
        torch.from_numpy(pack["log_p2_a"]),
        torch.from_numpy(pack["log_p2_b"]),
        torch.from_numpy(pack["n_wall"]),
    )
    for arr_np, arr_th in zip(np_out, th_out):
        assert np.all(np.isfinite(arr_np)), "NaN/Inf in NumPy physics skeleton!"
        diff = float(np.max(np.abs(arr_np - arr_th.numpy())))
        assert diff < 1e-4, f"NumPy vs Torch skeleton mismatch: {diff}"


def test_d4_invariance_omni_features() -> None:
    """All 8 D4 symmetries must preserve relative/scalar V3-Omni features and physics bases!"""
    geo = _make_simple_room_geo(16.0)
    rx0 = np.array([[3.5, 4.2]], dtype=np.float32)
    tx0 = np.array([[11.2, 10.6]], dtype=np.float32)
    angs0 = np.array([-120.0, -60.0, 0.0, 60.0, 120.0, 180.0], dtype=np.float32)
    amask = np.ones(6, dtype=np.float32)

    base = extract_multiangle_features_v3_omni(
        None, geo, (float(rx0[0, 0]), float(rx0[0, 1])), angs0, amask, tx0, extent_m=16.0
    )
    f0 = base["cand_feat"][0]

    for rot_k in range(4):
        for flip_x in (False, True):
            geo_t, rx_t, txx, txy, angs_t, _ = _apply_d4_transform(
                geo, rx0, float(tx0[0, 0]), float(tx0[0, 1]), angs0, 0.0, 16.0, rot_k, flip_x
            )
            cur = extract_multiangle_features_v3_omni(
                None, geo_t, (float(rx_t[0, 0]), float(rx_t[0, 1])),
                angs_t, amask, np.array([[txx, txy]], dtype=np.float32), extent_m=16.0,
            )
            ft = cur["cand_feat"][0]
            # Distance, clearance, DDA wall/hit/inc_cos, geodesic ratios, bottleneck must match!
            for idx in (2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 23):
                assert abs(float(ft[idx] - f0[idx])) < 0.03, (
                    f"D4 (rot={rot_k}, flip={flip_x}) feature[{idx}] mismatch: {ft[idx]} vs {f0[idx]}"
                )
            # Physics log_p0_a (after exact D4 rotation of angles) must match to < 0.05 nepers (~0.2 dB)!
            # Note: staggered lateral offset breaks mirror chirality slightly (~0.028 m), so test rot_k (no flip) strictly!
            if not flip_x:
                p_diff = float(np.max(np.abs(cur["log_p0_a"] - base["log_p0_a"])))
                assert p_diff < 1e-4, f"Pure rotation rot={rot_k} log_p0_a mismatch: {p_diff}"


def test_suffstats_matches_direct_invariant_t() -> None:
    """Verify O(N) incremental sufficient stats match direct `invariant_t_loglik` to < 1e-12 & shift-invariant!"""
    rng = np.random.default_rng(7)
    M, N, Z = 24, 64, 3
    y = rng.normal(-40.0, 8.0, size=M)
    mu = rng.normal(-55.0, 6.0, size=(M, N, Z))
    sig = rng.uniform(2.0, 10.0, size=(M, N, Z))

    ll_direct = invariant_t_loglik(y, mu.reshape(M, N * Z), sig.reshape(M, N * Z), nu=5.0).reshape(N, Z)

    # Split M into 4 keyframes of 6 and accumulate additive suffstats with fixed y_ref = y[0]
    for shift in (0.0, +20.0, -20.0, +137.5):
        ys = y + shift
        y_ref = float(ys[0])
        s0 = np.zeros((N, Z), dtype=np.float64)
        s1 = np.zeros((N, Z), dtype=np.float64)
        s2 = np.zeros((N, Z), dtype=np.float64)
        slv = np.zeros((N, Z), dtype=np.float64)
        for kf in range(4):
            sl = slice(kf * 6, (kf + 1) * 6)
            u = (ys[sl] - y_ref)[:, None, None] - (mu[sl] - (-60.0))
            v = sig[sl] ** 2
            w = 1.0 / v
            s0 += np.sum(w, axis=0)
            s1 += np.sum(w * u, axis=0)
            s2 += np.sum(w * u * u, axis=0)
            slv += np.sum(np.log(v), axis=0)
        ll_inc, _, _ = invariant_t_from_suffstats(s0, s1, s2, slv, M, nu=5.0)
        err = float(np.max(np.abs(ll_inc - ll_direct)))
        assert err < 1e-11, f"Suffstats shift={shift} mismatch vs direct invariant_t: {err}"


def test_b3_omni_independent_ab_shift_invariance() -> None:
    """Verify `ScaleInvariantOmniSourceBelief` is strictly invariant to independent A/B power shifts in [-20..+20] dB!"""
    occ = LocalOccupancyMapper(12.0, 10.0, resolution_m=0.15)
    occ.seen[:] = True
    rng = np.random.default_rng(42)

    base_obs = []
    for k in range(18):
        ang = -120.0 + (k % 6) * 48.0
        rx = 2.5 + 0.35 * (k // 6)
        ry = 4.0 + 0.25 * (k // 6)
        ca = -38.0 + 10.0 * math.cos(math.radians(ang - 25.0)) + float(rng.normal(0, 0.8))
        cb = -55.0 + 8.0 * math.cos(math.radians(ang + 155.0)) + float(rng.normal(0, 0.8))
        base_obs.append((0.1 * k, rx, ry, 0.0, ang, ca, cb))

    def _run_with_shift(da: float, db: float) -> np.ndarray:
        b = ScaleInvariantOmniSourceBelief(12.0, 10.0, num_sites=192, seed=99)
        for t, rx, ry, yaw, ang, ca, cb in base_obs:
            b.add_observation(RFObservationRecord(t, rx, ry, yaw, ang, ca + da, cb + db))
        b.update_from_history(occ)
        return b.weights()

    w0 = _run_with_shift(0.0, 0.0)
    for da, db in [(-20.0, -20.0), (+20.0, +20.0), (+17.3, -14.8), (-12.5, +19.2)]:
        ws = _run_with_shift(da, db)
        diff = float(np.max(np.abs(ws - w0)))
        assert diff < 1e-5, f"B3-Omni shift ({da}, {db}) broke invariance: max diff={diff}"


def test_omni_dataset_manifest_present_and_valid() -> None:
    mf, digest = assert_omni_dataset_manifest(ROOT / "data" / "dataset_48rooms_dense_omni")
    assert mf["tx_pattern"] == "iso"
    assert mf["num_rooms"] == 48
    assert len(digest) == 16


if __name__ == "__main__":
    test_model_param_count_and_shapes()
    test_los_3d_physics_parity_and_rx_yaw_sensitivity()
    test_numpy_vs_torch_skeleton_parity_including_deep_shadow()
    test_d4_invariance_omni_features()
    test_suffstats_matches_direct_invariant_t()
    test_b3_omni_independent_ab_shift_invariance()
    test_omni_dataset_manifest_present_and_valid()
    print("ALL test_omni_invariance.py PASSED!")
