"""Unit & End-to-End Shift-Invariance Tests for IEEE CL 7-Method Benchmark & External ICASSP Scenes."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from control.active_rf_lidar_tracker import RFObservationRecord, ScaleInvariantOmniSourceBelief
from control.baseline_ly_rss import LyRSSController, interval_pl_loglik
from control.baseline_trackerbots import TrackerBotsController
from control.world_model_planner_v3_omni import ONNXSpatialEMWorldModelV3Omni, WorldModelV3OmniBelief
from models.baselines_neural_rm import NeuralRadioMapWorldModelAdapter
from models.baseline_pirl_win import PIRLWinController
from sim.icassp_external_scenes import ICASSP_MANIFEST_PATH, load_icassp_building_spec
from sim.lidar_sim import Lidar2DSimulator, LocalOccupancyMapper
from sim.procedural_rooms import generate_procedural_room


def test_interval_pl_loglik_tail_stability() -> None:
    """Verify Ly-RSS interval log-likelihood never produces NaN/Inf in extreme left or right tails."""
    mu_min = np.array([-110.0, -70.0, -50.0, -20.0], dtype=np.float64)
    mu_max = np.array([-80.0, -40.0, -30.0, -10.0], dtype=np.float64)
    for z in (-160.0, -90.0, -55.0, -15.0, +40.0):
        ll = interval_pl_loglik(z, mu_min, mu_max, sigma_db=4.8)
        assert np.all(np.isfinite(ll)), f"Non-finite interval_pl_loglik at z={z}: {ll}"
    # Shift equivariance: shifting z, mu_min, mu_max by +25 dB must give exact identical loglik!
    ll0 = interval_pl_loglik(-55.0, mu_min, mu_max, sigma_db=4.8)
    ll1 = interval_pl_loglik(-55.0 + 25.0, mu_min + 25.0, mu_max + 25.0, sigma_db=4.8)
    assert np.max(np.abs(ll0 - ll1)) < 1e-12, f"Shift mismatch: {np.max(np.abs(ll0 - ll1))}"


def test_end_to_end_shift_invariance_neural_and_v3() -> None:
    """Verify V3-Omni + all 3 neural radio-map baselines are end-to-end invariant to arbitrary P0 & RF-B shifts."""
    spec = generate_procedural_room(34)
    occ = LocalOccupancyMapper(spec.width_x, spec.height_y, resolution_m=0.15)
    lidar = Lidar2DSimulator(spec.lidar_segments(), seed=1)
    for px, py in [(2.5, 2.5), (5.0, 4.0)]:
        r, _ = lidar.scan(px, py, 0.0)
        occ.update(px, py, 0.0, r, lidar.angles_body_cw_deg)

    rng = np.random.default_rng(7)
    base_recs = []
    for k in range(18):
        ang = -120.0 + 15.0 * (k % 12)
        px = 2.5 if k < 9 else 5.0
        py = 2.5 if k < 9 else 4.0
        base_recs.append(RFObservationRecord(
            t=k * 0.1, x=px, y=py, yaw_cw_deg=0.0, rf_a_world_cw_deg=ang,
            c_a_db=float(25.0 + 8.0 * math.cos(math.radians(ang)) + rng.normal(0.0, 0.5)),
            c_b_db=float(8.0 - 6.0 * math.cos(math.radians(ang)) + rng.normal(0.0, 0.5)),
        ))

    models = [
        ("V3-Omni", ONNXSpatialEMWorldModelV3Omni(ROOT / "deployment" / "v3_omni_scaled", frequency_hz=3.0e9)),
        ("V3-Omni-3.5G", ONNXSpatialEMWorldModelV3Omni(ROOT / "deployment" / "v3_omni_scaled", frequency_hz=3.5e9)),
        ("V3-Omni-FixedSig", ONNXSpatialEMWorldModelV3Omni(ROOT / "deployment" / "v3_omni_scaled", fixed_sigma_db=5.5)),
        ("RadioUNet-C", NeuralRadioMapWorldModelAdapter(
            ROOT / "deployment" / "baselines" / "radiounet_c.onnx",
            ROOT / "deployment" / "baselines" / "radiounet_c_manifest.json",
        )),
        ("IPP-Net", NeuralRadioMapWorldModelAdapter(
            ROOT / "deployment" / "baselines" / "ipp_net.onnx",
            ROOT / "deployment" / "baselines" / "ipp_net_manifest.json",
            frequency_hz=3.5e9,
        )),
        ("TransPathNet", NeuralRadioMapWorldModelAdapter(
            ROOT / "deployment" / "baselines" / "transpathnet.onnx",
            ROOT / "deployment" / "baselines" / "transpathnet_manifest.json",
        )),
    ]

    for name, wm in models:
        res_list = []
        for p0_shift, b_shift in ((0.0, 0.0), (-15.0, -6.0), (+15.0, +6.0)):
            belief = WorldModelV3OmniBelief(
                wm, spec.width_x, spec.height_y, num_global=768,
                use_active_planner=True, marginalize_height=True, use_local_refinement=True, seed=11,
            )
            for rec in base_recs:
                belief.add_observation(RFObservationRecord(
                    t=rec.t, x=rec.x, y=rec.y, yaw_cw_deg=rec.yaw_cw_deg,
                    rf_a_world_cw_deg=rec.rf_a_world_cw_deg,
                    c_a_db=rec.c_a_db + p0_shift,
                    c_b_db=rec.c_b_db + p0_shift + b_shift,
                ))
            belief.update(occ)
            goal_xy, sc, sh, eig = belief.plan_active_waypoint_and_gimbal(5.0, 4.0, 0.0, occ)
            _, _, w = belief.posterior_2d()
            bs = belief.summary()
            res_list.append((w, (bs["mode_x"], bs["mode_y"]), goal_xy, sc, sh, eig))

        w0, m0, g0, sc0, sh0, e0 = res_list[0]
        for idx in (1, 2):
            wi, mi, gi, sci, shi, ei = res_list[idx]
            w_diff = float(np.max(np.abs(w0 - wi)))
            m_diff = math.hypot(m0[0] - mi[0], m0[1] - mi[1])
            g_diff = math.hypot(g0[0] - gi[0], g0[1] - gi[1])
            assert w_diff < 1e-6, f"{name}: posterior shifted by {w_diff}"
            assert m_diff < 1e-5, f"{name}: mode shifted by {m_diff}"
            assert g_diff < 1e-5, f"{name}: EIG action shifted by {g_diff}"
            assert abs(e0 - ei) < 1e-5, f"{name}: EIG score shifted by {abs(e0 - ei)}"
        print(f"  [PASS] {name:16s} exact shift invariance (max |dw|={w_diff:.2e}, identical EIG goal)")

    # Also test Gaussian profile ablation (`lik_nu = inf`) + single-channel ablation
    wm_v3 = models[0][1]
    for label, kwargs in [
        ("GaussianProfile", {"lik_nu": float("inf")}),
        ("SingleChanA", {"single_channel_a_only": True}),
        ("FixedHeight", {"marginalize_height": False}),
    ]:
        b0 = WorldModelV3OmniBelief(wm_v3, spec.width_x, spec.height_y, seed=11, **kwargs)
        b1 = WorldModelV3OmniBelief(wm_v3, spec.width_x, spec.height_y, seed=11, **kwargs)
        for rec in base_recs:
            b0.add_observation(rec)
            b1.add_observation(RFObservationRecord(
                t=rec.t, x=rec.x, y=rec.y, yaw_cw_deg=rec.yaw_cw_deg,
                rf_a_world_cw_deg=rec.rf_a_world_cw_deg,
                c_a_db=rec.c_a_db - 18.0, c_b_db=rec.c_b_db - 18.0 + 7.0,
            ))
        b0.update(occ)
        b1.update(occ)
        assert float(np.max(np.abs(b0.posterior_2d()[2] - b1.posterior_2d()[2]))) < 1e-8
        print(f"  [PASS] Ablation {label:16s} exact shift invariance")


def test_smc_controllers_and_icassp_manifest() -> None:
    """Verify Ly-RSS, TrackerBots, and ICASSP 20-building manifest run cleanly."""
    assert ICASSP_MANIFEST_PATH.exists(), f"Missing {ICASSP_MANIFEST_PATH}"
    manifest = json.loads(ICASSP_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert len(manifest["buildings"]) == 20
    assert manifest["total_episodes_per_freq"] == 80

    spec = load_icassp_building_spec(1)
    assert spec.width_x == 16.0 and spec.height_y == 16.0
    occ = LocalOccupancyMapper(spec.width_x, spec.height_y, resolution_m=0.15)
    lidar = Lidar2DSimulator(spec.lidar_segments(), seed=2)
    ep0 = manifest["buildings"][0]["episodes"][0]
    rx, ry, ryaw = ep0["robot_start"]
    r, _ = lidar.scan(rx, ry, ryaw)
    occ.update(rx, ry, ryaw, r, lidar.angles_body_cw_deg)

    for name, ctrl in [
        ("Ly-RSS", LyRSSController(spec.width_x, spec.height_y, seed=42)),
        ("TrackerBots", TrackerBotsController(spec.width_x, spec.height_y, seed=42)),
    ]:
        for k in range(12):
            ang = -110.0 + 20.0 * k
            ctrl.add_observation(RFObservationRecord(
                t=k * 0.083, x=rx, y=ry, yaw_cw_deg=ryaw, rf_a_world_cw_deg=ang,
                c_a_db=22.0 + 6.0 * math.cos(math.radians(ang)),
                c_b_db=5.0 - 4.0 * math.cos(math.radians(ang)),
            ))
        ctrl.update(occ)
        g, sc, sh, stop = ctrl.plan_action_and_stop(rx, ry, ryaw, 0.0, occ)
        assert all(math.isfinite(v) for v in (g[0], g[1], sc, sh))
        assert stop is False
        print(f"  [PASS] {name:16s} SMC update + active planner OK (goal={g[0]:.2f},{g[1]:.2f})")

    # Verify PIRL-WIN (ICRA 2024) exact shift invariance & ONNX action execution
    pirl_dir = ROOT / "deployment" / "baselines" / "pirl_win"
    if (pirl_dir / "manifest.json").exists():
        p_man = json.loads((pirl_dir / "manifest.json").read_text(encoding="utf-8"))
        onnx_p = pirl_dir / p_man["selected_ckpt"]
        p_ref = None
        for p0_sh, b_sh in ((0.0, 0.0), (-16.0, -12.0), (+16.0, +12.0)):
            p_ctrl = PIRLWinController(onnx_p, spec.width_x, spec.height_y, stop_threshold=float(p_man["stop_threshold_val12"]), seed=42)
            for k in range(16):
                ang = -120.0 + 18.0 * k
                p_ctrl.add_observation(RFObservationRecord(
                    t=k * 0.083, x=rx, y=ry, yaw_cw_deg=ryaw, rf_a_world_cw_deg=ang,
                    c_a_db=22.0 + 6.0 * math.cos(math.radians(ang)) + p0_sh,
                    c_b_db=5.0 - 4.0 * math.cos(math.radians(ang)) + p0_sh + b_sh,
                ))
            g, _, _, _ = p_ctrl.plan_action_and_stop(rx, ry, ryaw, 2.0, 2.0, occ)
            cur = (g, p_ctrl.last_stop_prob, p_ctrl.h.copy())
            if p_ref is None:
                p_ref = cur
            else:
                assert math.hypot(g[0] - p_ref[0][0], g[1] - p_ref[0][1]) < 1e-5
                assert abs(cur[1] - p_ref[1]) < 1e-6
                assert float(np.max(np.abs(cur[2] - p_ref[2]))) < 1e-5
        print(f"  [PASS] {'PIRL-WIN':16s} exact shift invariance & ONNX action OK (p_stop={p_ref[1]:.4f})")


def test_causal_topological_reachability_and_no_freeze() -> None:
    """Verify live-LiDAR topological reachability suppresses proven-sealed rooms without pruning unexplored rooms,
    and `LidarGridNavigator.plan_path` projects unreachable goals instead of returning a `[start_xy]` freeze."""
    from control.active_rf_lidar_tracker import LidarGridNavigator
    from sim.lidar_sim import LocalOccupancyMapper

    occ = LocalOccupancyMapper(16.0, 16.0, resolution_m=0.15)
    # Construct a sealed room at x in [10, 16], y in [10, 16] enclosed by solid walls at x=10 (y>=10) and y=10 (x>=10)
    # Plus a partial wall at x=5 (y<=8) with an OPEN doorway y>8 leading into an unexplored wing!
    for ix in range(occ.nx):
        wx = (ix + 0.5) * occ.res
        for iy in range(occ.ny):
            wy = (iy + 0.5) * occ.res
            is_sealed_wall = (abs(wx - 10.0) < 0.16 and wy >= 9.85) or (abs(wy - 10.0) < 0.16 and wx >= 9.85)
            is_partial_wall = abs(wx - 5.0) < 0.16 and wy <= 8.0
            if is_sealed_wall or is_partial_wall:
                occ.log_odds[ix, iy] = 3.0
                occ.seen[ix, iy] = True
            elif wx < 10.0 and wy < 10.0 and wx > 5.2:
                occ.log_odds[ix, iy] = -2.0
                occ.seen[ix, iy] = True

    nav = LidarGridNavigator(safety_radius_m=0.38)
    start_xy = (7.0, 5.0)
    sealed_goal = (13.0, 13.0)
    path = nav.plan_path(occ, start_xy, sealed_goal)
    assert len(path) > 3, f"Expected non-frozen projected path toward sealed room, got len={len(path)}"
    assert math.hypot(path[-1][0] - start_xy[0], path[-1][1] - start_xy[1]) > 1.5

    wm = ONNXSpatialEMWorldModelV3Omni(ROOT / "deployment" / "v3_omni_scaled", extent_m=16.0, frequency_hz=3.0e9)
    b = WorldModelV3OmniBelief(wm, 16.0, 16.0, topo_reachability_guard=True, seed=0)
    reach_tx = b._compute_tx_reachability_mask(occ, start_xy)
    sx_s, sy_s = occ.world_to_grid(13.0, 13.0)
    ux_u, uy_u = occ.world_to_grid(2.0, 3.0)   # Unexplored room behind partial wall with open doorway!
    nx_w, ny_w = occ.world_to_grid(9.75, 11.0) # Reachable point right next to outer face of sealed wall!
    assert not bool(reach_tx[sx_s, sy_s]), "Proven-sealed room must be marked unreachable"
    assert bool(reach_tx[ux_u, uy_u]), "Unexplored room with open doorway must remain reachable"
    assert bool(reach_tx[nx_w, ny_w]), "Reachable cell near wall must be preserved by morphological restore"
    print("  [PASS] Causal Live-LiDAR Topological Reachability & Anti-Freeze A* test OK")


if __name__ == "__main__":
    test_interval_pl_loglik_tail_stability()
    test_end_to_end_shift_invariance_neural_and_v3()
    test_smc_controllers_and_icassp_manifest()
    test_causal_topological_reachability_and_no_freeze()
    print("ALL IEEE CL BASELINE UNIT & INVARIANCE TESTS PASSED!")
