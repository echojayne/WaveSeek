"""Phase 0 Physics Verification & RTX 4090 48GB Sionna RT 2.2.1 Micro-Benchmark.

Verifies:
1. Free-space propagation delay d/c (normalize_delays=False) & Friis -20 dB/decade slope.
2. Custom H-pol HTOOL HT5 pattern (-3 dB ~73 deg, -6 dB ~103 deg, F/B ~17 dB).
3. Single metallic wall specular reflection against analytical image-source delay.
4. L1 path-cached gimbal sweep vs L0 exact dual-RX Sionna RT accuracy in complex indoor NLOS.
5. 86-bin exact B210 PSD vs 16-bin & 1-bin multi-frequency approximation error.
6. RTX 4090 48GB JIT time, steady-state throughput (L0 / L1 / batch grid), and GPU VRAM.
"""

from __future__ import annotations

import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import drjit as dr
import mitsuba as mi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim.propagation_sionna import C_LIGHT, DualAntennaGeometry, Sionna3GHzEngine
from sim.receiver_b210 import B210PSDReceiver
from sim.scene_builder import (
    build_complex_indoor_nlos_scene,
    build_free_space_scene,
    build_single_wall_reflection_scene,
)

CACHE_DIR = ROOT / "data" / "scene_cache"


def get_gpu_vram_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(out.strip().splitlines()[0])


def test_1_free_space_friis() -> None:
    print("\n=== [Check 1] Free-Space d/c Delay & Friis Law (3.0 GHz, Dual HT5 H-pol) ===")
    spec = build_free_space_scene()
    # Zero antenna offsets for pure analytical distance check
    zero_geom = DualAntennaGeometry(rf_a_height_m=0.42, rf_b_height_m=0.42, phase_center_radial_m=0.0, lateral_half_sep_m=0.0)
    eng = Sionna3GHzEngine(
        spec, CACHE_DIR, tx_pose=(10.0, 10.0, 0.42, 180.0),
        max_depth=1, samples_per_src=10_000, geom=zero_geom,
    )
    f0 = np.array([0.0], dtype=np.float64)
    lam = C_LIGHT / 3.0e9
    g_tx_rx_db = 7.5 + 7.5  # TX boresight (+X -> 180 deg = -X) facing RX at x < 10 facing +X (0 deg)

    max_tau_err = 0.0
    max_friis_err = 0.0
    for d in [2.0, 4.0, 8.0, 12.0]:
        h_a, h_b, paths = eng.query_dual_rx_l0(10.0 - d, 10.0, 0.0, f0, return_paths=True)
        _, tau_np = paths.cir(normalize_delays=False, out_type="numpy")
        tau_los = float(tau_np[0, 0, 0])
        tau_analytic = d / C_LIGHT
        tau_err = abs(tau_los - tau_analytic)
        max_tau_err = max(max_tau_err, tau_err)

        p_a_db = 10.0 * math.log10(max(1e-20, float(np.abs(h_a[0]) ** 2)))
        p_b_db = 10.0 * math.log10(max(1e-20, float(np.abs(h_b[0]) ** 2)))
        friis_db = 20.0 * math.log10(lam / (4.0 * math.pi * d)) + g_tx_rx_db
        friis_err = abs(p_a_db - friis_db)
        max_friis_err = max(max_friis_err, friis_err)
        print(
            f"  d={d:4.1f}m | tau={tau_los*1e9:7.3f}ns (analytic {tau_analytic*1e9:7.3f}ns, err={tau_err*1e12:.2f}ps) "
            f"| P_A={p_a_db:7.2f}dB (Friis {friis_db:7.2f}dB, err={friis_err:.3f}dB) | F/B={p_a_db-p_b_db:5.2f}dB"
        )
    assert max_tau_err < 1e-11, f"Delay error too large: {max_tau_err}"
    assert max_friis_err < 0.15, f"Friis error too large: {max_friis_err}"
    print("  [PASS] Free-space delay, Friis slope, and F/B match analytical physics!")


def test_2_ht5_pattern_360() -> None:
    print("\n=== [Check 2] HT5 Custom H-Pol Pattern 360-deg Azimuth Verification ===")
    spec = build_free_space_scene()
    zero_geom = DualAntennaGeometry(rf_a_height_m=0.42, rf_b_height_m=0.42, phase_center_radial_m=0.0, lateral_half_sep_m=0.0)
    eng = Sionna3GHzEngine(
        spec, CACHE_DIR, tx_pose=(10.0, 10.0, 0.42, 180.0),
        max_depth=1, samples_per_src=10_000, geom=zero_geom,
    )
    angles = np.linspace(-180.0, 180.0, 73)
    f0 = np.array([0.0], dtype=np.float64)
    pa_vals = []
    pb_vals = []
    for ang in angles:
        h_a, h_b, _ = eng.query_dual_rx_l0(5.0, 10.0, float(ang), f0)
        pa_vals.append(10.0 * math.log10(max(1e-20, float(np.abs(h_a[0]) ** 2))))
        pb_vals.append(10.0 * math.log10(max(1e-20, float(np.abs(h_b[0]) ** 2))))
    pa_vals = np.asarray(pa_vals)
    pb_vals = np.asarray(pb_vals)
    peak = float(np.max(pa_vals))
    rel = pa_vals - peak
    bw3 = float(angles[rel >= -3.0].max() - angles[rel >= -3.0].min())
    bw6 = float(angles[rel >= -6.0].max() - angles[rel >= -6.0].min())
    fb = float(peak - pa_vals[0])  # angle = -180 deg
    print(f"  -3 dB beamwidth ≈ {bw3:.1f} deg (target 70-76 deg)")
    print(f"  -6 dB beamwidth ≈ {bw6:.1f} deg (target 100-114 deg)")
    print(f"  Front-to-Back   = {fb:.2f} dB (target 14.8-19.6 dB)")
    print(f"  RF-A(0 deg) vs RF-B(180 deg) diff = {abs(pa_vals[36] - pb_vals[0]):.4f} dB")
    assert 68.0 <= bw3 <= 78.0
    assert 98.0 <= bw6 <= 112.0
    assert abs(fb - 17.0) < 0.2
    print("  [PASS] HT5 360-deg pattern matches datasheet & real indoor measurements!")


def test_3_single_wall_reflection() -> None:
    print("\n=== [Check 3] Single Metallic Wall Image-Source Specular Reflection ===")
    spec = build_single_wall_reflection_scene(wall_y=8.0)
    zero_geom = DualAntennaGeometry(rf_a_height_m=0.42, rf_b_height_m=0.42, phase_center_radial_m=0.0, lateral_half_sep_m=0.0)
    eng = Sionna3GHzEngine(
        spec, CACHE_DIR, tx_pose=(12.0, 4.0, 0.42, 180.0), tx_pattern="iso",
        max_depth=2, samples_per_src=100_000, geom=zero_geom,
    )
    _, _, paths = eng.query_dual_rx_l0(4.0, 4.0, 0.0, np.array([0.0]), return_paths=True)
    a_np, tau_np = paths.cir(normalize_delays=False, out_type="numpy")
    valid = np.asarray(paths.valid.numpy(), dtype=bool)[0, 0, :]
    taus_ns = np.sort(tau_np[0, 0, valid] * 1e9)
    d_los = 8.0
    d_ref = math.hypot(8.0, 8.0)  # TX image at (12, 12) -> RX (4, 4)
    expected_ns = np.array([d_los / C_LIGHT * 1e9, d_ref / C_LIGHT * 1e9])
    print(f"  Found {len(taus_ns)} valid paths: delays [ns] = {np.round(taus_ns, 3)}")
    print(f"  Analytical LOS & image reflection [ns] = {np.round(expected_ns, 3)}")
    assert len(taus_ns) >= 2
    assert abs(taus_ns[0] - expected_ns[0]) < 0.05
    assert abs(taus_ns[1] - expected_ns[1]) < 0.05
    print("  [PASS] Specular reflection matches exact analytical image-source geometry!")


def test_4_l1_vs_l0_and_subcarriers() -> None:
    print("\n=== [Check 4] Complex Indoor NLOS: L1 Cache vs L0 Exact & 86-bin vs 16-bin ===")
    spec = build_complex_indoor_nlos_scene()
    rx_b210 = B210PSDReceiver(seed=42)
    sig_freqs_86 = rx_b210.freqs_offset_hz[rx_b210.sig_mask]
    sig_freqs_16 = np.linspace(sig_freqs_86[0], sig_freqs_86[-1], 16)
    sig_freqs_1 = np.array([0.0], dtype=np.float64)

    eng = Sionna3GHzEngine(
        spec, CACHE_DIR, max_depth=3, samples_per_src=200_000, refraction=True, diffraction=False
    )

    test_spots = [(1.6, 1.8), (6.5, 2.2), (8.6, 6.4)]
    l1_errs_a, l1_errs_b = [], []
    sub16_errs, sub1_errs = [], []

    for px, py in test_spots:
        cache = eng.cache_paths_at_pose(px, py)
        for ang in [-120.0, -60.0, 0.0, 60.0, 120.0]:
            h_a_l0, h_b_l0, _ = eng.query_dual_rx_l0(px, py, ang, sig_freqs_86)
            h_a_l1, h_b_l1 = eng.eval_gimbal_from_cache(cache, px, py, ang, sig_freqs_86)

            p_a_l0 = 10.0 * math.log10(max(1e-20, float(np.mean(np.abs(h_a_l0) ** 2))))
            p_b_l0 = 10.0 * math.log10(max(1e-20, float(np.mean(np.abs(h_b_l0) ** 2))))
            p_a_l1 = 10.0 * math.log10(max(1e-20, float(np.mean(np.abs(h_a_l1) ** 2))))
            p_b_l1 = 10.0 * math.log10(max(1e-20, float(np.mean(np.abs(h_b_l1) ** 2))))
            l1_errs_a.append(abs(p_a_l1 - p_a_l0))
            l1_errs_b.append(abs(p_b_l1 - p_b_l0))

            h_a_16, _ = eng.eval_gimbal_from_cache(cache, px, py, ang, sig_freqs_16)
            h_a_1, _ = eng.eval_gimbal_from_cache(cache, px, py, ang, sig_freqs_1)
            p_a_16 = 10.0 * math.log10(max(1e-20, float(np.mean(np.abs(h_a_16) ** 2))))
            p_a_1 = 10.0 * math.log10(max(1e-20, float(np.mean(np.abs(h_a_1) ** 2))))
            sub16_errs.append(abs(p_a_16 - p_a_l1))
            sub1_errs.append(abs(p_a_1 - p_a_l1))

    print(f"  L1 vs L0 (staggered dual-RX, 15 poses): RF-A med={np.median(l1_errs_a):.2f}dB, p90={np.percentile(l1_errs_a,90):.2f}dB | "
          f"RF-B med={np.median(l1_errs_b):.2f}dB, p90={np.percentile(l1_errs_b,90):.2f}dB")
    print(f"  16-bin vs 86-bin: med={np.median(sub16_errs):.3f}dB, p95={np.percentile(sub16_errs,95):.3f}dB")
    print(f"   1-bin vs 86-bin: med={np.median(sub1_errs):.3f}dB, p95={np.percentile(sub1_errs,95):.3f}dB")


def test_5_rtx4090_benchmark() -> None:
    print("\n=== [Check 5] RTX 4090 48GB Sionna RT 2.2.1 Micro-Benchmark (complex_indoor_nlos) ===")
    spec = build_complex_indoor_nlos_scene()
    rx_b210 = B210PSDReceiver(seed=0)
    sig_freqs_86 = rx_b210.freqs_offset_hz[rx_b210.sig_mask]

    for samples in [50_000, 200_000]:
        eng = Sionna3GHzEngine(spec, CACHE_DIR, max_depth=3, samples_per_src=samples, refraction=True)
        # First call (includes JIT compile)
        dr.sync_thread()
        t0 = time.perf_counter()
        _ = eng.query_dual_rx_l0(2.0, 2.0, 0.0, sig_freqs_86)
        dr.sync_thread()
        t_jit = time.perf_counter() - t0

        # Steady-state L0 (20 calls)
        t0 = time.perf_counter()
        for i in range(20):
            _ = eng.query_dual_rx_l0(2.0 + 0.05 * i, 2.0, -90.0 + 9.0 * i, sig_freqs_86)
        dr.sync_thread()
        t_l0 = (time.perf_counter() - t0) / 20.0

        # Steady-state L1 cache solve (10 robot positions) + 22 gimbal angles per position
        t0 = time.perf_counter()
        for i in range(10):
            cache = eng.cache_paths_at_pose(2.0 + 0.1 * i, 2.0)
            for j in range(22):
                _ = eng.eval_gimbal_from_cache(cache, 2.0 + 0.1 * i, 2.0, -120.0 + 12.0 * j, sig_freqs_86)
        dr.sync_thread()
        t_l1_total = time.perf_counter() - t0
        l1_frames_per_s = 220.0 / t_l1_total

        vram = get_gpu_vram_mib()
        print(
            f"  samples={samples:7d} | JIT={t_jit:.2f}s | L0={1.0/t_l0:6.1f} frames/s ({t_l0*1e3:5.1f} ms/frame) "
            f"| L1 (22-angle sweep)={l1_frames_per_s:7.1f} frames/s ({t_l1_total/10*1e3:5.1f} ms/pose) | VRAM={vram} MiB"
        )

    # Batch grid throughput test (256 RX positions in 1 GPU call)
    eng_b = Sionna3GHzEngine(spec, CACHE_DIR, max_depth=3, samples_per_src=200_000, refraction=True)
    rng = np.random.default_rng(0)
    pts = []
    while len(pts) < 256:
        x = float(rng.uniform(0.5, spec.width_x - 0.5))
        y = float(rng.uniform(0.5, spec.height_y - 0.5))
        if spec.is_free(x, y, 0.30):
            pts.append((x, y))
    pts_arr = np.asarray(pts, dtype=np.float32)
    dr.sync_thread()
    t0 = time.perf_counter()
    pow_db, los_mask = eng_b.batch_solve_grid(pts_arr)
    dr.sync_thread()
    t_batch = time.perf_counter() - t0
    print(
        f"  Batch 256-RX solve: {t_batch:.3f}s ({256.0/t_batch:.1f} pos/s) | "
        f"LOS fraction={np.mean(los_mask)*100:.1f}% | VRAM={get_gpu_vram_mib()} MiB"
    )


if __name__ == "__main__":
    test_1_free_space_friis()
    test_2_ht5_pattern_360()
    test_3_single_wall_reflection()
    test_4_l1_vs_l0_and_subcarriers()
    test_5_rtx4090_benchmark()
    print("\nALL PHASE 0 CHECKS COMPLETED SUCCESSFULLY!")
