<div align="center">

# WaveSeek: RF Source Seeking with a Physics-Guided Electromagnetic World Model

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](docs/requirements-rt.txt)
[![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20%285.03%20MiB%29-005CED.svg)](deployment/v3_omni_scaled/)
[![Benchmark](https://img.shields.io/badge/Benchmark-192%20Paired%20Indoor%20Tasks-2E8B57.svg)](reports/main/main.csv)

[Overview](#overview) •
[Method](#method) •
[Results](#experimental-results) •
[Hardware](#hardware-platform) •
[Getting Started](#getting-started) •
[Repository Structure](#repository-structure) •
[Citation](#citation)

</div>

<p align="center">
  <img src="assets/overview.jpg" alt="WaveSeek Overview: Physics-Guided Electromagnetic World Model and Closed-Loop RF Source Seeking" width="100%">
</p>

> **System Overview.** WaveSeek combines online 2D LiDAR geometry and dual-channel directional RF power measurements (`RF-A` / `RF-B`) in a **Physics-Guided Electromagnetic World Model** (*Spread Prediction*) to infer a power-offset-invariant source posterior, guide active POMDP waypoint and gimbal planning via Expected Information Gain, and autonomously decide when to terminate via a calibrated four-state stopping controller (*Control Decision*).

---

## Overview

Locating and approaching an unknown radio-frequency (RF) transmitter in cluttered, GPS-denied indoor environments is challenging due to non-line-of-sight (NLOS) blockage, wall penetration loss, multipath reflections, unknown transmit power, and unknown source height.

**WaveSeek** addresses active indoor RF source seeking for a stationary **3.0 GHz** omnidirectional transmitter **without** prior floorplans, wall material parameters, external localization infrastructure, or fixed absolute received-power thresholds:

- **Unknowns**: Transmitter 2D position $(x_{\mathrm{tx}}, y_{\mathrm{tx}})$, elevation $z_{\mathrm{tx}} \in [0.38, 0.95]\,\mathrm{m}$, and transmit power / receive-chain gain offset.
- **Onboard Sensing**: Real-time 2D LiDAR SLAM occupancy grid (`5.5 Hz`), wheel/IMU odometry, and back-to-back dual directional log-periodic antennas (`RF-A` / `RF-B`) mounted on a 1-DOF pan gimbal (`12 Hz` dual-channel PSD).
- **Headline Benchmark Results** (192 paired 3.0 GHz indoor tasks across standard rooms, complex multipath rooms, and external building geometries):
  - **80.2%** macro **SR@1 m** (**81.8%** pooled, 157 / 192 successes), **72.2%** **SR@0.5 m**, **0.701 SPL**, and **2.1%** false-stop rate (4 / 192).
  - Compact **5.03 MiB** total ONNX footprint (`1.30M` parameters) with **33.5 ms P50 / 68.2 ms P95** single-threaded CPU planning latency (15.2% of the 450 ms planning period).

---

## Method

WaveSeek operates as a closed-loop perception-and-control pipeline running at a `0.45 s` planning period with a `15 Hz` safety-filtered execution loop:

### 1. Spread Prediction & Spatial Keyframes
- **Geometry Encoder**: Encodes the local $16\,\mathrm{m} \times 16\,\mathrm{m}$ (`0.25 m` cell) 4-channel occupancy/free/EDT/unknown grid into a $16 \times 64 \times 64$ spatial feature map via dilated residual convolutions (cached across ticks when map updates are minor).
- **Environmental Geometry Features (`G1–G6`, 134-D)**: Extracts relative geometry (`G1`), 2D DDA line-of-sight wall traversal (`G2`), geodesic bypass paths on observed/partially observed grids (`G3`), up to 2 first-order specular reflection paths (`G4`), bilinearly sampled CNN geometry embeddings (`G5`), and directional antenna gains across up to 6 gimbal angle bins (`G6`).
- **Physics-Guided Electromagnetic World Model**: A residual MLP predicts per-angle mean residuals $\Delta\mu^{\mathrm{NN}}$, calibrated error scales $\sigma$, propagation regime scores, wall attenuation $\alpha_w$, and specular reflectivities $(\rho_1, \rho_2)$, synthesized in FP32 through an explicit 3-path analytical propagation backbone (direct + 2 specular reflections) across 3 Gauss-Legendre height quadrature nodes $z_j \in \{0.444, 0.665, 0.886\}\,\mathrm{m}$.
- **Spatial Keyframes**: Maintains up to 8 spatially separated keyframes ($\ge 0.65\,\mathrm{m}$ spacing), caching per-frame additive sufficient statistics $(s_0, s_1, s_2, s_{\log})$ for constant-time multi-frame belief updates.

### 2. Source Posterior Inference
- **Offset-Invariant Multivariate Student-$t$ Likelihood**: Analytically projects out unknown transmit power and constant channel-gain bias $b_c$ via a Helmert orthogonal complement without numerical integration, yielding exact shift invariance under arbitrary global power offsets ($y_i \to y_i + \Delta$) and robustness to multipath outliers ($\nu = 5.0$).
- **Gated Dual-Channel Fusion & Height Marginalization**: Adaptively weights `RF-B` according to observed angular variance, enforces a causal topological reachability prior from the live occupancy grid, and marginalizes transmitter height via 3-point Gauss-Legendre quadrature with probability-mass-preserving local grid refinement (`256` local candidates at `0.15 m` / `0.10 m` spacing).

### 3. Active POMDP Planning, Joint Stopping & Safe Control
- **Single-Batch Fast EIG Planning**: Evaluates candidate move-and-scan primitives (posterior mode approach, unknown-frontier exploration, lateral Mecanum parallax strafing, and in-place rescanning) in a single static `[256, 134]` batch using Gaussian moment-matched Expected Information Gain ($0.975$ mean Spearman rank correlation against a 2,048-sample Monte Carlo reference).
- **Calibrated Four-State Stopping (`Track → Verify → Hold → Stop`)**: Computes a 7-feature logistic stopping score $q_t$ combining 5 posterior/pose cues with dual-channel near-source power lift $L_t$ and short-window volatility $V_t$ (supervised at `0.75 m` geodesic distance, threshold $\tau = 0.69$ selected on validation trajectories, requiring $\ge 1.5\,\mathrm{m}$ travel, $\ge 2$ distinct viewpoints, and 4 consecutive confirmations).
- **A\* Path Planning & 15 Hz CBF-QP Safety Filter**: Projects targets onto the robot's reachable component on an inflated occupancy grid, solves holonomic velocity tracking via A\*, and enforces discrete-time Control Barrier Function (CBF) half-plane constraints with swept-trajectory braking verification.

---

## Experimental Results

### Benchmark Protocol
Evaluated on **192 paired 3.0 GHz indoor tasks** (65 s budget, 12 Hz dual-channel RF, `RF-B` equal-gain setup):
- **Standard Rooms (`proc_std64`)**: 16 procedural rooms × 4 episodes (64 tasks)
- **Complex Rooms (`proc_hard48`)**: 12 cluttered multi-room/multipath layouts × 4 episodes (48 tasks)
- **External Buildings (`icassp_30`)**: 20 real indoor floorplans from the IEEE ICASSP 2025 Indoor Radio Map Challenge re-simulated with full ray tracing × 4 episodes (80 tasks)

A trial counts as a **Success (`SR@r`)** only if the robot **autonomously stops** within the 65 s budget, without collision, and within geodesic navigable distance $d \le r$ of the transmitter's ground projection. Macro metrics are equal-weighted averages across the three suites; false stops (`FS`) are counted across all 192 tasks.

### Overall Comparison (192 Paired Tasks)

| Method | SR@1 m ↑ | SR@0.5 m ↑ | Reach ↑ | SPL ↑ | SoftSPL ↑ | False Stops ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [TrackerBots](https://doi.org/10.1002/rob.21857) | 70.2% | 65.1% | 71.4% | 0.610 | 0.686 | 42 (21.9%) |
| [Ly-RSS](https://doi.org/10.1109/JSEN.2026.3669512) | 70.4% | 67.1% | 70.9% | 0.608 | 0.694 | 42 (21.9%) |
| [PIRL-WIN](https://doi.org/10.1109/ICRA57147.2024.10611229) | 71.0% | 57.6% | 76.5% | 0.587 | 0.668 | **2 (1.0%)** |
| [RadioUNet-C](https://doi.org/10.1109/TWC.2021.3054977) | 60.9% | 52.8% | 70.9% | 0.543 | 0.724 | 16 (8.3%) |
| [IPP-Net](https://doi.org/10.1109/ICASSP49660.2025.10890663) | 29.4% | 28.2% | 73.0% | 0.262 | 0.674 | 5 (2.6%) |
| [TransPathNet](https://doi.org/10.1109/ICASSP49660.2025.10887939) | 53.8% | 45.5% | 72.7% | 0.481 | 0.692 | 5 (2.6%) |
| **WaveSeek (Ours)** | **80.2%** | **72.2%** | **83.1%** | **0.701** | **0.773** | 4 (2.1%) |

### Per-Environment Breakdown

| Suite | WaveSeek SR@1 m | WaveSeek SR@0.5 m | WaveSeek SPL | WaveSeek FS | Best Baseline SR@1 m |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Standard Rooms (64) | **84.4%** | 70.3% | **0.730** | 1 (1.6%) | 82.8% (TrackerBots / Ly-RSS) |
| Complex Rooms (48) | **68.8%** | **62.5%** | **0.563** | **0 (0.0%)** | 54.2% (PIRL-WIN) |
| External Buildings (80) | **87.5%** | **83.8%** | **0.811** | 3 (3.8%) | 82.5% (Ly-RSS) |
| **Macro Average (192)** | **80.2%** | **72.2%** | **0.701** | **4 (2.1%)** | **71.0% (PIRL-WIN)** |

### Sampling & Travel Efficiency

<p align="center">
  <img src="reports/figures/fig02.png" alt="RF Sampling and Travel Distance Efficiency Curves" width="95%">
</p>

### Mechanism Ablation Study (88 Hard & External NLOS Tasks)

| Configuration | Complex SR | External NLOS SR | Combined SR | Reach | SPL | False Stops |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full WaveSeek** | **68.8%** | **80.0%** | **73.9%** | 76.1% | **0.641** | 3 |
| w/o Topological Reachability Prior | 62.5% | 75.0% | 68.2% | 69.3% | 0.593 | 3 |
| Fixed Source Height (`0.665 m`) | 64.6% | 72.5% | 68.2% | 71.6% | 0.576 | 5 |
| Gaussian Likelihood (vs. Student-$t$) | 52.1% | 45.0% | 48.9% | **84.1%** | 0.406 | **2** |
| Fixed Scale ($\sigma = 5.5\,\mathrm{dB}$) | 50.0% | 65.0% | 56.8% | 59.1% | 0.490 | 12 |
| w/o Active EIG Planning | 54.2% | 67.5% | 60.2% | 67.0% | 0.528 | 3 |
| Single Channel (`RF-A` Only) | 45.8% | 65.0% | 54.5% | 65.9% | 0.448 | 3 |
| Rule-Based Stopping | 52.1% | 70.0% | 60.2% | 70.5% | 0.522 | 6 |

### Qualitative Posterior Evolution & Trajectories

<p align="center">
  <img src="reports/figures/fig13.png" alt="Qualitative Posterior Evolution and Seeking Trajectories" width="95%">
</p>

Full tables, component diagnostics, height-marginalization analysis, and interactive 192-episode offline replay are available in [`reports/main/`](reports/main/), [`reports/figures/`](reports/figures/), and [`reports/WaveSeek.md`](reports/WaveSeek.md).

---

## Hardware Platform

The simulator, observation model, and safety filter are aligned with our holonomic mobile RF-seeking robot specification ([`configs/real_robot_spec.yaml`](configs/real_robot_spec.yaml)):

| Subsystem | Specification |
| :--- | :--- |
| Mobile Chassis | 4-wheel omnidirectional Mecanum base (collision radius `0.28 m`) |
| 2D LiDAR | RPLIDAR A1 (`5.5 Hz`, 360 rays, `0.15–12.0 m`) |
| Pan Gimbal | 1-DOF servo gimbal (`[-124.5°, +145.5°]`, `110 ms` lag compensation) |
| Antennas | Dual back-to-back HTOOL HT5 PCB log-periodic (`180°` opposed, H-pol, `z = 0.40 / 0.45 m`, `0.07 m` radial offset) |
| RF Receiver | Ettus USRP B210 (`3.0 GHz`, `10 MHz` sample rate, 256-pt Hann FFT, `12 Hz` dual-channel PSD) |
| Onboard Compute | NVIDIA Jetson Xavier NX (ONNX → TensorRT FP16 target) |

---

## Getting Started

### 1. Environment Setup

Two Python 3.12 dependency specifications are provided under [`docs/`](docs/):

```bash
# Runtime, ONNX inference, simulation, and analysis environment
python3 -m venv .venv-rt
.venv-rt/bin/pip install -r docs/requirements-rt.txt

# Optional: model training environment (PyTorch / GPU)
python3 -m venv .venv-train
.venv-train/bin/pip install -r docs/requirements-train.txt
```

### 2. Optional Native C++ 2D DDA Kernel

The geometry feature pipeline automatically falls back to pure NumPy if the shared library is absent. To build the C++ accelerator:

```bash
g++ -O3 -shared -fPIC native/em_geometry_omni.cpp -o native/libem_geometry_omni.so
```

### 3. Unit Tests

Verify offset invariance, $D_4$ geometry symmetry, height marginalization, terminal stopping, and CBF-QP safety filtering:

```bash
PYTHONPATH=. .venv-rt/bin/python -m pytest tests/
```

### 4. Running Frozen Offline Simulations

```bash
# Single episode smoke test (writes outputs to a new timestamped folder under runs/)
./run.sh --count 1

# Full 192-episode WaveSeek evaluation (requires external ICASSP 2025 building geometries)
./run.sh --count 192 --jobs 8
```

> **Note on Large Assets.** Due to GitHub file-size limits, raw training datasets (`dataset_*`), raw external ICASSP 2025 building archives (`ICASSP2025_Dataset.zip`), intermediate simulation caches, and real-robot demonstration videos are excluded from this repository. All source code, frozen world-model ONNX weights (`deployment/v3_omni_scaled/`), stopping calibration parameters, main benchmark tables, and publication figures are included directly.

---

## Repository Structure

```text
WaveSeek/
├── assets/                          # Architecture overview figure
├── configs/                         # Physics alignment & robot hardware specifications
├── control/                         # Student-t likelihood, POMDP planner, stopping controller, CBF-QP filter
├── data/                            # Frozen stopping parameters, fitting & diagnostic analysis scripts
├── deployment/v3_omni_scaled/       # Frozen world-model ONNX modules (5.03 MiB total) & manifest
├── docs/                            # Runtime and training Python dependency lists
├── interfaces/                      # Mock control/telemetry server interface
├── models/                          # Electromagnetic world model, 134-D feature extractor & baselines
├── native/                          # C++ 2D DDA ray-tracing / A* kernel with NumPy fallback
├── releases/                        # Frozen evaluation metadata and summary reports
├── reports/                         # Main CSV tables, 14 figures, plotting source & interactive diagnostics
├── scripts/                         # Dataset generation, training, calibration, export & benchmark scripts
├── sim/                             # Sionna RT propagation, B210 receiver, LiDAR SLAM & room generators
├── tests/                           # Unit tests for physics invariance, safety, and stopping logic
├── tools/                           # Reproducible evaluation runner and integrity check entrypoints
└── run.sh                           # Convenience wrapper for offline simulation
```

---

## Citation

If you find WaveSeek useful in your research, please consider citing:

```bibtex
@article{waveseek2026,
  title   = {WaveSeek: RF Source Seeking with a Physics-Guided Electromagnetic World Model},
  author  = {WaveSeek Authors},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
