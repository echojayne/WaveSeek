"""Statistical Analysis (10,000-Resample Building-Clustered Bootstrap + Holm-Bonferroni) &
IEEE Communications Letters Publication Figure Generator.

Reads resumable JSONL results from `data/ieee_cl_results/`:
  - `proc_std64.jsonl`
  - `proc_hard48.jsonl`
  - `icassp_30.jsonl`
  - `icassp_35.jsonl`
  - `ablations.jsonl`
  - `ranplan_cross_sim_35ghz.json`

Outputs:
  - `data/ieee_cl_results/ieee_cl_stats_summary.json` (complete Table I, Table II, Table III & bootstrap CIs)
  - `data/ieee_cl_results/ieee_cl_fig1_efficiency_curves.png`
  - `data/ieee_cl_results/ieee_cl_fig2_cross_scenario_matrix.png`
  - `data/ieee_cl_results/ieee_cl_icassp_trajectories_mosaic.png`
  (and copies all 3 PNGs into the artifact directory if `--artifact-dir` is provided!)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.icassp_external_scenes import ICASSP_MANIFEST_PATH, load_icassp_building_spec

RESULTS_DIR = ROOT / "data" / "ieee_cl_results"

MAIN_7_METHODS = [
    "B3_Omni",
    "TrackerBots",
    "Ly_RSS",
    "PIRL_WIN",
    "RadioUNet_C",
    "IPP_Net",
    "TransPathNet",
    "V3_Omni",
]

DISPLAY_NAMES = {
    "B3_Omni": "B3-Omni (Analyt.)",
    "TrackerBots": "TrackerBots [JFR'19]",
    "Ly_RSS": "Ly-RSS [Sensors'26]",
    "PIRL_WIN": "PIRL-WIN† [ICRA'24]",
    "RadioUNet_C": "RadioUNet-C [TWC'21]",
    "IPP_Net": "IPP-Net [ICASSP'25]",
    "TransPathNet": "TransPathNet [ICASSP'25]",
    "V3_Omni": "V3-Omni (Ours)",
    "Abl_UncalStop": "w/o Val Stop Calib.",
    "Abl_FixedHeight": "w/o 3D Height Marg.",
    "Abl_GaussianLik": "w/o Student-t (Gauss)",
    "Abl_FixedSigma": "w/o Learned Sigma",
    "Abl_NoEIG": "w/o Location EIG",
    "Abl_SingleChanA": "w/o Dual-Ch (RF-A only)",
    "Abl_NoTopoReach": "w/o Causal Topo-Reach",
}

SHORT_NAMES = {
    "B3_Omni": "B3-Omni",
    "TrackerBots": "TrackerBots",
    "Ly_RSS": "Ly-RSS",
    "PIRL_WIN": "PIRL-WIN†",
    "RadioUNet_C": "RadioUNet-C",
    "IPP_Net": "IPP-Net",
    "TransPathNet": "TransPathNet",
    "V3_Omni": "V3-Omni",
}

MODEL_FOOTPRINT = {
    "B3_Omni": {"params_m": 0.0, "fp16_mb": 0.0},
    "TrackerBots": {"params_m": 0.0, "fp16_mb": 0.0},
    "Ly_RSS": {"params_m": 0.0, "fp16_mb": 0.0},
    "PIRL_WIN": {"params_m": 1.13, "fp16_mb": 2.15},
    "RadioUNet_C": {"params_m": 6.41, "fp16_mb": 12.83},
    "IPP_Net": {"params_m": 4.76, "fp16_mb": 9.53},
    "TransPathNet": {"params_m": 3.45, "fp16_mb": 6.90},
    "V3_Omni": {"params_m": 1.30, "fp16_mb": 2.59},
}

# Okabe-Ito / publication colorblind-safe palette (warm/ink high-contrast IEEE CL aesthetics)
METHOD_COLORS = {
    "V3_Omni": "#0072B2",       # Rich royal blue (Proposed — bold focal color)
    "PIRL_WIN": "#6A3D9A",      # Deep indigo-purple (Model-Free Physics-Informed RL)
    "IPP_Net": "#E69F00",       # Warm amber/gold
    "RadioUNet_C": "#009E73",   # Teal green
    "TransPathNet": "#CC79A7",  # Muted magenta
    "Ly_RSS": "#D55E00",        # Vermilion orange
    "TrackerBots": "#56B4E9",   # Sky cyan
    "B3_Omni": "#595959",       # Charcoal gray (Analytical control)
}

METHOD_LS = {
    "V3_Omni": "-",
    "PIRL_WIN": "--",
    "IPP_Net": "-",
    "RadioUNet_C": "--",
    "TransPathNet": "-.",
    "Ly_RSS": "-",
    "TrackerBots": ":",
    "B3_Omni": "--",
}

MAT_COLORS = {
    "itu_concrete": "#333333",
    "itu_brick": "#8C4A32",
    "itu_plasterboard": "#7A8288",
    "itu_glass": "#4DA6C8",
    "itu_metal": "#1F3B66",
    "itu_wood": "#9C6B3B",
}


def load_jsonl(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def summarize_records(records: List[Dict], method: str) -> Dict:
    rs = [r for r in records if r["method"] == method]
    n = len(rs)
    if n == 0:
        return {"n": 0}
    sr_s = 100.0 * sum(r["sr_stop"] for r in rs) / n
    sr_r = 100.0 * sum(r["sr_reach"] for r in rs) / n
    spl = float(np.mean([r["spl"] for r in rs]))
    spl_r = float(np.mean([r["spl_reach"] for r in rs]))
    sspl = float(np.mean([r["soft_spl"] for r in rs]))
    auc = float(np.mean([r["rf_auc"] for r in rs]))
    auc_r = float(np.mean([r["rf_auc_reach"] for r in rs]))
    fs = int(sum(r["false_stop"] for r in rs))
    col = int(sum(1 for r in rs if r["collisions"] > 0))
    succ_t = [r["sim_t_s"] for r in rs if r["sr_stop"]]
    tts = float(np.mean(succ_t)) if succ_t else float("nan")
    mean_t = float(np.mean([r["sim_t_s"] for r in rs]))
    mean_d = float(np.mean([r["wheel_dist_m"] for r in rs]))
    med_err = float(np.median([r["geo_final_dist_m"] for r in rs]))
    p50 = float(np.median([r["plan_p50_ms"] for r in rs]))
    p95 = float(np.median([r["plan_p95_ms"] for r in rs]))
    return {
        "n": n,
        "sr_stop_pct": round(sr_s, 2),
        "sr_reach_pct": round(sr_r, 2),
        "spl": round(spl, 4),
        "spl_reach": round(spl_r, 4),
        "soft_spl": round(sspl, 4),
        "rf_auc": round(auc, 4),
        "rf_auc_reach": round(auc_r, 4),
        "false_stop": fs,
        "false_stop_rate_pct": round(100.0 * fs / n, 2),
        "collisions": col,
        "tts_s": round(tts, 2) if math.isfinite(tts) else None,
        "mean_t_s": round(mean_t, 2),
        "mean_dist_m": round(mean_d, 2),
        "median_geo_final_m": round(med_err, 3),
        "plan_p50_ms": round(p50, 2),
        "plan_p95_ms": round(p95, 2),
    }


def clustered_bootstrap_ci(
    records: List[Dict],
    method: str,
    metric_key: str,
    scale: float = 1.0,
    n_boot: int = 10_000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Building/room-clustered bootstrap 95% CI (resamples whole buildings with replacement!)."""
    rs = [r for r in records if r["method"] == method]
    clusters = sorted({r["cluster_id"] for r in rs})
    c_vals = []
    c_counts = []
    for cid in clusters:
        vals = [float(r[metric_key]) * scale for r in rs if r["cluster_id"] == cid]
        c_vals.append(float(np.sum(vals)))
        c_counts.append(len(vals))
    c_vals_arr = np.asarray(c_vals, dtype=np.float64)
    c_cnt_arr = np.asarray(c_counts, dtype=np.float64)
    K = len(clusters)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, K, size=(n_boot, K))
    boot_means = np.sum(c_vals_arr[idx], axis=1) / np.sum(c_cnt_arr[idx], axis=1)
    pt = float(np.sum(c_vals_arr) / np.sum(c_cnt_arr))
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {"mean": round(pt, 4), "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4)}


def paired_clustered_bootstrap_diff(
    records: List[Dict],
    method_a: str,
    method_b: str,
    metric_key: str,
    scale: float = 1.0,
    n_boot: int = 10_000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Paired building-clustered bootstrap difference (method_a - method_b) + two-sided p-value."""
    map_a = {(r["cluster_id"], int(r["ep_idx"]), round(float(r.get("frequency_ghz", 3.0)), 2)): float(r[metric_key]) * scale for r in records if r["method"] == method_a}
    map_b = {(r["cluster_id"], int(r["ep_idx"]), round(float(r.get("frequency_ghz", 3.0)), 2)): float(r[metric_key]) * scale for r in records if r["method"] == method_b}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    clusters = sorted({k[0] for k in common})
    c_diff = []
    c_cnt = []
    for cid in clusters:
        ds = [map_a[k] - map_b[k] for k in common if k[0] == cid]
        c_diff.append(float(np.sum(ds)))
        c_cnt.append(len(ds))
    cd = np.asarray(c_diff, dtype=np.float64)
    cc = np.asarray(c_cnt, dtype=np.float64)
    K = len(clusters)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, K, size=(n_boot, K))
    boot_d = np.sum(cd[idx], axis=1) / np.sum(cc[idx], axis=1)
    pt = float(np.sum(cd) / np.sum(cc))
    lo, hi = np.percentile(boot_d, [2.5, 97.5])
    # Two-sided bootstrap p-value (exact sign-flip / percentile inversion)
    p_le = float(np.mean(boot_d <= 0.0))
    p_ge = float(np.mean(boot_d >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "n_paired": len(common),
        "n_clusters": K,
        "delta": round(pt, 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
        "p_raw": round(p_two, 5),
    }


def holm_bonferroni(p_dict: Dict[str, float]) -> Dict[str, float]:
    """Step-down Holm-Bonferroni family-wise error adjustment."""
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    prev_p = 0.0
    for rank, (k, p) in enumerate(items):
        p_adj = min(1.0, max(prev_p, p * (m - rank)))
        adj[k] = round(p_adj, 5)
        prev_p = p_adj
    return adj


def setup_ieee_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": ":",
        "figure.dpi": 300,
    })


def draw_floorplan(ax, spec) -> None:
    """Draw a crisp publication-grade building floorplan colored by ITU material."""
    ax.set_facecolor("#FAF8F5")
    for w in spec.walls:
        if w.name.startswith("outer_"):
            ax.plot([w.x0, w.x1], [w.y0, w.y1], color="#222222", lw=2.0, solid_capstyle="projecting", zorder=2)
        else:
            col = MAT_COLORS.get(w.material, "#444444")
            lw = 2.1 if "concrete" in w.material or "brick" in w.material else (1.4 if "glass" in w.material else 1.7)
            ls = "--" if "glass" in w.material else "-"
            ax.plot([w.x0, w.x1], [w.y0, w.y1], color=col, lw=lw, ls=ls, solid_capstyle="butt", zorder=2)
    for b in spec.obstacles:
        col = MAT_COLORS.get(b.material, "#555555")
        ax.add_patch(Rectangle((b.cx - 0.5 * b.sx, b.cy - 0.5 * b.sy), b.sx, b.sy, facecolor=col, edgecolor="none", alpha=0.85, zorder=2))
    ax.set_xlim(-0.2, spec.width_x + 0.2)
    ax.set_ylim(-0.2, spec.height_y + 0.2)
    ax.set_aspect("equal")


def make_fig1_efficiency_curves(
    hard48: List[Dict],
    ic80: List[Dict],
    ic30_traj: List[Dict],
    out_path: Path,
    showcase_bid: int = 25,
    showcase_ep: int = 2,
) -> None:
    """3-Panel IEEE CL Figure 1: (a) RF-Sweep Efficiency on Hard-48; (b) Distance Efficiency on External ICASSP-80 (3 GHz);
    (c) Real External NLOS Building Trajectory Comparison (3 GHz)."""
    setup_ieee_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.85), gridspec_kw={"width_ratios": [1.05, 1.05, 1.15]})

    # --- Panel (a): SR_stop(b) vs RF Acquisition Budget on Hard-48 ---
    ax = axes[0]
    b_grid = np.linspace(0, 780, 157)
    for m in MAIN_7_METHODS:
        rs = [r for r in hard48 if r["method"] == m]
        if not rs:
            continue
        sr_curve = [100.0 * sum(1 for r in rs if r["sr_stop"] and r["rf_acqs"] <= b) / len(rs) for b in b_grid]
        auc = float(np.mean([r["rf_auc"] for r in rs]))
        lw = 2.4 if m == "V3_Omni" else 1.45
        z = 5 if m == "V3_Omni" else 3
        ax.plot(
            b_grid, sr_curve, label=f"{SHORT_NAMES[m]} ({auc:.3f})",
            color=METHOD_COLORS[m], ls=METHOD_LS[m], lw=lw, zorder=z,
        )
    ax.set_title("(a) Hard-48: Success vs. RF Sweeps")
    ax.set_xlabel("RF Acquisition Budget (12 Hz frames)")
    ax.set_ylabel("Strict Autonomous-STOP SR (%)")
    ax.set_xlim(0, 780)
    ax.set_ylim(-2, 104)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, title="Method (RF-AUC)", title_fontsize=7.2)

    # --- Panel (b): SR_stop(d) vs Traveled Distance on External ICASSP-80 (3.0 GHz, 20 real buildings) ---
    ax = axes[1]
    d_grid = np.linspace(0, 26.0, 131)
    for m in MAIN_7_METHODS:
        rs = [r for r in ic80 if r["method"] == m]
        if not rs:
            continue
        sr_curve = [100.0 * sum(1 for r in rs if r["sr_stop"] and r["wheel_dist_m"] <= d) / len(rs) for d in d_grid]
        spl = float(np.mean([r["spl"] for r in rs]))
        lw = 2.4 if m == "V3_Omni" else 1.45
        z = 5 if m == "V3_Omni" else 3
        ax.plot(
            d_grid, sr_curve, label=f"{SHORT_NAMES[m]} ({spl:.3f})",
            color=METHOD_COLORS[m], ls=METHOD_LS[m], lw=lw, zorder=z,
        )
    ax.set_title("(b) External ICASSP-80: Success vs. Path")
    ax.set_xlabel("Traveled Distance Budget (m)")
    ax.set_ylabel("Strict Autonomous-STOP SR (%)")
    ax.set_xlim(0, 26.0)
    ax.set_ylim(-2, 104)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, title="Method (SPL)", title_fontsize=7.2)

    # --- Panel (c): External NLOS Building Trajectory Comparison (3.0 GHz) ---
    ax = axes[2]
    spec = load_icassp_building_spec(showcase_bid)
    draw_floorplan(ax, spec)
    cid = f"B{showcase_bid:02d}"
    ep_recs = {r["method"]: r for r in ic30_traj if r["cluster_id"] == cid and int(r["ep_idx"]) == showcase_ep}
    showcase_methods = ["B3_Omni", "Ly_RSS", "PIRL_WIN", "IPP_Net", "V3_Omni"]
    ref_r = next(iter(ep_recs.values())) if ep_recs else None
    if ref_r is not None:
        sx, sy, _ = ref_r["robot_start"]
        tx, ty, _ = ref_r["tx_pose"]
        ax.add_patch(Circle((tx, ty), 1.0, facecolor="#2CA02C", edgecolor="#2CA02C", alpha=0.14, lw=1.0, ls="--", zorder=2))
        ax.scatter([sx], [sy], marker="*", s=110, color="#111111", zorder=8, label="Start")
        ax.scatter([tx], [ty], marker="X", s=85, color="#D62728", edgecolor="white", lw=0.6, zorder=9, label="TX")

        for m in showcase_methods:
            r = ep_recs.get(m)
            if not r or not r.get("traj_xy"):
                continue
            tr = np.asarray(r["traj_xy"], dtype=np.float32)
            lw = 2.3 if m == "V3_Omni" else 1.45
            z = 7 if m == "V3_Omni" else 5
            tag = "OK" if r["sr_stop"] else ("FS" if r["false_stop"] else "TO")
            ax.plot(
                tr[:, 0], tr[:, 1], color=METHOD_COLORS[m], ls=METHOD_LS[m], lw=lw, zorder=z, alpha=0.92,
                label=f"{SHORT_NAMES[m]} ({tag}, {r['sim_t_s']:.0f}s)",
            )
            mk = "o" if r["sr_stop"] else ("s" if r["false_stop"] else "^")
            ax.scatter([tr[-1, 0]], [tr[-1, 1]], marker=mk, s=36, color=METHOD_COLORS[m], edgecolor="white", lw=0.6, zorder=z + 1)

        ax.set_title(f"(c) External NLOS {cid} ($\\ell$={ref_r['start_geo_dist_m']:.1f}m, {ref_r['n_walls_los']}w)")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.5, ncol=1)

    fig.tight_layout(pad=1.0)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_cross_scenario_and_ablations(
    stats: Dict,
    out_path: Path,
) -> None:
    """3-Panel IEEE CL Figure 2: (a) Cross-Scenario SR_stop with 95% Clustered Bootstrap CIs;
    (b) SPL vs. CPU P95 Latency Pareto Frontier; (c) Table II Mechanism Ablation Impact."""
    setup_ieee_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.05), gridspec_kw={"width_ratios": [1.35, 1.0, 1.05]})

    # --- Panel (a): Mirrored SPL (upward ↑) vs. False-Stop Rate (downward ↓) across all 3 pure-3GHz scenarios ---
    ax = axes[0]
    scen_keys = ["proc_std64", "proc_hard48", "icassp_80"]
    scen_labels = ["Std-64\n(16 Rooms)", "Hard-48\n(12 Mazes)", "ICASSP-80\n(20 Real Bldgs)"]
    x = np.arange(len(scen_keys))
    n_m = len(MAIN_7_METHODS)
    w_bar = 0.80 / n_m

    # Subtle shaded safety-budget zone (-5% to 0%) & unsafe false-stop region (below -5%)
    ax.axhspan(-5.0, 0.0, color="#2CA02C", alpha=0.08, zorder=1)
    ax.axhspan(-54.0, -5.0, color="#D62728", alpha=0.045, zorder=1)
    ax.axhline(0.0, color="#222222", lw=1.0, zorder=4)
    ax.axhline(-5.0, color="#2CA02C", ls="--", lw=0.9, alpha=0.85, zorder=2)

    for mi, m in enumerate(MAIN_7_METHODS):
        spl_vals = [stats["table1"][sk][m]["spl"] * 100.0 for sk in scen_keys]
        fs_vals = [-stats["table1"][sk][m]["false_stop_rate_pct"] for sk in scen_keys]
        offs = (mi - 0.5 * (n_m - 1)) * w_bar
        ec = "#111111" if m == "V3_Omni" else "none"
        lw_b = 0.95 if m == "V3_Omni" else 0.0
        # Upward: SPL (×100) — higher is better
        ax.bar(
            x + offs, spl_vals, width=w_bar * 0.92, color=METHOD_COLORS[m], edgecolor=ec, linewidth=lw_b,
            label=SHORT_NAMES[m], zorder=3,
        )
        # Downward: False-Stop Rate (%) — hatched so safety violation jumps out visually
        ax.bar(
            x + offs, fs_vals, width=w_bar * 0.92, color=METHOD_COLORS[m], alpha=0.58,
            edgecolor=("#111111" if m == "V3_Omni" else "#444444"), linewidth=(0.8 if m == "V3_Omni" else 0.45),
            hatch="////", zorder=3,
        )
        if m == "V3_Omni":
            for xi, sv in zip(x, spl_vals):
                ax.text(xi + offs, sv + 2.0, f"{sv:.1f}", ha="center", va="bottom",
                        fontsize=6.5, fontweight="bold", color="#005587", zorder=6)

    ax.set_xticks(x)
    ax.set_xticklabels(scen_labels)
    ax.set_ylim(-54, 96)
    ax.set_yticks([-45, -30, -15, -5, 0, 20, 40, 60, 80])
    ax.set_yticklabels(["45%", "30%", "15%", "5%", "0", "20", "40", "60", "80"])
    ax.set_ylabel("False-Stop ↓ (%)    |    SPL ↑ (×100)")
    ax.set_title("(a) Cross-Scenario Efficiency (SPL ↑) & Risk (FS ↓)")
    ax.text(2.43, -7.2, "5% risk cap", ha="right", va="top", fontsize=6.2, color="#1F7A1F", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=4, fontsize=6.1, frameon=True, facecolor="white", framealpha=0.92, columnspacing=0.8, handlelength=1.4)

    # --- Panel (b): Macro-Average SPL vs. CPU P95 Latency (Pareto Frontier) ---
    ax = axes[1]
    all_spls = [stats["macro_avg"][m]["spl"] for m in MAIN_7_METHODS]
    y_lo = min(0.392, min(all_spls) - 0.055)
    y_hi = max(0.696, max(all_spls) + 0.065)
    y_span = y_hi - y_lo
    offsets_b = {
        "V3_Omni": (8.5, 0.030 * y_span, "left"),
        "PIRL_WIN": (0.2, -0.170 * y_span, "left"),
        "Ly_RSS": (8.5, 0.085 * y_span, "left"),
        "TrackerBots": (-4.5, 0.115 * y_span, "left"),
        "B3_Omni": (3.5, -0.075 * y_span, "left"),
        "IPP_Net": (9.0, -0.085 * y_span, "left"),
        "RadioUNet_C": (2.5, 0.095 * y_span, "left"),
        "TransPathNet": (-4.0, 0.075 * y_span, "center"),
    }
    for m in MAIN_7_METHODS:
        ms = stats["macro_avg"][m]
        lat = ms["plan_p95_ms"]
        spl = ms["spl"]
        mb = MODEL_FOOTPRINT[m]["fp16_mb"]
        sz = 55.0 + 18.0 * mb
        ec = "#111111" if m == "V3_Omni" else "white"
        ax.scatter([lat], [spl], s=sz, color=METHOD_COLORS[m], edgecolor=ec, lw=1.2, zorder=5)
        dx_t, dy_t, ha_t = offsets_b.get(m, (2.0, 0.006, "left"))
        lbl = f"{SHORT_NAMES[m]}\n({mb:.1f} MB)" if mb > 0 else f"{SHORT_NAMES[m]}\n(Analyt./SMC)"
        ann_kw = dict(fontsize=6.5, fontweight=("bold" if m == "V3_Omni" else "normal"), color="#222222", ha=ha_t, zorder=6)
        if m in ("V3_Omni", "PIRL_WIN", "Ly_RSS", "TrackerBots", "RadioUNet_C", "IPP_Net"):
            ann_kw["arrowprops"] = dict(arrowstyle="-", color="#888888", lw=0.6, shrinkA=2, shrinkB=5)
        ax.annotate(lbl, (lat, spl), xytext=(lat + dx_t, spl + dy_t), **ann_kw)
    ax.axvline(45.0, color="#777777", ls="--", lw=1.0, alpha=0.8)
    ax.text(47.0, y_lo + 0.18 * y_span, "Real-time\n45 ms cap", fontsize=6.6, color="#555555",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85))
    ax.set_xlim(-2, 112)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("Median Per-Tick CPU P95 Latency (ms)")
    ax.set_ylabel("3-Scenario Macro-Average SPL")
    ax.set_title("(b) Accuracy–Efficiency–Footprint Trade-Off")

    # --- Panel (c): Table II Mechanism Ablation Impact on Combined Hard-48 + ICASSP-80 NLOS (88 pure-3GHz eps) ---
    ax = axes[2]
    abl_rows = stats["table2_ablations"]["combined_88"]
    full_sr = abl_rows["V3_Omni"]["sr_stop_pct"]
    full_spl = abl_rows["V3_Omni"]["spl"]
    abl_order = ["Abl_NoTopoReach", "Abl_UncalStop", "Abl_FixedHeight", "Abl_SingleChanA", "Abl_NoEIG", "Abl_GaussianLik", "Abl_FixedSigma", "B3_Omni"]
    y_pos = np.arange(len(abl_order))
    d_sr = [abl_rows[k]["sr_stop_pct"] - full_sr for k in abl_order]
    d_spl = [(abl_rows[k]["spl"] - full_spl) * 100.0 for k in abl_order]

    h = 0.36
    ax.barh(y_pos - 0.5 * h, d_sr, height=h, color="#0072B2", alpha=0.88, label="ΔSR_stop (pp)", zorder=3)
    ax.barh(y_pos + 0.5 * h, d_spl, height=h, color="#E69F00", alpha=0.88, label="ΔSPL (×100)", zorder=3)
    ax.axvline(0.0, color="#222222", lw=1.0, zorder=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([DISPLAY_NAMES[k] for k in abl_order], fontsize=7.4)
    ax.set_xlabel("Change vs. Full V3-Omni (Hard-48 + ICASSP-80 NLOS)")
    ax.set_title(f"(c) Mechanism Ablation (Full: SR={full_sr:.1f}%, SPL={full_spl:.3f})")
    ax.legend(loc="lower left", fontsize=6.8, frameon=True, facecolor="white")

    fig.tight_layout(pad=1.0)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_icassp_mosaic(ic35: List[Dict], out_path: Path) -> None:
    """3x4 Visual Mosaic of 12 diverse real ICASSP 2025 buildings (3.5 GHz deep NLOS episodes)."""
    setup_ieee_style()
    # Deterministic geometric spacing across the 20 pre-registered buildings (no outcome cherry-picking!)
    chosen_bids = [1, 3, 4, 7, 9, 11, 13, 15, 17, 20, 22, 25]
    fig, axes = plt.subplots(3, 4, figsize=(14.5, 10.6))
    show_m = ["Ly_RSS", "PIRL_WIN", "IPP_Net", "V3_Omni"]

    for ax, bid in zip(axes.ravel(), chosen_bids):
        spec = load_icassp_building_spec(bid)
        draw_floorplan(ax, spec)
        cid = f"B{bid:02d}"
        # Pick ep_idx == 2 (first pre-registered deep NLOS episode of each building!)
        recs = {r["method"]: r for r in ic35 if r["cluster_id"] == cid and int(r["ep_idx"]) == 2}
        if not recs:
            ax.set_title(f"{cid} (no data)")
            continue
        r0 = next(iter(recs.values()))
        sx, sy, _ = r0["robot_start"]
        tx, ty, _ = r0["tx_pose"]
        ax.add_patch(Circle((tx, ty), 1.0, facecolor="#2CA02C", edgecolor="#2CA02C", alpha=0.14, lw=0.9, ls="--", zorder=2))
        ax.scatter([sx], [sy], marker="*", s=85, color="#111111", zorder=8)
        ax.scatter([tx], [ty], marker="X", s=65, color="#D62728", edgecolor="white", lw=0.5, zorder=9)

        for m in show_m:
            r = recs.get(m)
            if not r or not r.get("traj_xy"):
                continue
            tr = np.asarray(r["traj_xy"], dtype=np.float32)
            lw = 2.1 if m == "V3_Omni" else 1.25
            z = 7 if m == "V3_Omni" else 5
            ax.plot(tr[:, 0], tr[:, 1], color=METHOD_COLORS[m], ls=METHOD_LS[m], lw=lw, zorder=z, alpha=0.90)
            mk = "o" if r["sr_stop"] else ("s" if r["false_stop"] else "^")
            ax.scatter([tr[-1, 0]], [tr[-1, 1]], marker=mk, s=26, color=METHOD_COLORS[m], edgecolor="white", lw=0.5, zorder=z + 1)

        v3r = recs.get("V3_Omni")
        v3_tag = f"V3:{'OK' if v3r['sr_stop'] else 'X'} {v3r['spl']:.2f}" if v3r else ""
        ax.set_title(f"{cid} NLOS ($\\ell$={r0['start_geo_dist_m']:.1f}m, {r0['n_walls_los']}w) | {v3_tag}", fontsize=8.2)
        ax.set_xticks([0, 8, 16])
        ax.set_yticks([0, 8, 16])

    # Shared figure legend at top
    handles = [
        plt.Line2D([0], [0], color=METHOD_COLORS[m], ls=METHOD_LS[m], lw=(2.3 if m == "V3_Omni" else 1.5), label=DISPLAY_NAMES[m])
        for m in show_m
    ]
    handles.extend([
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#111111", markersize=10, label="Start"),
        plt.Line2D([0], [0], marker="X", color="w", markerfacecolor="#D62728", markersize=8, label="TX"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#444444", markersize=6, label="OK Stop"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#444444", markersize=6, label="Timeout"),
    ])
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=True, facecolor="white", fontsize=8.5, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Embodied 3 GHz RF Tracking on 12 External Real ICASSP-2025 Buildings (Deep NLOS)", y=1.022, fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def make_fig3_risk_coverage(
    val_calib: Dict,
    stats: Dict,
    out_path: Path,
    pirl_dir: Optional[Path] = None,
) -> None:
    """2-Panel Risk-Performance Figure (Codex IEEE CL Recommendation):
    (a) LORO Val-12 Risk-Coverage curves (SR_stop vs. FalseStop%) showing matched-risk dominance;
    (b) Blind Confirmatory Test Risk-Performance scatter (Hard-48 + ICASSP-3.0 + ICASSP-3.5 pooled)."""
    setup_ieee_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.85))

    # --- Panel (a): LORO Val-12 Risk-Coverage Curve (SR_stop % vs FalseStop %) ---
    ax = axes[0]
    ax.axvspan(0.0, 5.0, color="#2CA02C", alpha=0.09, zorder=1, label="≤5% Risk Budget")
    ax.axvline(5.0, color="#2CA02C", ls="--", lw=1.1, zorder=2)

    for m in MAIN_7_METHODS:
        if m == "PIRL_WIN":
            p_base = pirl_dir if pirl_dir is not None else (ROOT / "deployment" / "baselines" / "pirl_win")
            pirl_val_p = p_base / "val12_validation.json"
            if not pirl_val_p.exists():
                continue
            pv = json.loads(pirl_val_p.read_text(encoding="utf-8"))
            ck = pv["selected_ckpt"]
            rc_pts = pv["checkpoints"][ck]["rc_curve"]
            raw_pairs = [(p["fs"] * 100.0, p["sr"] * 100.0) for p in rc_pts]
            op_p = pv["checkpoints"][ck]["best_fs_le_4p5pct"]
            pts_s = sorted(raw_pairs, key=lambda x: (x[0], -x[1]))
            env_x, env_y = [], []
            best_y = -1.0
            for fx, sy in pts_s:
                if sy >= best_y:
                    env_x.append(fx)
                    env_y.append(sy)
                    best_y = sy
            max_fs = max(p[0] for p in raw_pairs)
            if env_x and max_fs > env_x[-1]:
                env_x.append(max_fs)
                env_y.append(env_y[-1])
            ax.plot(env_x, env_y, color=METHOD_COLORS[m], ls=METHOD_LS[m], lw=1.6, zorder=5, label=SHORT_NAMES[m])
            ax.scatter([op_p["fs"] * 100.0], [op_p["sr"] * 100.0], marker="*", s=85,
                       color=METHOD_COLORS[m], edgecolor="#111111", lw=0.7, zorder=7)
            continue
        if m not in val_calib:
            continue
        cf = val_calib[m]["cal_full"]
        pts = cf["rc_curve_k3"]
        # Sort by false-stop rate ascending and take upper Pareto envelope (include star op if higher!)
        raw_pairs = [(p["fs"] * 100.0, p["sr"] * 100.0) for p in pts]
        op = cf.get("best_op_fs_le_5pct")
        if op:
            raw_pairs.append((op["val_loro_fs"], op["val_loro_sr"]))
        pts_s = sorted(raw_pairs, key=lambda x: (x[0], -x[1]))
        env_x, env_y = [], []
        best_y = -1.0
        for fx, sy in pts_s:
            if sy >= best_y:
                env_x.append(fx)
                env_y.append(sy)
                best_y = sy
        # Extend flat right tail to max plotted false-stop of this method for clarity
        max_fs = max(p[0] for p in raw_pairs)
        if env_x and max_fs > env_x[-1]:
            env_x.append(max_fs)
            env_y.append(env_y[-1])
        lw = 2.4 if m == "V3_Omni" else 1.45
        z = 6 if m == "V3_Omni" else 4
        ax.plot(env_x, env_y, color=METHOD_COLORS[m], ls=METHOD_LS[m], lw=lw, zorder=z, label=SHORT_NAMES[m])
        if op:
            ax.scatter(
                [op["val_loro_fs"]], [op["val_loro_sr"]],
                marker="*", s=(140 if m == "V3_Omni" else 75),
                color=METHOD_COLORS[m], edgecolor="#111111", lw=0.7, zorder=z + 2,
            )

    ax.set_title("(a) Val-12 Risk–Performance (★ = Matched ≤5% Op.)")
    ax.set_xlabel("Episode False-Stop Rate (%)")
    ax.set_ylabel("Strict Autonomous-STOP SR (%)")
    ax.set_xlim(-0.8, 34.0)
    ax.set_ylim(-2, 78)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0, ncol=2)

    # --- Panel (b): Pooled Unseen Complex + External Test (Hard-48 + ICASSP-80 = 128 pure-3GHz eps) ---
    ax = axes[1]
    ax.axvspan(0.0, 5.0, color="#2CA02C", alpha=0.09, zorder=1)
    ax.axvline(5.0, color="#2CA02C", ls="--", lw=1.1, zorder=2)

    t1 = stats["table1"]
    pool_keys = ["proc_hard48", "icassp_80"]
    offsets_rc = {
        "V3_Omni": (1.8, 2.2),
        "PIRL_WIN": (0.8, 3.8),
        "B3_Omni": (1.6, -1.5),
        "IPP_Net": (-4.8, -1.2),
        "RadioUNet_C": (2.0, -5.0),
        "TransPathNet": (3.2, -1.0),
        "Ly_RSS": (-7.2, 2.5),
        "TrackerBots": (-6.6, -5.2),
    }
    sr_vals_rc = []
    for m in MAIN_7_METHODS:
        n_tot = sum(t1[sk][m]["n"] for sk in pool_keys if sk in t1)
        if n_tot == 0:
            continue
        sr_cnt = sum(round(t1[sk][m]["sr_stop_pct"] * t1[sk][m]["n"] / 100.0) for sk in pool_keys if sk in t1)
        fs_cnt = sum(t1[sk][m]["false_stop"] for sk in pool_keys if sk in t1)
        sr_p = 100.0 * sr_cnt / n_tot
        fs_p = 100.0 * fs_cnt / n_tot
        sr_vals_rc.append(sr_p)
        sz = 145 if m == "V3_Omni" else 78
        ec = "#111111" if m == "V3_Omni" else "white"
        ax.scatter([fs_p], [sr_p], s=sz, color=METHOD_COLORS[m], edgecolor=ec, lw=1.2, zorder=6)
        dx, dy = offsets_rc.get(m, (0.8, 1.0))
        ann_kw = dict(fontsize=6.7, fontweight=("bold" if m == "V3_Omni" else "normal"), color="#222222")
        if m in ("V3_Omni", "PIRL_WIN", "IPP_Net", "TransPathNet", "RadioUNet_C"):
            ann_kw["arrowprops"] = dict(arrowstyle="-", color="#888888", lw=0.6, shrinkA=2, shrinkB=5)
        ax.annotate(
            f"{SHORT_NAMES[m]}\n({sr_p:.1f}%, FS {fs_p:.1f}%)",
            (fs_p, sr_p), xytext=(fs_p + dx, sr_p + dy), **ann_kw,
        )

    ax.set_title("(b) Unseen Hard + External Test (128 Paired 3 GHz Eps)")
    ax.set_xlabel("Episode False-Stop Rate (%)")
    ax.set_ylabel("Strict Autonomous-STOP SR (%)")
    ax.set_xlim(-1.0, 28.0)
    y_lo_rc = min(44.0, min(sr_vals_rc) - 6.0) if sr_vals_rc else 44.0
    y_hi_rc = max(81.0, max(sr_vals_rc) + 8.0) if sr_vals_rc else 81.0
    ax.set_ylim(y_lo_rc, y_hi_rc)

    fig.tight_layout(pad=1.0)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default=str(RESULTS_DIR))
    parser.add_argument("--pirl-dir", type=str, default=str(ROOT / "deployment" / "baselines" / "pirl_win"))
    parser.add_argument("--artifact-dir", type=str, default=None)
    parser.add_argument("--artifact-prefix", type=str, default="")
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    pirl_dir = Path(args.pirl_dir)

    std64 = load_jsonl(res_dir / "proc_std64.jsonl")
    hard48 = load_jsonl(res_dir / "proc_hard48.jsonl")
    ic30 = load_jsonl(res_dir / "icassp_30.jsonl")
    ic35 = load_jsonl(res_dir / "icassp_35.jsonl")
    ic30_traj = load_jsonl(res_dir / "icassp_30_mosaic_traj.jsonl")
    if not ic30_traj:
        ic30_traj = [r for r in ic30 if r.get("traj_xy")]
    abls = load_jsonl(res_dir / "ablations.jsonl")
    abls_ic30 = load_jsonl(res_dir / "abl_icassp30_nlos.jsonl")
    if not abls_ic30 and abls:
        abls_ic30 = [r for r in abls if r.get("suite") == "abl_icassp30_nlos"]
    ranplan_p = res_dir / "ranplan_cross_sim_35ghz.json"
    if not ranplan_p.exists():
        ranplan_p = RESULTS_DIR / "ranplan_cross_sim_35ghz.json"
    ranplan = json.loads(ranplan_p.read_text(encoding="utf-8")) if ranplan_p.exists() else {}

    all192 = std64 + hard48 + ic30
    suites = {
        "proc_std64": std64,
        "proc_hard48": hard48,
        "icassp_80": ic30,
        "icassp_80_nlos": [r for r in ic30 if r["difficulty"] == "nlos"],
        "pooled_192": all192,
        "icassp_30": ic30,
        "icassp_35": ic35,
    }

    table1: Dict[str, Dict[str, Dict]] = {}
    boot_ci: Dict[str, Dict[str, Dict]] = {}
    paired_tests: Dict[str, Dict[str, Dict]] = {}

    for sk, recs in suites.items():
        if not recs:
            continue
        table1[sk] = {}
        boot_ci[sk] = {}
        for m in MAIN_7_METHODS:
            table1[sk][m] = summarize_records(recs, m)
            if table1[sk][m]["n"] > 0:
                boot_ci[sk][m] = {
                    "sr_stop": clustered_bootstrap_ci(recs, m, "sr_stop", scale=100.0, n_boot=args.n_boot),
                    "spl": clustered_bootstrap_ci(recs, m, "spl", scale=1.0, n_boot=args.n_boot),
                    "rf_auc": clustered_bootstrap_ci(recs, m, "rf_auc", scale=1.0, n_boot=args.n_boot),
                }

        # Paired clustered bootstrap V3_Omni vs each of the 6 baselines + Holm-Bonferroni!
        paired_tests[sk] = {}
        for metric_k, sc in [("sr_stop", 100.0), ("spl", 1.0), ("rf_auc", 1.0)]:
            raw_p = {}
            res_m = {}
            for b_m in MAIN_7_METHODS:
                if b_m == "V3_Omni":
                    continue
                d = paired_clustered_bootstrap_diff(recs, "V3_Omni", b_m, metric_k, scale=sc, n_boot=args.n_boot)
                res_m[b_m] = d
                raw_p[b_m] = d["p_raw"]
            adj_p = holm_bonferroni(raw_p)
            for b_m in res_m:
                res_m[b_m]["p_holm"] = adj_p[b_m]
            paired_tests[sk][metric_k] = res_m

    # Macro-average across the 3 pure-3.0 GHz indoor primary benchmarks (Std-64, Hard-48, External ICASSP-80)
    macro_avg: Dict[str, Dict] = {}
    prim_keys = ["proc_std64", "proc_hard48", "icassp_80"]
    for m in MAIN_7_METHODS:
        avail = [table1[sk][m] for sk in prim_keys if sk in table1 and table1[sk][m]["n"] > 0]
        if not avail:
            continue
        macro_avg[m] = {
            "sr_stop_pct": round(float(np.mean([a["sr_stop_pct"] for a in avail])), 2),
            "sr_reach_pct": round(float(np.mean([a["sr_reach_pct"] for a in avail])), 2),
            "spl": round(float(np.mean([a["spl"] for a in avail])), 4),
            "soft_spl": round(float(np.mean([a["soft_spl"] for a in avail])), 4),
            "rf_auc": round(float(np.mean([a["rf_auc"] for a in avail])), 4),
            "false_stop_total": int(sum(a["false_stop"] for a in avail)),
            "n_total": int(sum(a["n"] for a in avail)),
            "collisions_total": int(sum(a["collisions"] for a in avail)),
            "plan_p50_ms": round(float(np.mean([a["plan_p50_ms"] for a in avail])), 2),
            "plan_p95_ms": round(float(np.mean([a["plan_p95_ms"] for a in avail])), 2),
            "params_m": MODEL_FOOTPRINT[m]["params_m"],
            "fp16_mb": MODEL_FOOTPRINT[m]["fp16_mb"],
        }

    # Table II Mechanism Ablations: pair Hard-48 + ICASSP-80 NLOS-40 (88 paired pure-3.0 GHz episodes!)
    abl_hard = [r for r in abls if r["suite"] == "abl_hard48"] + [r for r in hard48 if r["method"] in ("V3_Omni", "B3_Omni")]
    abl_ic30 = [r for r in abls_ic30 if r["suite"] == "abl_icassp30_nlos"] + [
        r for r in ic30 if r["difficulty"] == "nlos" and r["method"] in ("V3_Omni", "B3_Omni")
    ]
    abl_comb = abl_hard + abl_ic30
    abl_all_methods = ["V3_Omni", "Abl_NoTopoReach", "Abl_UncalStop", "Abl_FixedHeight", "Abl_GaussianLik", "Abl_FixedSigma", "Abl_NoEIG", "Abl_SingleChanA", "B3_Omni"]
    table2 = {"hard48": {}, "icassp80_nlos40": {}, "combined_88": {}, "paired_vs_v3_combined88": {}}
    for label, sub in [("hard48", abl_hard), ("icassp80_nlos40", abl_ic30), ("combined_88", abl_comb)]:
        for m in abl_all_methods:
            table2[label][m] = summarize_records(sub, m)
    for m in abl_all_methods:
        if m == "V3_Omni":
            continue
        table2["paired_vs_v3_combined88"][m] = {
            "sr_stop": paired_clustered_bootstrap_diff(abl_comb, "V3_Omni", m, "sr_stop", scale=100.0, n_boot=args.n_boot),
            "spl": paired_clustered_bootstrap_diff(abl_comb, "V3_Omni", m, "spl", scale=1.0, n_boot=args.n_boot),
            "rf_auc": paired_clustered_bootstrap_diff(abl_comb, "V3_Omni", m, "rf_auc", scale=1.0, n_boot=args.n_boot),
        }

    # Archive optional 3.0 -> 3.5 GHz transfer delta in JSON (not part of primary 3-GHz tables)
    freq_transfer: Dict[str, Dict] = {}
    for m in MAIN_7_METHODS:
        if m in table1.get("icassp_30", {}) and m in table1.get("icassp_35", {}):
            t30, t35 = table1["icassp_30"][m], table1["icassp_35"][m]
            freq_transfer[m] = {
                "sr_30": t30["sr_stop_pct"],
                "sr_35": t35["sr_stop_pct"],
                "delta_sr_pp": round(t35["sr_stop_pct"] - t30["sr_stop_pct"], 2),
                "spl_30": t30["spl"],
                "spl_35": t35["spl"],
                "delta_spl": round(t35["spl"] - t30["spl"], 4),
            }

    stats = {
        "table1": table1,
        "macro_avg": macro_avg,
        "bootstrap_ci": boot_ci,
        "paired_tests_vs_v3": paired_tests,
        "freq_transfer_30_to_35": freq_transfer,
        "table2_ablations": table2,
        "table3_ranplan_35ghz": ranplan.get("summary", {}),
    }
    stats_path = res_dir / "ieee_cl_stats_summary.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[SAVED] {stats_path}")

    # Print crisp console summary tables
    print("\n================ TABLE I: PURE 3.0 GHz INDOOR 3-SCENARIO BENCHMARK (192 paired eps/method) ================")
    hdr = f"{'Method':14s} | {'Std64 SR/SPL':13s} | {'Hard48 SR/SPL':13s} | {'IC80 SR/SPL':13s} | {'Macro3 SR':9s} | {'Pool SR':7s} | {'SPL':6s} | {'RF-AUC':6s} | {'FStop':6s} | {'P95ms':6s}"
    print(hdr)
    print("-" * len(hdr))
    for m in MAIN_7_METHODS:
        ma = macro_avg[m]
        p192 = table1["pooled_192"][m]
        c = lambda sk: f"{table1[sk][m]['sr_stop_pct']:5.1f}/{table1[sk][m]['spl']:.3f}"
        print(
            f"{m:14s} | {c('proc_std64'):13s} | {c('proc_hard48'):13s} | {c('icassp_80'):13s} | "
            f"{ma['sr_stop_pct']:8.1f}% | {p192['sr_stop_pct']:6.1f}% | {ma['spl']:6.3f} | {ma['rf_auc']:6.3f} | {ma['false_stop_total']:2d}/{ma['n_total']:<3d} | {ma['plan_p95_ms']:6.1f}"
        )

    print("\n================ TABLE II: PURE 3.0 GHz MECHANISM ABLATIONS (Hard-48 + ICASSP-80 NLOS-40 = 88 eps) ================")
    hdr2 = f"{'Variant':18s} | {'Hard48 SR/SPL':13s} | {'IC80-NLOS SR/SPL':17s} | {'Comb88 SR':9s} | {'SPL':6s} | {'RF-AUC':6s} | {'FStop':6s} | {'P95ms':6s}"
    print(hdr2)
    print("-" * len(hdr2))
    for m in abl_all_methods:
        h48 = table2["hard48"][m]
        i40 = table2["icassp80_nlos40"][m]
        c88 = table2["combined_88"][m]
        print(
            f"{m:18s} | {h48['sr_stop_pct']:5.1f}/{h48['spl']:.3f}  | {i40['sr_stop_pct']:6.1f}/{i40['spl']:.3f}      | "
            f"{c88['sr_stop_pct']:8.1f}% | {c88['spl']:6.3f} | {c88['rf_auc']:6.3f} | {c88['false_stop']:2d}/{c88['n']:<3d} | {c88['plan_p95_ms']:6.1f}"
        )

    # Generate all 4 publication figures!
    f1 = res_dir / "ieee_cl_fig1_efficiency_curves.png"
    f2 = res_dir / "ieee_cl_fig2_cross_scenario_matrix.png"
    f3 = res_dir / "ieee_cl_icassp_trajectories_mosaic.png"
    f4 = res_dir / "ieee_cl_fig3_risk_coverage.png"
    val_calib_p = res_dir / "val12_stopping_calibration.json"
    val_calib = json.loads(val_calib_p.read_text(encoding="utf-8")) if val_calib_p.exists() else {}

    make_fig1_efficiency_curves(hard48, ic30, ic30_traj, f1, showcase_bid=25, showcase_ep=2)
    make_fig2_cross_scenario_and_ablations(stats, f2)
    make_icassp_mosaic(ic30_traj, f3)
    if val_calib:
        make_fig3_risk_coverage(val_calib, stats, f4, pirl_dir=pirl_dir)
    print(f"[FIGURES] Generated:\n  {f1}\n  {f2}\n  {f3}\n  {f4}")

    if args.artifact_dir:
        adir = Path(args.artifact_dir)
        adir.mkdir(parents=True, exist_ok=True)
        pref = args.artifact_prefix
        for fp in (f1, f2, f3, f4):
            if fp.exists():
                shutil.copy2(fp, adir / f"{pref}{fp.name}")
        print(f"[COPIED] All 4 figures copied to {adir} (prefix={pref!r})")


if __name__ == "__main__":
    main()
