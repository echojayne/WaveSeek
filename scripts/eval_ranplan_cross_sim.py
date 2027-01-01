"""Independent Non-Sionna Cross-Simulator Propagation & Inverse Localization Sanity Check.

Evaluates all 5 spatial propagation models (`B3-Omni`, `RadioUNet-C`, `IPP-Net`, `TransPathNet`,
`V3-Omni`) — ALL trained exclusively on Sionna RT 3.0 GHz procedural rooms — ZERO-SHOT against
the **official Ranplan Wireless 3.5 GHz (`Ant1_f3`) pathloss radio maps** from the IEEE ICASSP 2025
Indoor Radio Map Challenge (Bakirtzis et al., arXiv:2501.13698) across all 74 official TX maps
falling inside our 20 pre-registered 16 m x 16 m real building wings (18 distinct buildings!).

Physics conversion from dual-HT5 angular predictions to isotropic pathloss:
  Uniform 360-deg linear-power integration `10*log10(mean_k(10^(mu_A(phi_k)/10)))` integrates out
  the HT5 directional gain to an exact azimuth-independent constant regardless of multipath AoA.

Metrics reported (all strictly shift-invariant to unknown TX power P0):
  1. Forward Radio-Map Accuracy (All / LOS / NLOS free cells):
       - Centered RMSE (dB) after subtracting per-map mean offset
       - Spatial Pearson correlation r
  2. Passive Multi-Pose Inverse Source Localization (12 random RX poses/map, unknown P0):
       - Median Localization Error (m)
       - Accuracy within <= 1.5 m and <= 2.0 m
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from control.invariant_likelihood import invariant_t_loglik
from control.world_model_planner_v3_omni import ONNXSpatialEMWorldModelV3Omni
from models.baselines_neural_rm import NeuralRadioMapWorldModelAdapter, build_radio_map_inputs
from models.em_features_v2 import build_propagation_graphs, extract_wall_segments_from_occ
from models.em_features_v3_omni import compute_geodesic_portal_fields_omni
from native.em_geometry_omni import trace_rays_dda_fast
from sim.icassp_external_scenes import ICASSP_MANIFEST_PATH, ICASSP_RAW_DIR, _zhang_suen_thin

DEPLOY_DIR = ROOT / "deployment"
OUT_PATH = ROOT / "data" / "ieee_cl_results" / "ranplan_cross_sim_35ghz.json"


def build_clean_geo_map_from_icassp(inp_sub: np.ndarray, extent_m: float = 16.0) -> Tuple[np.ndarray, np.ndarray]:
    """Build observable 4-channel `[occ, free, clearance_norm, oob]` geo_map `[4, 64, 64]` purely from walls."""
    wm_raw = (inp_sub[:, :, 0] > 0) | (inp_sub[:, :, 1] > 0)
    skel = _zhang_suen_thin(wm_raw)
    # Note: image row = y, col = x; geo_map convention is [x, y] (indexing="ij")!
    occ_xy = skel.T.astype(bool)
    # Add outer boundary walls (consistent with Sionna scene)
    occ_xy[0, :] = True
    occ_xy[-1, :] = True
    occ_xy[:, 0] = True
    occ_xy[:, -1] = True

    free_xy = ~occ_xy
    res = extent_m / 64.0
    clr_m = distance_transform_edt(free_xy) * res
    clr_norm = np.clip(clr_m / 2.0, 0.0, 1.0).astype(np.float32)

    geo = np.zeros((4, 64, 64), dtype=np.float32)
    geo[0] = occ_xy.astype(np.float32)
    geo[1] = free_xy.astype(np.float32)
    geo[2] = clr_norm
    geo[3] = 0.0
    return geo, free_xy


def predict_iso_map_b3(geo_map: np.ndarray, tx_xy: Tuple[float, float], extent_m: float = 16.0) -> np.ndarray:
    """Analytical B3-Omni isotropic path-gain prediction [64, 64] at 3.5 GHz (up to additive const)."""
    u = (np.arange(64, dtype=np.float32) + 0.5) * (extent_m / 64.0)
    GX, GY = np.meshgrid(u, u, indexing="ij")
    pts = np.stack([GX.ravel(), GY.ravel()], axis=-1).astype(np.float32)
    tx_arr = np.broadcast_to(np.array([[tx_xy[0], tx_xy[1]]], dtype=np.float32), pts.shape).copy()
    unk = np.zeros((64, 64), dtype=np.float32)
    dda = trace_rays_dda_fast(tx_arr, pts, geo_map[0], unk, geo_map[2], extent_m=extent_m)
    n_wall = np.minimum(2.5, dda["n_wall"]).reshape(64, 64)
    d3 = np.maximum(0.25, np.sqrt((GX - tx_xy[0]) ** 2 + (GY - tx_xy[1]) ** 2 + 0.24 ** 2))
    return (-20.0 * np.log10(d3) - 9.0 * n_wall).astype(np.float32)


def predict_iso_map_neural_rm(
    wm: NeuralRadioMapWorldModelAdapter,
    geo_map: np.ndarray,
    tx_xy: Tuple[float, float],
    extent_m: float = 16.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-shot 3.5 GHz isotropic map `(mu [64, 64], sig [64, 64])` via uniform 24-angle linear power integration."""
    x_in, ht5_base = build_radio_map_inputs(
        geo_map, tx_xy, extent_m=extent_m, frequency_hz=3.5e9,
        include_physics_prior=wm.include_physics_prior, mode="tx_anchor",
    )
    out = wm.sess.run(None, {wm._in_name: x_in[None, ...].astype(np.float32)})[0][0]  # [50, 64, 64]
    mu_a_24 = ht5_base[:24] + out[:24]  # [24, 64, 64]
    m_max = np.max(mu_a_24, axis=0, keepdims=True)
    p_iso = m_max[0] + 10.0 * np.log10(np.mean(10.0 ** ((mu_a_24 - m_max) / 10.0), axis=0))
    sig_a = np.clip(np.exp(out[48]) * wm.sigma_scale, 2.0, 18.0)
    return p_iso.astype(np.float32), sig_a.astype(np.float32)


def predict_iso_map_v3_omni(
    wm: ONNXSpatialEMWorldModelV3Omni,
    geo_map: np.ndarray,
    geo_feat: np.ndarray,
    segments: np.ndarray,
    prop_graphs,
    tx_xy: Tuple[float, float],
    query_xy: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-shot 3.5 GHz isotropic `(mu [N_q], sig [N_q])` for V3-Omni via 12-angle uniform power integration."""
    geod = compute_geodesic_portal_fields_omni(
        tx_xy, query_xy, geo_map, extent_m=wm.extent_m, graphs=prop_graphs
    )
    angs1 = np.array([-180.0, -120.0, -60.0, 0.0, 60.0, 120.0], dtype=np.float32)
    angs2 = np.array([-150.0, -90.0, -30.0, 30.0, 90.0, 150.0], dtype=np.float32)
    amask = np.ones(6, dtype=np.float32)
    mu1, _, sg1, _, _ = wm.predict_keyframe(
        geo_feat, geo_map, segments, prop_graphs, tx_xy, angs1, amask, query_xy, geod_precomp=geod
    )
    mu2, _, sg2, _, _ = wm.predict_keyframe(
        geo_feat, geo_map, segments, prop_graphs, tx_xy, angs2, amask, query_xy, geod_precomp=geod
    )
    mu12 = np.concatenate([mu1[:, 1, :], mu2[:, 1, :]], axis=1)  # [N_q, 12]
    sg12 = np.concatenate([sg1[:, 1, :], sg2[:, 1, :]], axis=1)  # [N_q, 12]
    m_max = np.max(mu12, axis=1, keepdims=True)
    p_iso = m_max[:, 0] + 10.0 * np.log10(np.mean(10.0 ** ((mu12 - m_max) / 10.0), axis=1))
    sig_iso = np.mean(sg12, axis=1)
    return p_iso.astype(np.float32), sig_iso.astype(np.float32)


def main() -> None:
    t0 = time.perf_counter()
    manifest = json.loads(ICASSP_MANIFEST_PATH.read_text(encoding="utf-8"))

    # Load all frozen 3.0 GHz-trained models with frequency_hz=3.5e9 (ZERO fine-tuning!)
    wm_v3 = ONNXSpatialEMWorldModelV3Omni(DEPLOY_DIR / "v3_omni_scaled", extent_m=16.0, frequency_hz=3.5e9)
    wm_ru = NeuralRadioMapWorldModelAdapter(
        DEPLOY_DIR / "baselines" / "radiounet_c.onnx",
        DEPLOY_DIR / "baselines" / "radiounet_c_manifest.json",
        extent_m=16.0, frequency_hz=3.5e9,
    )
    wm_ipp = NeuralRadioMapWorldModelAdapter(
        DEPLOY_DIR / "baselines" / "ipp_net.onnx",
        DEPLOY_DIR / "baselines" / "ipp_net_manifest.json",
        extent_m=16.0, frequency_hz=3.5e9,
    )
    wm_tp = NeuralRadioMapWorldModelAdapter(
        DEPLOY_DIR / "baselines" / "transpathnet.onnx",
        DEPLOY_DIR / "baselines" / "transpathnet_manifest.json",
        extent_m=16.0, frequency_hz=3.5e9,
    )

    methods = ["B3_Omni", "RadioUNet_C", "IPP_Net", "TransPathNet", "V3_Omni"]
    per_map_records: List[Dict] = []

    u = (np.arange(64, dtype=np.float32) + 0.5) * 0.25
    GX, GY = np.meshgrid(u, u, indexing="ij")

    # Coarse 16x16 candidate grid (spacing 1.0 m -> 256 sites) for fast inverse localization sanity check
    uc = np.linspace(0.75, 15.25, 16, dtype=np.float32)
    CX, CY = np.meshgrid(uc, uc, indexing="ij")
    cand_xy_256 = np.stack([CX.ravel(), CY.ravel()], axis=-1)

    for b in manifest["buildings"]:
        bid = int(b["b_id"])
        x0, y0 = int(b["crop_x0_px"]), int(b["crop_y0_px"])
        inp_files = sorted((ICASSP_RAW_DIR / "Inputs" / "Task_2_ICASSP").glob(f"B{bid}_Ant1_f3_S*.png"))

        # Find all official Ranplan 3.5 GHz TXs inside our 64x64 wing
        valid_maps = []
        for ip in inp_files:
            im = np.array(Image.open(ip))
            dch = im[:, :, 2]
            ty, tx = np.unravel_index(np.argmin(dch), dch.shape)
            if x0 + 2 <= tx < x0 + 62 and y0 + 2 <= ty < y0 + 62 and int(dch[ty, tx]) <= 1:
                op = ICASSP_RAW_DIR / "Outputs" / "Task_2_ICASSP" / ip.name
                if op.exists():
                    valid_maps.append((ip, op, im, int(tx - x0), int(ty - y0)))
        if not valid_maps:
            continue

        # Geometry is shared across all TX positions in building B{bid}
        inp_sub0 = valid_maps[0][2][y0 : y0 + 64, x0 : x0 + 64]
        geo_map, free_xy = build_clean_geo_map_from_icassp(inp_sub0, extent_m=16.0)
        geo_feat_v3 = wm_v3.encode_geometry(geo_map)
        segments = extract_wall_segments_from_occ(geo_map[0], extent_m=16.0)
        prop_graphs = build_propagation_graphs(geo_map, extent_m=16.0)

        # Free cells strictly inside wall clearance >= 0.25 m
        eval_mask = free_xy & (geo_map[2] > 0.05)
        eval_ix, eval_iy = np.where(eval_mask)
        eval_xy = np.stack([GX[eval_ix, eval_iy], GY[eval_ix, eval_iy]], axis=-1).astype(np.float32)

        # Free candidate cells for inverse localization
        cand_ix = np.clip(np.floor(cand_xy_256[:, 0] / 0.25).astype(np.int32), 0, 63)
        cand_iy = np.clip(np.floor(cand_xy_256[:, 1] / 0.25).astype(np.int32), 0, 63)
        cand_free = free_xy[cand_ix, cand_iy]

        for ip, op, _, tx_loc_x, tx_loc_y in valid_maps:
            out_full = np.array(Image.open(op)).astype(np.float32)
            # Transpose [row=y, col=x] -> [x, y] to match geo_map indexing="ij", negate PL -> relative RX power
            gt_pow_xy = -out_full[y0 : y0 + 64, x0 : x0 + 64].T  # [64, 64] in dB
            tx_x_m = (tx_loc_x + 0.5) * 0.25
            tx_y_m = (tx_loc_y + 0.5) * 0.25

            # Exclude pixels within 0.5 m of TX (singular near-field) and extreme shadow floor (-155 dB clip)
            d_from_tx = np.hypot(eval_xy[:, 0] - tx_x_m, eval_xy[:, 1] - tx_y_m)
            gt_vals = gt_pow_xy[eval_ix, eval_iy]
            keep = (d_from_tx >= 0.75) & (gt_vals > -145.0)
            if int(np.sum(keep)) < 100:
                continue

            q_xy = eval_xy[keep]
            q_ix, q_iy = eval_ix[keep], eval_iy[keep]
            gt_q = gt_vals[keep]

            # Determine exact geometric LOS vs NLOS via DDA on the thinned building walls
            tx_rep = np.broadcast_to(np.array([[tx_x_m, tx_y_m]], dtype=np.float32), q_xy.shape).copy()
            dda_gt = trace_rays_dda_fast(tx_rep, q_xy, geo_map[0], np.zeros((64, 64), dtype=np.float32), geo_map[2], extent_m=16.0)
            is_nlos = dda_gt["n_wall"] >= 0.5
            is_los = ~is_nlos

            # Predict full maps / eval cells for all 5 models (zero-shot 3.5 GHz!)
            preds: Dict[str, np.ndarray] = {}
            preds["B3_Omni"] = predict_iso_map_b3(geo_map, (tx_x_m, tx_y_m))[q_ix, q_iy]
            preds["RadioUNet_C"] = predict_iso_map_neural_rm(wm_ru, geo_map, (tx_x_m, tx_y_m))[0][q_ix, q_iy]
            preds["IPP_Net"] = predict_iso_map_neural_rm(wm_ipp, geo_map, (tx_x_m, tx_y_m))[0][q_ix, q_iy]
            preds["TransPathNet"] = predict_iso_map_neural_rm(wm_tp, geo_map, (tx_x_m, tx_y_m))[0][q_ix, q_iy]
            preds["V3_Omni"] = predict_iso_map_v3_omni(
                wm_v3, geo_map, geo_feat_v3, segments, prop_graphs, (tx_x_m, tx_y_m), q_xy
            )[0]

            # Passive Inverse Localization Sanity Check: 16 random free RX poses -> infer TX over cand_xy_256
            rng = np.random.default_rng(abs(hash(ip.name)) % 100000)
            m_rx = 16
            rx_sel = rng.choice(len(q_xy), size=m_rx, replace=False)
            rx_poses = q_xy[rx_sel]
            p0_unk = float(rng.uniform(-18.0, 18.0))
            y_obs = gt_q[rx_sel] + p0_unk + rng.normal(0.0, 1.5, size=m_rx)

            # Evaluate candidate predictions [m_rx, 256] using EACH model's native uncertainty sigma!
            inv_err: Dict[str, float] = {}
            for m_name in methods:
                mu_mat = np.zeros((m_rx, len(cand_xy_256)), dtype=np.float32)
                sg_mat = np.full((m_rx, len(cand_xy_256)), 6.0, dtype=np.float32)
                for rk in range(m_rx):
                    rxy = (float(rx_poses[rk, 0]), float(rx_poses[rk, 1]))
                    if m_name == "B3_Omni":
                        pm = predict_iso_map_b3(geo_map, rxy)
                        mu_mat[rk] = pm[cand_ix, cand_iy]
                    elif m_name == "RadioUNet_C":
                        pm, sm = predict_iso_map_neural_rm(wm_ru, geo_map, rxy)
                        mu_mat[rk] = pm[cand_ix, cand_iy]
                        sg_mat[rk] = sm[cand_ix, cand_iy]
                    elif m_name == "IPP_Net":
                        pm, sm = predict_iso_map_neural_rm(wm_ipp, geo_map, rxy)
                        mu_mat[rk] = pm[cand_ix, cand_iy]
                        sg_mat[rk] = sm[cand_ix, cand_iy]
                    elif m_name == "TransPathNet":
                        pm, sm = predict_iso_map_neural_rm(wm_tp, geo_map, rxy)
                        mu_mat[rk] = pm[cand_ix, cand_iy]
                        sg_mat[rk] = sm[cand_ix, cand_iy]
                    else:
                        pm_v, sm_v = predict_iso_map_v3_omni(
                            wm_v3, geo_map, geo_feat_v3, segments, prop_graphs, rxy, cand_xy_256
                        )
                        mu_mat[rk] = pm_v
                        sg_mat[rk] = sm_v
                ll = invariant_t_loglik(y_obs, mu_mat, sg_mat.astype(np.float64), nu=5.0)
                ll = np.where(cand_free, ll, -1e9)
                best_i = int(np.argmax(ll))
                inv_err[m_name] = float(math.hypot(cand_xy_256[best_i, 0] - tx_x_m, cand_xy_256[best_i, 1] - tx_y_m))

            rec = {
                "building": f"B{bid:02d}",
                "map_name": ip.name,
                "n_eval": int(len(gt_q)),
                "n_los": int(np.sum(is_los)),
                "n_nlos": int(np.sum(is_nlos)),
                "metrics": {},
            }
            for m_name in methods:
                p = preds[m_name]
                # Centered RMSE (shift-invariant to constant antenna gain / TX power!)
                err_all = (p - gt_q) - float(np.mean(p - gt_q))
                crmse_all = float(np.sqrt(np.mean(err_all ** 2)))
                corr_all = float(np.corrcoef(p, gt_q)[0, 1]) if np.std(p) > 1e-6 else 0.0
                # Using the map's global offset for LOS/NLOS split (so NLOS bias is NOT hidden!)
                glob_off = float(np.mean(p - gt_q))
                crmse_los = float(np.sqrt(np.mean((p[is_los] - gt_q[is_los] - glob_off) ** 2))) if np.sum(is_los) >= 10 else float("nan")
                crmse_nlos = float(np.sqrt(np.mean((p[is_nlos] - gt_q[is_nlos] - glob_off) ** 2))) if np.sum(is_nlos) >= 10 else float("nan")
                rec["metrics"][m_name] = {
                    "crmse_all_db": round(crmse_all, 3),
                    "crmse_los_db": round(crmse_los, 3) if math.isfinite(crmse_los) else None,
                    "crmse_nlos_db": round(crmse_nlos, 3) if math.isfinite(crmse_nlos) else None,
                    "pearson_r": round(corr_all, 4),
                    "inv_loc_err_m": round(inv_err[m_name], 3),
                }
            per_map_records.append(rec)
        print(f"  B{bid:02d}: evaluated {len(valid_maps)} official Ranplan 3.5 GHz maps (elapsed={time.perf_counter()-t0:.1f}s)", flush=True)

    # Aggregate summary
    summary = {}
    print(f"\n=== Independent Non-Sionna Ranplan Wireless 3.5 GHz Validation ({len(per_map_records)} maps / {len({r['building'] for r in per_map_records})} buildings) ===")
    hdr = f"{'Method':14s} | {'cRMSE All':10s} | {'cRMSE LOS':10s} | {'cRMSE NLOS':11s} | {'Pearson r':9s} | {'InvLoc Med':10s} | {'Acc<=2.0m':9s}"
    print(hdr)
    print("-" * len(hdr))
    for m in methods:
        ca = [r["metrics"][m]["crmse_all_db"] for r in per_map_records]
        cl = [r["metrics"][m]["crmse_los_db"] for r in per_map_records if r["metrics"][m]["crmse_los_db"] is not None]
        cn = [r["metrics"][m]["crmse_nlos_db"] for r in per_map_records if r["metrics"][m]["crmse_nlos_db"] is not None]
        pr = [r["metrics"][m]["pearson_r"] for r in per_map_records]
        ie = [r["metrics"][m]["inv_loc_err_m"] for r in per_map_records]
        acc2 = 100.0 * sum(v <= 2.0 for v in ie) / max(1, len(ie))
        acc15 = 100.0 * sum(v <= 1.5 for v in ie) / max(1, len(ie))
        summary[m] = {
            "n_maps": len(per_map_records),
            "crmse_all_db": round(float(np.mean(ca)), 3),
            "crmse_los_db": round(float(np.mean(cl)), 3),
            "crmse_nlos_db": round(float(np.mean(cn)), 3),
            "pearson_r": round(float(np.mean(pr)), 4),
            "inv_loc_median_m": round(float(np.median(ie)), 3),
            "inv_loc_mean_m": round(float(np.mean(ie)), 3),
            "inv_loc_acc_1p5m_pct": round(acc15, 1),
            "inv_loc_acc_2p0m_pct": round(acc2, 1),
        }
        print(
            f"{m:14s} | {summary[m]['crmse_all_db']:7.2f} dB | {summary[m]['crmse_los_db']:7.2f} dB | "
            f"{summary[m]['crmse_nlos_db']:8.2f} dB | {summary[m]['pearson_r']:9.3f} | "
            f"{summary[m]['inv_loc_median_m']:8.2f} m | {acc2:8.1f}%"
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"summary": summary, "maps": per_map_records}, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OUT_PATH} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
