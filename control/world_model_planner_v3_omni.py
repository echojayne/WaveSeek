"""V3-Omni ONNX-Backed Spatial EM World Model + 3-Height Incremental Belief + Fast Location EIG Planner.

Key architectural upgrades over V2 (Codex V3-Omni First-Principles Design):
  1. Hard Omni physics assertions via `models/omni_physics.py` — ZERO silent fallback to directional `ht5`!
  2. Pure 2D spatial support: `768` global independent XY sites (`~0.45 m` spacing, ONLY `3` static `[256, 104]`
     ONNX calls per keyframe!) + area-corrected `256`-site local refinement (`0.15 m` normal / `0.10 m` terminal,
     `1` ONNX call, redistributing mass ONLY inside refined clusters without coarse/fine double-counting!).
  3. Exact trajectory-level 3-node Gauss-Legendre TX height marginalization (`Z_NODES_OMNI = [0.444, 0.665, 0.886] m`)
     via `[N, 3, 2]` incremental sufficient statistics (O(N) keyframe addition/eviction, bit-for-bit shift-invariant!).
  4. Fast moment-matched height-mixed location EIG `I_fast(a) = 0.5 * (log|C_bar + B| - log|C_bar|)`
     evaluating `8 actions x 32 stratified XY hypotheses = 256` in ONE single static ONNX call (< 1.5 ms)
     with ONE shared Dijkstra distance field per planning tick!
  5. Detailed per-submodule CPU timing breakdown (`last_timing_ms`) targeting `PlanP95 <= 25-30 ms`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from scipy.ndimage import binary_dilation, label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from control.active_rf_lidar_tracker import RFObservationRecord, clamp_gimbal_window
from control.invariant_likelihood import (
    invariant_t_from_suffstats,
    invariant_t_loglik_masked,
    invariant_t_loglik_weighted,
    marginalize_height_loglik,
    spatial_posterior_clusters,
)
from control.world_model_planner import local_occ_to_geo_grid_64
from models.em_features_v2 import build_propagation_graphs, extract_wall_segments_from_occ
from models.em_features_v3_omni import (
    combine_physics_skeleton_omni_numpy,
    compute_geodesic_portal_fields_omni,
    extract_multiangle_features_v3_omni,
)
from models.omni_physics import (
    OMNI_HEIGHT_NODES,
    OMNI_INPUT_DIM,
    OMNI_OUT_PER_HEIGHT,
    Z_NODES_OMNI,
    Z_PRIOR_OMNI,
    assert_omni_model_manifest,
)
from sim.gimbal_mecanum import wrap_deg
from sim.lidar_sim import LocalOccupancyMapper

MU_ANCHOR_DB = -60.0  # Fixed numerical centering constant (cancels analytically in C - B^2/A!)


class ONNXSpatialEMWorldModelV3Omni:
    """Static-shape ONNXRuntime wrapper for V3-Omni `geometry_encoder_v3_omni.onnx` + `observation_model_v3_omni.onnx`."""

    def __init__(
        self,
        deploy_dir: Path,
        extent_m: float = 16.0,
        frequency_hz: float = 3.0e9,
        fixed_sigma_db: Optional[float] = None,
        mode_sigma_scales_override: Optional[List[float]] = None,
    ):
        self.deploy_dir = Path(deploy_dir)
        self.extent_m = float(extent_m)
        self.frequency_hz = float(frequency_hz)
        self.fixed_sigma_db = float(fixed_sigma_db) if fixed_sigma_db is not None else None

        manifest_p = self.deploy_dir / "manifest_v3_omni.json"
        if not manifest_p.exists():
            raise FileNotFoundError(f"Missing V3-Omni manifest at {manifest_p}")
        self.manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        assert_omni_model_manifest(self.manifest)

        if mode_sigma_scales_override is not None:
            self.mode_sigma_scales = np.asarray(mode_sigma_scales_override, dtype=np.float32)
        else:
            self.mode_sigma_scales = np.asarray(
                self.manifest.get("mode_sigma_scales", [1.0, 1.0, 1.0, 1.0]), dtype=np.float32
            )
        self.z_nodes = np.asarray(self.manifest.get("z_nodes_m", Z_NODES_OMNI.tolist()), dtype=np.float32)
        self.z_prior = np.asarray(self.manifest.get("z_prior_weights", Z_PRIOR_OMNI.tolist()), dtype=np.float32)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = ["CPUExecutionProvider"]

        geo_name = self.manifest.get("onnx_files", {}).get("geometry_encoder", "geometry_encoder_v3_omni.onnx")
        obs_name = self.manifest.get("onnx_files", {}).get("observation_model", "observation_model_v3_omni.onnx")
        rf_name = self.manifest.get("onnx_files", {}).get("rf_encoder", "rf_encoder_v2.onnx")

        self.sess_geo = ort.InferenceSession(str(self.deploy_dir / geo_name), opts, providers=prov)
        self.sess_obs = ort.InferenceSession(str(self.deploy_dir / obs_name), opts, providers=prov)
        rf_p = self.deploy_dir / rf_name
        self.sess_rf = ort.InferenceSession(str(rf_p), opts, providers=prov) if rf_p.exists() else None

    def encode_geometry(self, geo_map: np.ndarray) -> np.ndarray:
        """[4, 64, 64] -> [16, 64, 64] via static `geometry_encoder_v3_omni.onnx`."""
        return self.sess_geo.run(None, {"geo_map": geo_map[None, ...].astype(np.float32)})[0][0]

    def run_obs_chunks(self, cand_feat: np.ndarray) -> np.ndarray:
        """Run `observation_model_v3_omni.onnx` in exact static [256, 104] -> [256, 3, 51] chunks."""
        N = len(cand_feat)
        out_all = np.empty((N, OMNI_HEIGHT_NODES, OMNI_OUT_PER_HEIGHT), dtype=np.float32)
        chunk = 256
        for i0 in range(0, N, chunk):
            sub = cand_feat[i0 : i0 + chunk]
            m = len(sub)
            if m < chunk:
                pad = np.zeros((chunk, OMNI_INPUT_DIM), dtype=np.float32)
                pad[:m] = sub
                raw = self.sess_obs.run(None, {"cand_feat": pad})[0]
                out_all[i0 : i0 + m] = raw[:m]
            else:
                out_all[i0 : i0 + chunk] = self.sess_obs.run(None, {"cand_feat": sub})[0]
        return out_all

    def predict_keyframe(
        self,
        geo_feat_map: np.ndarray,
        geo_map: np.ndarray,
        segments: np.ndarray,
        prop_graphs,
        rx_xy: Tuple[float, float],
        scan_angles_cw: np.ndarray,
        angle_mask: np.ndarray,
        tx_xy: np.ndarray,
        rx_delta_xy: Optional[np.ndarray] = None,
        geod_precomp: Optional[Dict[str, np.ndarray]] = None,
        timing_accum: Optional[Dict[str, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Predict [N, 3, 6] RF-A/B means, calibrated sigmas, and mode logits for 1 keyframe."""
        tf0 = time.perf_counter()
        pack = extract_multiangle_features_v3_omni(
            geo_feat_map=geo_feat_map,
            geo_map=geo_map,
            rx_xy=rx_xy,
            scan_angles_cw=scan_angles_cw,
            angle_mask=angle_mask,
            tx_xy=tx_xy,
            rx_delta_xy=rx_delta_xy,
            extent_m=self.extent_m,
            segments=segments,
            prop_graphs=prop_graphs,
            geod_precomp=geod_precomp,
            z_nodes=self.z_nodes,
        )
        tf1 = time.perf_counter()
        raw_out = self.run_obs_chunks(pack["cand_feat"])
        tf2 = time.perf_counter()
        mu_a, mu_b, sig_a, sig_b, mlog = combine_physics_skeleton_omni_numpy(
            raw_out, pack, frequency_hz=self.frequency_hz
        )
        if self.fixed_sigma_db is not None:
            sig_a = np.full_like(sig_a, self.fixed_sigma_db, dtype=np.float32)
            sig_b = np.full_like(sig_b, self.fixed_sigma_db + 0.5, dtype=np.float32)
        else:
            pred_mode = np.argmax(mlog, axis=-1)  # [N, 3, 6]
            mult = self.mode_sigma_scales[pred_mode]
            sig_a = np.clip(sig_a * mult, 1.8, 18.0)
            sig_b = np.clip(sig_b * mult, 2.0, 18.0)
        if timing_accum is not None:
            timing_accum["feature_ms"] = timing_accum.get("feature_ms", 0.0) + (tf1 - tf0) * 1e3
            timing_accum["onnx_obs_ms"] = timing_accum.get("onnx_obs_ms", 0.0) + (tf2 - tf1) * 1e3
        return mu_a, mu_b, sig_a, sig_b, mlog


@dataclass
class SpatialKeyframeOmni:
    kf_id: int
    anchor_x: float
    anchor_y: float
    records: List[RFObservationRecord] = field(default_factory=list)
    # 6-slot binned scan representation with per-angle displacement rx_delta_xy
    scan_angles_cw: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float32))
    angle_mask: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float32))
    rx_delta_xy: np.ndarray = field(default_factory=lambda: np.zeros((6, 2), dtype=np.float32))
    obs_a: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float32))
    obs_b: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float32))
    dirty_obs: bool = True

    # Global cached predictions [N_global, 3, 6] & incremental sufficient statistics [N_global, 3, 2]
    cache_map_version: int = -1
    mu_a: Optional[np.ndarray] = None
    mu_b: Optional[np.ndarray] = None
    sig_a: Optional[np.ndarray] = None
    sig_b: Optional[np.ndarray] = None
    s0: Optional[np.ndarray] = None        # [N, 3, 2]
    s1: Optional[np.ndarray] = None        # [N, 3, 2]
    s2: Optional[np.ndarray] = None        # [N, 3, 2]
    s_logvar: Optional[np.ndarray] = None  # [N, 3, 2]
    m_cnt: int = 0
    rfb_std_db: float = 0.0

    # Local refinement per-keyframe cache bound to (local_grid_id, map_version)
    local_grid_id: int = -1
    local_map_version: int = -1
    loc_mu_a: Optional[np.ndarray] = None
    loc_mu_b: Optional[np.ndarray] = None
    loc_sig_a: Optional[np.ndarray] = None
    loc_sig_b: Optional[np.ndarray] = None

    def rebuild_angle_bins(self) -> None:
        """Bin keyframe records into up to 6 angular sectors, preserving exact per-slot `rx_delta_xy`."""
        if not self.records:
            self.angle_mask[:] = 0.0
            return
        self.anchor_x = float(np.mean([r.x for r in self.records]))
        self.anchor_y = float(np.mean([r.y for r in self.records]))

        angs = np.array([r.rf_a_world_cw_deg for r in self.records], dtype=np.float64)
        xs = np.array([r.x for r in self.records], dtype=np.float64)
        ys = np.array([r.y for r in self.records], dtype=np.float64)
        cas = np.array([r.c_a_db for r in self.records], dtype=np.float64)
        cbs = np.array([r.c_b_db for r in self.records], dtype=np.float64)

        self.scan_angles_cw[:] = 0.0
        self.angle_mask[:] = 0.0
        self.rx_delta_xy[:] = 0.0
        self.obs_a[:] = 0.0
        self.obs_b[:] = 0.0

        rel = np.array([wrap_deg(a - angs[0]) for a in angs], dtype=np.float64)
        ang_span = float(np.max(rel) - np.min(rel))

        def _fill_slot(slot: int, idx: np.ndarray) -> None:
            rad = np.deg2rad(angs[idx])
            mean_ang = math.degrees(math.atan2(float(np.mean(np.sin(rad))), float(np.mean(np.cos(rad)))))
            self.scan_angles_cw[slot] = float(wrap_deg(mean_ang))
            # Clamp per-slot displacement to training distribution [-0.08, +0.08] m to prevent OOD MLP input!
            self.rx_delta_xy[slot, 0] = float(np.clip(np.mean(xs[idx]) - self.anchor_x, -0.08, 0.08))
            self.rx_delta_xy[slot, 1] = float(np.clip(np.mean(ys[idx]) - self.anchor_y, -0.08, 0.08))
            self.obs_a[slot] = float(np.median(cas[idx]))
            self.obs_b[slot] = float(np.median(cbs[idx]))
            self.angle_mask[slot] = 1.0

        if ang_span < 25.0:
            _fill_slot(0, np.arange(len(self.records), dtype=np.int32))
        else:
            sec = np.clip(np.floor(((angs + 180.0) % 360.0) / 60.0).astype(np.int32), 0, 5)
            uniq_sec = np.unique(sec)
            if len(uniq_sec) >= 4:
                for s in range(6):
                    idx = np.flatnonzero(sec == s)
                    if len(idx) > 0:
                        _fill_slot(s, idx)
            else:
                n_bins = min(6, max(2, int(round(ang_span / 28.0)) + 1))
                edges = np.linspace(float(np.min(rel)) - 1e-3, float(np.max(rel)) + 1e-3, n_bins + 1)
                slot = 0
                for b_i in range(n_bins):
                    idx = np.flatnonzero((rel >= edges[b_i]) & (rel < edges[b_i + 1]))
                    if len(idx) > 0:
                        _fill_slot(slot, idx)
                        slot += 1
        mask_b = self.angle_mask > 0.5
        if int(np.sum(mask_b)) >= 2:
            self.rfb_std_db = float(np.std(self.obs_b[mask_b].astype(np.float64)))
        else:
            self.rfb_std_db = 0.0
        self.dirty_obs = False

    def compute_suffstats(self, y_ref_a: float, y_ref_b: float) -> None:
        """Compute exact additive `[N, 3, 2]` sufficient statistics for this keyframe."""
        if self.mu_a is None or self.sig_a is None or self.mu_b is None or self.sig_b is None:
            return
        mask = self.angle_mask > 0.5
        m_cnt = int(np.sum(mask))
        self.m_cnt = m_cnt
        N, Z, _ = self.mu_a.shape
        if m_cnt == 0:
            self.s0 = np.zeros((N, Z, 2), dtype=np.float64)
            self.s1 = np.zeros((N, Z, 2), dtype=np.float64)
            self.s2 = np.zeros((N, Z, 2), dtype=np.float64)
            self.s_logvar = np.zeros((N, Z, 2), dtype=np.float64)
            return

        # Subtract fixed episode reference BEFORE squaring -> bit-exact shift invariance to y -> y + C!
        ya = (self.obs_a[mask].astype(np.float64) - y_ref_a)[None, None, :]  # [1, 1, m]
        yb = (self.obs_b[mask].astype(np.float64) - y_ref_b)[None, None, :]
        ua = ya - (self.mu_a[:, :, mask].astype(np.float64) - MU_ANCHOR_DB)
        ub = yb - (self.mu_b[:, :, mask].astype(np.float64) - MU_ANCHOR_DB)

        va = np.maximum(self.sig_a[:, :, mask].astype(np.float64) ** 2, 1e-12)
        vb = np.maximum(self.sig_b[:, :, mask].astype(np.float64) ** 2, 1e-12)
        wa = 1.0 / va
        wb = 1.0 / vb

        s0 = np.empty((N, Z, 2), dtype=np.float64)
        s1 = np.empty((N, Z, 2), dtype=np.float64)
        s2 = np.empty((N, Z, 2), dtype=np.float64)
        slv = np.empty((N, Z, 2), dtype=np.float64)

        s0[:, :, 0] = np.sum(wa, axis=-1)
        s1[:, :, 0] = np.sum(wa * ua, axis=-1)
        s2[:, :, 0] = np.sum(wa * ua * ua, axis=-1)
        slv[:, :, 0] = np.sum(np.log(va), axis=-1)

        s0[:, :, 1] = np.sum(wb, axis=-1)
        s1[:, :, 1] = np.sum(wb * ub, axis=-1)
        s2[:, :, 1] = np.sum(wb * ub * ub, axis=-1)
        slv[:, :, 1] = np.sum(np.log(vb), axis=-1)

        self.s0, self.s1, self.s2, self.s_logvar = s0, s1, s2, slv


class WorldModelV3OmniBelief:
    """V3-Omni 2D Belief (768 Global + 256 Area-Corrected Local) + 3-Height Marginalization + Fast Location EIG."""

    def __init__(
        self,
        world_model: ONNXSpatialEMWorldModelV3Omni,
        width_x: float,
        height_y: float,
        num_global: int = 768,
        max_keyframes: int = 8,
        keyframe_spacing_m: float = 0.65,
        likelihood_temp: float = 2.5,
        use_active_planner: bool = True,
        marginalize_height: bool = True,
        fixed_height_idx: int = 1,
        use_local_refinement: bool = True,
        lik_nu: float = 5.0,
        single_channel_a_only: bool = False,
        reachable_goal_guard: bool = False,
        eig_weight: float = 1.0,
        local_refine_dist_m: float = 3.6,
        always_refresh_stale: bool = False,
        wide_gimbal_span: bool = False,
        per_kf_rfb_gate: bool = False,
        rfb_gate_tau_db: float = 2.2,
        dual_chan_lambda: float = 1.0,
        rfb_weight: float = 1.0,
        topo_reachability_guard: bool = True,
        norm_dual_chan: str = "none",
        seed: int = 0,
    ):
        self.wm = world_model
        self.width_x = float(width_x)
        self.height_y = float(height_y)
        self.max_keyframes = int(max_keyframes)
        self.keyframe_spacing_m = float(keyframe_spacing_m)
        self.likelihood_temp = float(likelihood_temp)
        self.use_active_planner = bool(use_active_planner)
        self.marginalize_height = bool(marginalize_height)
        self.fixed_height_idx = int(fixed_height_idx)
        self.use_local_refinement = bool(use_local_refinement)
        self.lik_nu = float(lik_nu)
        self.single_channel_a_only = bool(single_channel_a_only)
        self.reachable_goal_guard = bool(reachable_goal_guard)
        self.eig_weight = float(eig_weight)
        self.local_refine_dist_m = float(local_refine_dist_m)
        self.always_refresh_stale = bool(always_refresh_stale)
        self.wide_gimbal_span = bool(wide_gimbal_span)
        self.per_kf_rfb_gate = bool(per_kf_rfb_gate)
        self.rfb_gate_tau_db = float(rfb_gate_tau_db)
        self.dual_chan_lambda = float(dual_chan_lambda)
        self.rfb_weight = float(rfb_weight)
        self.topo_reachability_guard = bool(topo_reachability_guard)
        self.norm_dual_chan = "l1" if norm_dual_chan is True else ("none" if not norm_dual_chan else str(norm_dual_chan))
        if self.topo_reachability_guard:
            self.reachable_goal_guard = True
        self.rng = np.random.default_rng(seed)

        # Stratified 2D global support (`num_global = 768` -> exact 3 static [256, 104] ONNX batches!)
        aspect = max(0.45, min(2.4, width_x / max(0.5, height_y)))
        if num_global == 768:
            # Exact factorization near room aspect ratio (32x24 = 768 for wide rooms, 24x32 for tall)
            nx_g, ny_g = (32, 24) if width_x >= height_y else (24, 32)
        else:
            nx_g = max(8, int(round(math.sqrt(num_global * aspect))))
            ny_g = max(8, int(round(num_global / nx_g)))

        gx = np.linspace(0.28, width_x - 0.28, nx_g)
        gy = np.linspace(0.28, height_y - 0.28, ny_g)
        X2, Y2 = np.meshgrid(gx, gy, indexing="ij")
        self.px = np.clip(X2.ravel() + self.rng.uniform(-0.05, 0.05, size=X2.size), 0.20, width_x - 0.20).astype(np.float32)
        self.py = np.clip(Y2.ravel() + self.rng.uniform(-0.05, 0.05, size=Y2.size), 0.20, height_y - 0.20).astype(np.float32)
        self.tx_xy_global = np.stack([self.px, self.py], axis=-1).astype(np.float32)
        self.n = int(self.px.size)
        self.cell_area_global = (width_x * height_y) / float(self.n)
        self.log_w = np.full(self.n, -math.log(self.n), dtype=np.float64)
        self.p_z_given_xy = np.broadcast_to(self.wm.z_prior[None, :], (self.n, OMNI_HEIGHT_NODES)).astype(np.float64).copy()

        # Global incremental offset posteriors for fast EIG (`[N, 3]` for Channel A)
        self._b_hat_a_xz = np.zeros((self.n, OMNI_HEIGHT_NODES), dtype=np.float64)
        self._b_var_a_xz = np.full((self.n, OMNI_HEIGHT_NODES), 1e4, dtype=np.float64)

        # Fixed episode observation reference anchors (for bit-exact shift invariance in incremental suffstats!)
        self._y_ref_a: Optional[float] = None
        self._y_ref_b: Optional[float] = None

        # Map / GeometryEncoder / wall-segment / graph versioned caches
        self.map_version = 0
        self.last_geo_map = np.zeros((4, 64, 64), dtype=np.float32)
        self.geo_feat_map = np.zeros((16, 64, 64), dtype=np.float32)
        self.segments = np.zeros((0, 9), dtype=np.float32)
        self.prop_graphs = None
        self._last_occ_mask: Optional[np.ndarray] = None
        self._last_reach_tx_mask: Optional[np.ndarray] = None
        self._last_grid_res: Optional[float] = None
        self._last_rx_xy: Optional[Tuple[float, float]] = None
        self._nav_graph_map_ver: int = -1
        self._nav_graph_64: Optional[csr_matrix] = None
        self._nav_blk_64: Optional[np.ndarray] = None

        # Spatial keyframe buffer
        self.keyframes: List[SpatialKeyframeOmni] = []
        self._next_kf_id = 0
        self.visited_xy: List[Tuple[float, float]] = []

        # Area-corrected 256-point local refinement state
        self._local_grid_id = 0
        self._local_center_xy: Optional[Tuple[float, float]] = None
        self._local_spacing_m: float = 0.15
        self._local_xy: Optional[np.ndarray] = None      # [<=256, 2]
        self._local_w: Optional[np.ndarray] = None       # [<=256] normalized within refined support
        self._local_covered_global_mask: Optional[np.ndarray] = None  # bool [N_global]
        self._combined_xy: Tuple[np.ndarray, np.ndarray, np.ndarray] = (self.px, self.py, self.weights())
        self._refined_mode_xy: Optional[Tuple[float, float]] = None

        # Planning state & profiling
        self._prev_committed_goal: Optional[Tuple[float, float]] = None
        self._prev_action_lbl: str = ""
        self._plan_tick: int = 0
        self._last_active_result: Optional[Tuple[Tuple[float, float], float, float, float]] = None
        self._last_eig_candidates: List[Dict[str, object]] = []
        self.last_timing_ms: Dict[str, float] = {}

    def weights(self) -> np.ndarray:
        lw = self.log_w - np.max(self.log_w)
        w = np.exp(lw)
        return w / np.sum(w)

    def posterior_2d(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the active (global + area-corrected local) 2D spatial posterior `(x, y, w)`."""
        return self._combined_xy

    def add_observation(self, obs: RFObservationRecord) -> None:
        self._last_rx_xy = (float(obs.x), float(obs.y))
        if self._y_ref_a is None:
            self._y_ref_a = float(obs.c_a_db)
            self._y_ref_b = float(obs.c_b_db)
        if not self.visited_xy or math.hypot(obs.x - self.visited_xy[-1][0], obs.y - self.visited_xy[-1][1]) > 0.25:
            self.visited_xy.append((obs.x, obs.y))

        if not self.keyframes or math.hypot(obs.x - self.keyframes[-1].anchor_x, obs.y - self.keyframes[-1].anchor_y) >= self.keyframe_spacing_m:
            kf = SpatialKeyframeOmni(kf_id=self._next_kf_id, anchor_x=obs.x, anchor_y=obs.y)
            self._next_kf_id += 1
            self.keyframes.append(kf)
            if len(self.keyframes) > self.max_keyframes:
                if len(self.keyframes) > 3:
                    best_drop = 1
                    min_sep = 1e9
                    for idx in range(1, len(self.keyframes) - 2):
                        d_prev = math.hypot(self.keyframes[idx].anchor_x - self.keyframes[idx - 1].anchor_x,
                                            self.keyframes[idx].anchor_y - self.keyframes[idx - 1].anchor_y)
                        d_next = math.hypot(self.keyframes[idx].anchor_x - self.keyframes[idx + 1].anchor_x,
                                            self.keyframes[idx].anchor_y - self.keyframes[idx + 1].anchor_y)
                        sep = min(d_prev, d_next)
                        if sep < min_sep:
                            min_sep = sep
                            best_drop = idx
                    self.keyframes.pop(best_drop)
                else:
                    self.keyframes.pop(0)

        cur_kf = self.keyframes[-1]
        cur_kf.records.append(obs)
        if len(cur_kf.records) > 36:
            cur_kf.records = cur_kf.records[-36:]
        cur_kf.dirty_obs = True

    def _maybe_update_geometry(self, occ_mapper: LocalOccupancyMapper, timing: Dict[str, float]) -> None:
        t0 = time.perf_counter()
        geo = local_occ_to_geo_grid_64(occ_mapper, extent_m=self.wm.extent_m)
        occ_diff = int(np.sum((geo[0] > 0.5) != (self.last_geo_map[0] > 0.5)))
        seen_diff = int(np.sum((geo[3] < 0.5) != (self.last_geo_map[3] < 0.5)))
        t1 = time.perf_counter()
        timing["geo_convert_ms"] = (t1 - t0) * 1e3

        if self.prop_graphs is None or occ_diff >= 4 or seen_diff >= 28:
            self.last_geo_map = geo
            tg0 = time.perf_counter()
            self.geo_feat_map = self.wm.encode_geometry(geo)
            tg1 = time.perf_counter()
            self.segments = extract_wall_segments_from_occ(geo[0], extent_m=self.wm.extent_m)
            self.prop_graphs = build_propagation_graphs(geo, extent_m=self.wm.extent_m)
            tg2 = time.perf_counter()
            timing["onnx_geo_ms"] = (tg1 - tg0) * 1e3
            timing["wall_graph_ms"] = (tg2 - tg1) * 1e3
            if occ_diff >= 6 or self.map_version == 0:
                self.map_version += 1
        else:
            timing["onnx_geo_ms"] = 0.0
            timing["wall_graph_ms"] = 0.0

    def _compute_tx_reachability_mask(
        self,
        occ_mapper: LocalOccupancyMapper,
        robot_xy: Tuple[float, float],
    ) -> np.ndarray:
        """Causal live-LiDAR topological reachability mask via morphological opening (ZERO GT map).

        Unseen space (`~occ_nav`) remains optimistically passable; only enclosed pockets completely
        sealed off by already-scanned walls + map boundary are marked unreachable. Restoring the
        1-cell boundary inside the reachable component preserves TX sites close to reachable walls.
        """
        occ_nav = occ_mapper.occupied_mask(thresh=0.60)
        nx, ny = occ_nav.shape
        cross4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        occ_tx = binary_dilation(occ_nav, structure=cross4)
        occ_tx[0, :] = True
        occ_tx[-1, :] = True
        occ_tx[:, 0] = True
        occ_tx[:, -1] = True

        rx_i, ry_i = occ_mapper.world_to_grid(robot_xy[0], robot_xy[1])
        x0, x1 = max(1, rx_i - 1), min(nx - 1, rx_i + 2)
        y0, y1 = max(1, ry_i - 1), min(ny - 1, ry_i + 2)
        occ_tx[x0:x1, y0:y1] = occ_tx[x0:x1, y0:y1] & occ_nav[x0:x1, y0:y1]
        occ_tx[rx_i, ry_i] = False

        lbl_tx, _ = label(~occ_tx)  # 4-connected -> zero diagonal wall leaks
        cid_tx = int(lbl_tx[rx_i, ry_i])
        if cid_tx <= 0:
            return ~occ_nav
        # 3x3 restore (intersected with ~occ_nav) preserves 90-deg reachable room corners while
        # stopping strictly at scanned solid walls (zero leakage into sealed adjacent rooms!).
        struct8 = np.ones((3, 3), dtype=bool)
        return binary_dilation(lbl_tx == cid_tx, structure=struct8) & (~occ_nav)

    def _get_navigable_graph_64(
        self,
        occ_mapper: LocalOccupancyMapper,
        blocked_nav: np.ndarray,
    ) -> Tuple[csr_matrix, np.ndarray]:
        """Reachability-masked corner-safe 64x64 graph (exact `prop_graphs` when no sealed pocket exists)."""
        occ_nav = occ_mapper.occupied_mask(thresh=0.60)
        sealed_cnt = int(np.sum((~self._last_reach_tx_mask) & (~occ_nav))) if self._last_reach_tx_mask is not None else 0
        if sealed_cnt < 12 and self.prop_graphs is not None:
            return self.prop_graphs[1], (self.last_geo_map[0] > 0.5)

        cache_sig = (self.map_version, sealed_cnt // 8)
        if self._nav_graph_64 is not None and self._nav_blk_64 is not None and self._nav_graph_map_ver == cache_sig:
            return self._nav_graph_64, self._nav_blk_64

        G = 64
        res_g = self.wm.extent_m / G
        xs = (np.arange(G, dtype=np.float32) + 0.5) * res_g
        ys = (np.arange(G, dtype=np.float32) + 0.5) * res_g
        XX, YY = np.meshgrid(xs, ys, indexing="ij")
        in_b = (XX < occ_mapper.width_x) & (YY < occ_mapper.height_y)
        ix = np.clip(np.floor(XX / occ_mapper.res).astype(np.int32), 0, occ_mapper.nx - 1)
        iy = np.clip(np.floor(YY / occ_mapper.res).astype(np.int32), 0, occ_mapper.ny - 1)

        # Block confirmed walls (Nyquist-safe cross4 dilation prevents 0.15m thin walls falling between
        # 0.25m sample centers!) + proven-sealed pockets (preserves 0/80 ICASSP & 0/48 Hard-12 doorways!).
        cross4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        occ_nyq = binary_dilation(occ_nav, structure=cross4)
        blk_src = occ_nyq | (~self._last_reach_tx_mask) if self._last_reach_tx_mask is not None else occ_nyq
        blk_64 = np.where(in_b, blk_src[ix, iy] | (self.last_geo_map[0] > 0.5), True)
        unk_64 = np.where(in_b, ~occ_mapper.seen[ix, iy], True)
        free_64 = ~blk_64

        idx_grid = np.arange(G * G, dtype=np.int32).reshape(G, G)
        rows, cols, wts = [], [], []
        kappa_unk = 0.60
        offsets = [
            (1, 0, res_g), (-1, 0, res_g), (0, 1, res_g), (0, -1, res_g),
            (1, 1, res_g * 1.41421356), (1, -1, res_g * 1.41421356),
            (-1, 1, res_g * 1.41421356), (-1, -1, res_g * 1.41421356),
        ]
        for dx, dy, step_m in offsets:
            sx0, sx1 = max(0, -dx), min(G, G - dx)
            sy0, sy1 = max(0, -dy), min(G, G - dy)
            tx0, tx1 = sx0 + dx, sx1 + dx
            ty0, ty1 = sy0 + dy, sy1 + dy
            m = free_64[sx0:sx1, sy0:sy1] & free_64[tx0:tx1, ty0:ty1]
            if dx != 0 and dy != 0:
                # Strictly prevent diagonal corner-cutting across 1-cell thin walls!
                m = m & free_64[sx0:sx1, ty0:ty1] & free_64[tx0:tx1, sy0:sy1]
            if np.any(m):
                u = idx_grid[sx0:sx1, sy0:sy1][m]
                v = idx_grid[tx0:tx1, ty0:ty1][m]
                unk_e = 0.5 * (unk_64[sx0:sx1, sy0:sy1][m].astype(np.float32) + unk_64[tx0:tx1, ty0:ty1][m].astype(np.float32))
                rows.append(u)
                cols.append(v)
                wts.append(step_m * (1.0 + kappa_unk * unk_e))

        n_nodes = G * G
        if rows:
            nav_g = csr_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n_nodes, n_nodes))
        else:
            nav_g = csr_matrix((n_nodes, n_nodes), dtype=np.float32)

        self._nav_graph_64 = nav_g
        self._nav_blk_64 = blk_64
        self._nav_graph_map_ver = cache_sig
        return nav_g, blk_64

    def update(
        self,
        occ_mapper: LocalOccupancyMapper,
        max_stale_refresh: int = 1,
        terminal_mode: bool = False,
    ) -> None:
        """Incrementally update dirty/stale keyframes + 3-height marginalized posterior + area-corrected local refinement."""
        timing: Dict[str, float] = {"feature_ms": 0.0, "onnx_obs_ms": 0.0}
        t_all0 = time.perf_counter()

        total_recs = sum(len(kf.records) for kf in self.keyframes)
        if total_recs < 4:
            self.last_timing_ms = timing
            return

        self._last_occ_mask = occ_mapper.occupied_mask(thresh=0.65)
        self._last_grid_res = occ_mapper.res
        self._maybe_update_geometry(occ_mapper, timing)

        y_ref_a = float(self._y_ref_a or 0.0)
        y_ref_b = float(self._y_ref_b or 0.0)

        # 1. Update dirty keyframes (normally just the latest 1 keyframe -> 3 ONNX calls!)
        stale_kfs: List[SpatialKeyframeOmni] = []
        n_dirty_ran = 0
        for kf in self.keyframes:
            if kf.dirty_obs or kf.mu_a is None:
                kf.rebuild_angle_bins()
                if float(np.sum(kf.angle_mask)) >= 1.0:
                    mu_a, mu_b, sig_a, sig_b, _ = self.wm.predict_keyframe(
                        self.geo_feat_map, self.last_geo_map, self.segments, self.prop_graphs,
                        (kf.anchor_x, kf.anchor_y), kf.scan_angles_cw, kf.angle_mask,
                        self.tx_xy_global, rx_delta_xy=kf.rx_delta_xy, timing_accum=timing,
                    )
                    kf.mu_a, kf.mu_b, kf.sig_a, kf.sig_b = mu_a, mu_b, sig_a, sig_b
                    kf.cache_map_version = self.map_version
                    kf.compute_suffstats(y_ref_a, y_ref_b)
                    n_dirty_ran += 1
            elif kf.cache_map_version < self.map_version:
                stale_kfs.append(kf)

        # 2. Refresh stale keyframes when LiDAR discovers new walls (1/tick stays well within real-time budget!)
        if (self.always_refresh_stale or n_dirty_ran == 0) and stale_kfs:
            # Refresh oldest-map-version keyframes first so all trajectory baselines reflect newly discovered walls!
            stale_kfs.sort(key=lambda k: k.cache_map_version)
            for kf in stale_kfs[:max_stale_refresh]:
                if float(np.sum(kf.angle_mask)) >= 1.0:
                    mu_a, mu_b, sig_a, sig_b, _ = self.wm.predict_keyframe(
                        self.geo_feat_map, self.last_geo_map, self.segments, self.prop_graphs,
                        (kf.anchor_x, kf.anchor_y), kf.scan_angles_cw, kf.angle_mask,
                        self.tx_xy_global, rx_delta_xy=kf.rx_delta_xy, timing_accum=timing,
                    )
                    kf.mu_a, kf.mu_b, kf.sig_a, kf.sig_b = mu_a, mu_b, sig_a, sig_b
                    kf.cache_map_version = self.map_version
                    kf.compute_suffstats(y_ref_a, y_ref_b)

        # 3. O(N) incremental sufficient-statistics aggregation across all active keyframes!
        tb0 = time.perf_counter()
        valid_kfs = [kf for kf in self.keyframes if kf.s0 is not None and kf.m_cnt > 0]
        if not valid_kfs:
            self.last_timing_ms = timing
            return

        tot_m = sum(kf.m_cnt for kf in valid_kfs)
        if tot_m < 3:
            self.last_timing_ms = timing
            return

        kf_weights_map: Optional[Dict[int, Tuple[float, float]]] = None
        wb = 0.0
        if self.per_kf_rfb_gate:
            # First-principles reliability-weighted composite likelihood normalization:
            #   g_k = s_{b,k}^4 / (s_{b,k}^4 + tau^4),  w_{a,k} = 1/(1 + lam*g_k),  w_{b,k} = g_k/(1 + lam*g_k)
            # 1) Prevents early thermal-noise-censored RF-B keyframes from ever poisoning ll_b when later kfs rise.
            # 2) Keeps per-keyframe evidence budget constant when lam=1, preventing T_eff collapse when RF-B activates.
            # 3) Strictly shift-invariant to arbitrary y_a -> y_a + C_a and y_b -> y_b + C_b!
            tau4 = float(self.rfb_gate_tau_db) ** 4
            lam = float(self.dual_chan_lambda)
            kf_weights_map = {}
            tot_m_a = 0.0
            tot_m_b = 0.0
            tot_s0_a = np.zeros_like(valid_kfs[0].s0[:, :, 0])
            tot_s1_a = np.zeros_like(tot_s0_a)
            tot_s2_a = np.zeros_like(tot_s0_a)
            tot_lv_a = np.zeros_like(tot_s0_a)
            tot_s0_b = np.zeros_like(tot_s0_a)
            tot_s1_b = np.zeros_like(tot_s0_a)
            tot_s2_b = np.zeros_like(tot_s0_a)
            tot_lv_b = np.zeros_like(tot_s0_a)
            for kf in valid_kfs:
                if self.single_channel_a_only or kf.m_cnt < 2:
                    gk = 0.0
                else:
                    s4 = float(kf.rfb_std_db) ** 4
                    gk = (s4 / (s4 + tau4)) if (s4 + tau4) > 0.0 else 0.0
                    if gk < 1e-3:
                        gk = 0.0
                denom = 1.0 + lam * gk
                wa_k = 1.0 / denom
                wb_k = self.rfb_weight * gk / denom
                kf_weights_map[kf.kf_id] = (wa_k, wb_k)
                tot_m_a += wa_k * kf.m_cnt
                tot_s0_a += wa_k * kf.s0[:, :, 0]
                tot_s1_a += wa_k * kf.s1[:, :, 0]
                tot_s2_a += wa_k * kf.s2[:, :, 0]
                tot_lv_a += wa_k * kf.s_logvar[:, :, 0]
                if wb_k > 0.0:
                    tot_m_b += wb_k * kf.m_cnt
                    tot_s0_b += wb_k * kf.s0[:, :, 1]
                    tot_s1_b += wb_k * kf.s1[:, :, 1]
                    tot_s2_b += wb_k * kf.s2[:, :, 1]
                    tot_lv_b += wb_k * kf.s_logvar[:, :, 1]

            ll_a_xz, u_hat_a_xz, b_var_a_xz = invariant_t_from_suffstats(
                tot_s0_a, tot_s1_a, tot_s2_a, tot_lv_a, tot_m_a, nu=self.lik_nu
            )
            ll_b_xz, _, _ = invariant_t_from_suffstats(
                tot_s0_b, tot_s1_b, tot_s2_b, tot_lv_b, tot_m_b, nu=self.lik_nu
            )
            self._b_hat_a_xz = (y_ref_a - MU_ANCHOR_DB) + u_hat_a_xz
            self._b_var_a_xz = b_var_a_xz
            ll_xz = ll_a_xz + ll_b_xz  # [N, 3]
        else:
            tot_s0 = sum(kf.s0 for kf in valid_kfs)
            tot_s1 = sum(kf.s1 for kf in valid_kfs)
            tot_s2 = sum(kf.s2 for kf in valid_kfs)
            tot_lv = sum(kf.s_logvar for kf in valid_kfs)

            ll_a_xz, u_hat_a_xz, b_var_a_xz = invariant_t_from_suffstats(
                tot_s0[:, :, 0], tot_s1[:, :, 0], tot_s2[:, :, 0], tot_lv[:, :, 0], tot_m, nu=self.lik_nu
            )
            ll_b_xz, _, _ = invariant_t_from_suffstats(
                tot_s0[:, :, 1], tot_s1[:, :, 1], tot_s2[:, :, 1], tot_lv[:, :, 1], tot_m, nu=self.lik_nu
            )
            # Reconstruct GLS offset estimate b_hat_a_xz = y_ref_a - MU_ANCHOR_DB + u_hat_a_xz
            self._b_hat_a_xz = (y_ref_a - MU_ANCHOR_DB) + u_hat_a_xz
            self._b_var_a_xz = b_var_a_xz

            # Strictly shift-invariant RF-B modulation gate (depends ONLY on centered std(y_b)!)
            if self.single_channel_a_only:
                wb = 0.0
            else:
                yb_valid = np.concatenate([kf.obs_b[kf.angle_mask > 0.5] for kf in valid_kfs], axis=0)
                rms_b = float(np.std(yb_valid))
                wb = 1.0 / (1.0 + math.exp(-(rms_b - 2.2) / 0.6))
            if self.norm_dual_chan == "l1":
                ll_xz = (ll_a_xz + wb * ll_b_xz) / (1.0 + wb)
            elif self.norm_dual_chan == "l2":
                ll_xz = (ll_a_xz + wb * ll_b_xz) / math.hypot(1.0, wb)
            else:
                ll_xz = ll_a_xz + wb * ll_b_xz  # [N, 3]

        occ_mask = self._last_occ_mask
        nx, ny = occ_mask.shape
        ix_p = np.clip(np.floor(self.px / occ_mapper.res).astype(np.int32), 0, nx - 1)
        iy_p = np.clip(np.floor(self.py / occ_mapper.res).astype(np.int32), 0, ny - 1)
        if self.topo_reachability_guard and self._last_rx_xy is not None:
            reach_tx = self._compute_tx_reachability_mask(occ_mapper, self._last_rx_xy)
            self._last_reach_tx_mask = reach_tx
            invalid_tx = occ_mask[ix_p, iy_p] | (~reach_tx[ix_p, iy_p])
        else:
            self._last_reach_tx_mask = None
            invalid_tx = occ_mask[ix_p, iy_p]
        log_prior_xy = np.where(invalid_tx, -8.0, 0.0)

        if self.marginalize_height:
            w_glob, log_xy, p_z_xy = marginalize_height_loglik(
                ll_xz, self.wm.z_prior, log_prior_xy=log_prior_xy, temperature=max(1.0, self.likelihood_temp)
            )
            self.p_z_given_xy = p_z_xy
        else:
            # Ablation O2: fixed mid-height node (no height marginalization!)
            z_idx = self.fixed_height_idx
            z_one = np.zeros(OMNI_HEIGHT_NODES, dtype=np.float64)
            z_one[z_idx] = 1.0
            w_glob, log_xy, p_z_xy = marginalize_height_loglik(
                ll_xz, z_one, log_prior_xy=log_prior_xy, temperature=max(1.0, self.likelihood_temp)
            )
            self.p_z_given_xy = p_z_xy

        self.log_w = log_xy
        self._combined_xy = (self.px, self.py, w_glob)
        self._refined_mode_xy = None
        tb1 = time.perf_counter()
        timing["belief_ms"] = (tb1 - tb0) * 1e3

        # 4. Area-corrected 256-site local refinement (`0.15 m` normal / `0.10 m` terminal)
        # Triggered once posterior concentrates (or in terminal regime), capped to <= 2 kf evals/tick for <=25ms P95!
        tl0 = time.perf_counter()
        if self.use_local_refinement and len(valid_kfs) >= 2:
            eff_occ_c = (
                occ_mask | (~self._last_reach_tx_mask)
                if (self.topo_reachability_guard and self._last_reach_tx_mask is not None)
                else occ_mask
            )
            bs_coarse = spatial_posterior_clusters(
                self.px, self.py, w_glob, cluster_radius_m=1.15, max_clusters=4,
                occ_mask=eff_occ_c, grid_res=occ_mapper.res,
            )
            rx_cur = (valid_kfs[-1].anchor_x, valid_kfs[-1].anchor_y)
            d_coarse = math.hypot(float(bs_coarse["mode_x"]) - rx_cur[0], float(bs_coarse["mode_y"]) - rx_cur[1])
            if terminal_mode or (d_coarse < self.local_refine_dist_m and float(bs_coarse.get("top_cluster_prob", 0.0)) >= 0.30 and float(bs_coarse["std_pos_m"]) < 2.4):
                self._run_area_corrected_local_256(
                    bs_coarse, w_glob, valid_kfs[-3:], occ_mask, occ_mapper.res, wb, terminal_mode, timing,
                    kf_weights_map=kf_weights_map,
                )
        timing["local_refine_ms"] = (time.perf_counter() - tl0) * 1e3
        timing["update_total_ms"] = (time.perf_counter() - t_all0) * 1e3
        self.last_timing_ms = timing

    def _run_area_corrected_local_256(
        self,
        bs_coarse: Dict[str, object],
        w_glob: np.ndarray,
        recent_kfs: List[SpatialKeyframeOmni],
        occ_mask: np.ndarray,
        grid_res: float,
        wb: float,
        terminal_mode: bool,
        timing: Dict[str, float],
        kf_weights_map: Optional[Dict[int, Tuple[float, float]]] = None,
    ) -> None:
        """256-point fine 2D refinement (`0.15 m` normal / `0.10 m` terminal) with strict area mass conservation.

        Global coarse grid owns total mass inside the refined patch; local fine grid ONLY redistributes
        that exact mass inside the patch (zero coarse/fine double-counting!).
        """
        cx, cy = float(bs_coarse["mode_x"]), float(bs_coarse["mode_y"])
        spacing = 0.10 if terminal_mode else 0.15

        need_rebuild = (
            self._local_xy is None
            or self._local_center_xy is None
            or abs(spacing - self._local_spacing_m) > 1e-3
            or math.hypot(cx - self._local_center_xy[0], cy - self._local_center_xy[1]) > (0.28 if terminal_mode else 0.42)
        )
        if need_rebuild:
            # 16x16 = 256 fine sites centered on top cluster medoid (exact 1 static ONNX batch!)
            half = 7.5 * spacing
            gx = np.linspace(cx - half, cx + half, 16)
            gy = np.linspace(cy - half, cy + half, 16)
            GX, GY = np.meshgrid(gx, gy, indexing="ij")
            lx = np.clip(GX.ravel(), 0.20, self.width_x - 0.20).astype(np.float32)
            ly = np.clip(GY.ravel(), 0.20, self.height_y - 0.20).astype(np.float32)
            self._local_xy = np.stack([lx, ly], axis=-1)
            self._local_center_xy = (cx, cy)
            self._local_spacing_m = spacing
            self._local_grid_id += 1
            # Mark which global grid cells fall inside this refined box (strict area replacement!)
            pad = half + 0.5 * spacing
            self._local_covered_global_mask = (
                (np.abs(self.px - cx) <= pad) & (np.abs(self.py - cy) <= pad)
            )

        assert self._local_xy is not None and self._local_covered_global_mask is not None
        loc_xy = self._local_xy
        n_loc = len(loc_xy)

        # Evaluate missing/stale keyframes for this local_grid_id (at most 2 per tick to keep P95 <= 25 ms!)
        n_loc_eval = 0
        for kf in reversed(recent_kfs):
            if kf.local_grid_id != self._local_grid_id or kf.local_map_version < self.map_version or kf.loc_mu_a is None:
                if n_loc_eval >= 2:
                    continue
                ma, mb, sa, sb, _ = self.wm.predict_keyframe(
                    self.geo_feat_map, self.last_geo_map, self.segments, self.prop_graphs,
                    (kf.anchor_x, kf.anchor_y), kf.scan_angles_cw, kf.angle_mask,
                    loc_xy, rx_delta_xy=kf.rx_delta_xy, timing_accum=timing,
                )
                kf.loc_mu_a, kf.loc_mu_b, kf.loc_sig_a, kf.loc_sig_b = ma, mb, sa, sb
                kf.local_grid_id = self._local_grid_id
                kf.local_map_version = self.map_version
                n_loc_eval += 1

        ready_kfs = [kf for kf in recent_kfs if kf.local_grid_id == self._local_grid_id and kf.loc_mu_a is not None]
        if not ready_kfs:
            return
        y_a = np.concatenate([kf.obs_a for kf in ready_kfs], axis=0)
        y_b = np.concatenate([kf.obs_b for kf in ready_kfs], axis=0)
        mask = np.concatenate([kf.angle_mask > 0.5 for kf in ready_kfs], axis=0)
        if int(np.sum(mask)) < 4:
            return

        # Stack [M, N_loc * 3] and evaluate exact trajectory-level height-marginalized Student-t!
        mu_a_s = np.concatenate([kf.loc_mu_a.transpose(2, 0, 1) for kf in ready_kfs], axis=0)  # [M, N_loc, 3]
        mu_b_s = np.concatenate([kf.loc_mu_b.transpose(2, 0, 1) for kf in ready_kfs], axis=0)
        sg_a_s = np.concatenate([kf.loc_sig_a.transpose(2, 0, 1) for kf in ready_kfs], axis=0)
        sg_b_s = np.concatenate([kf.loc_sig_b.transpose(2, 0, 1) for kf in ready_kfs], axis=0)
        M = len(y_a)

        if kf_weights_map is not None:
            slot_wa = np.concatenate(
                [(kf.angle_mask > 0.5).astype(np.float64) * kf_weights_map.get(kf.kf_id, (1.0, 0.0))[0] for kf in ready_kfs],
                axis=0,
            )
            slot_wb = np.concatenate(
                [(kf.angle_mask > 0.5).astype(np.float64) * kf_weights_map.get(kf.kf_id, (1.0, 0.0))[1] for kf in ready_kfs],
                axis=0,
            )
            ll_a = invariant_t_loglik_weighted(
                y_a, mu_a_s.reshape(M, n_loc * 3), sg_a_s.reshape(M, n_loc * 3), slot_wa, nu=self.lik_nu
            ).reshape(n_loc, 3)
            ll_b = invariant_t_loglik_weighted(
                y_b, mu_b_s.reshape(M, n_loc * 3), sg_b_s.reshape(M, n_loc * 3), slot_wb, nu=self.lik_nu
            ).reshape(n_loc, 3)
            ll_xz = ll_a + ll_b
        else:
            ll_a = invariant_t_loglik_masked(y_a, mu_a_s.reshape(M, n_loc * 3), sg_a_s.reshape(M, n_loc * 3), mask, nu=self.lik_nu).reshape(n_loc, 3)
            ll_b = invariant_t_loglik_masked(y_b, mu_b_s.reshape(M, n_loc * 3), sg_b_s.reshape(M, n_loc * 3), mask, nu=self.lik_nu).reshape(n_loc, 3)
            if self.norm_dual_chan == "l1":
                ll_xz = (ll_a + wb * ll_b) / (1.0 + wb)
            elif self.norm_dual_chan == "l2":
                ll_xz = (ll_a + wb * ll_b) / math.hypot(1.0, wb)
            else:
                ll_xz = ll_a + wb * ll_b

        nx, ny = occ_mask.shape
        ix = np.clip(np.floor(loc_xy[:, 0] / grid_res).astype(np.int32), 0, nx - 1)
        iy = np.clip(np.floor(loc_xy[:, 1] / grid_res).astype(np.int32), 0, ny - 1)
        if self.topo_reachability_guard and self._last_reach_tx_mask is not None:
            invalid_loc = occ_mask[ix, iy] | (~self._last_reach_tx_mask[ix, iy])
        else:
            invalid_loc = occ_mask[ix, iy]
        log_prior = np.where(invalid_loc, -8.0, 0.0)

        z_prior = self.wm.z_prior if self.marginalize_height else np.eye(OMNI_HEIGHT_NODES)[self.fixed_height_idx]
        w_loc, _, _ = marginalize_height_loglik(
            ll_xz, z_prior, log_prior_xy=log_prior, temperature=max(1.0, self.likelihood_temp)
        )
        self._local_w = w_loc

        # Strictly area-conserving splice: replace covered global sites with redistributed fine sites!
        cov_mask = self._local_covered_global_mask
        patch_mass = float(np.sum(w_glob[cov_mask]))
        if patch_mass > 1e-4:
            keep = ~cov_mask
            comb_x = np.concatenate([self.px[keep], loc_xy[:, 0]], axis=0)
            comb_y = np.concatenate([self.py[keep], loc_xy[:, 1]], axis=0)
            comb_w = np.concatenate([w_glob[keep], w_loc * patch_mass], axis=0)
            comb_w = comb_w / max(1e-15, float(np.sum(comb_w)))
            self._combined_xy = (comb_x, comb_y, comb_w)

        eff_occ_l = (
            occ_mask | (~self._last_reach_tx_mask)
            if (self.topo_reachability_guard and self._last_reach_tx_mask is not None)
            else occ_mask
        )
        bs_loc = spatial_posterior_clusters(
            loc_xy[:, 0], loc_xy[:, 1], w_loc, cluster_radius_m=0.45, max_clusters=2,
            occ_mask=eff_occ_l, grid_res=grid_res,
        )
        self._refined_mode_xy = (float(bs_loc["mode_x"]), float(bs_loc["mode_y"]))

    def _extract_frontier_viewpoints(
        self,
        occ_mapper: LocalOccupancyMapper,
        xy_x: np.ndarray,
        xy_y: np.ndarray,
        xy_w: np.ndarray,
        robot_xy: Tuple[float, float],
        max_frontiers: int = 3,
        reach_nav_mask: Optional[np.ndarray] = None,
        reach_tx_mask: Optional[np.ndarray] = None,
    ) -> List[Tuple[float, float, float]]:
        res = occ_mapper.res
        occ = occ_mapper.occupied_mask(thresh=0.60)
        seen = occ_mapper.seen
        free = seen & (~occ)
        unk = ~seen
        nx, ny = occ.shape

        inf_c = max(1, int(math.ceil(0.42 / res)))
        yy, xx = np.ogrid[-inf_c : inf_c + 1, -inf_c : inf_c + 1]
        safe_free = free & (~binary_dilation(occ, structure=(xx * xx + yy * yy <= inf_c * inf_c)))
        safe_free[0, :] = safe_free[-1, :] = safe_free[:, 0] = safe_free[:, -1] = False
        if reach_nav_mask is not None:
            safe_free = safe_free & reach_nav_mask

        frontier = safe_free & binary_dilation(unk)
        if not np.any(frontier):
            return []
        labeled, n_comp = label(frontier)
        if n_comp == 0:
            return []

        ix_s = np.clip(np.floor(xy_x / res).astype(np.int32), 0, nx - 1)
        iy_s = np.clip(np.floor(xy_y / res).astype(np.int32), 0, ny - 1)
        is_unk = unk[ix_s, iy_s]
        if reach_tx_mask is not None:
            is_unk = is_unk & reach_tx_mask[ix_s, iy_s]
        unk_x, unk_y, unk_w = xy_x[is_unk], xy_y[is_unk], xy_w[is_unk]

        out: List[Tuple[float, float, float]] = []
        for cid in range(1, n_comp + 1):
            pts = np.argwhere(labeled == cid)
            if len(pts) < 3:
                continue
            mean_c = np.mean(pts, axis=0)
            best_i = int(np.argmin(np.sum((pts - mean_c) ** 2, axis=1)))
            fx, fy = occ_mapper.grid_to_world(int(pts[best_i, 0]), int(pts[best_i, 1]))
            if math.hypot(fx - robot_xy[0], fy - robot_xy[1]) < 0.60:
                continue
            if len(unk_w) > 0:
                d_u = np.hypot(unk_x - fx, unk_y - fy)
                f_gain = float(np.sum(unk_w * np.exp(-0.5 * (d_u / 2.8) ** 2)))
            else:
                f_gain = 0.0
            out.append((fx, fy, f_gain))

        out.sort(key=lambda t: t[2], reverse=True)
        return out[:max_frontiers]

    def _compute_fast_location_eig_1batch(
        self,
        actions: List[Tuple[float, float, np.ndarray]],  # up to 8 actions: (ax, ay, scan_angles[6])
        clusters: List[Dict[str, object]],
        weights: np.ndarray,
    ) -> np.ndarray:
        """Fast moment-matched height-mixed location EIG `I_fast(a)` in ONE [256, 104] static ONNX call!

        Propagates BOTH:
          - unknown TX height conditional uncertainty `p(z_j | s_i, D)` via exact Gaussian mixture moment matching
          - remaining P0 offset uncertainty `1 / A_ij` via `C_ij = diag(sig^2) + (1/A_ij) * 1 1^T`
        Strictly shift-invariant to `y -> y + C`!
        """
        n_act = len(actions)
        if n_act == 0 or not clusters or len(self.keyframes) == 0:
            return np.zeros(n_act, dtype=np.float64)

        # 1. Stratified sampling of 32 distinct XY hypotheses across top spatial clusters (preserving tails!)
        n_hyp = 32
        n_c = min(6, len(clusters))
        c_probs = np.array([float(clusters[c]["prob"]) for c in range(n_c)], dtype=np.float64)
        c_probs = c_probs / max(1e-12, float(np.sum(c_probs)))

        counts = np.maximum(2, np.round(c_probs * n_hyp).astype(int))
        while int(np.sum(counts)) > n_hyp:
            counts[int(np.argmax(counts))] -= 1
        while int(np.sum(counts)) < n_hyp:
            counts[int(np.argmax(c_probs))] += 1

        h_idx_list: List[int] = []
        h_w_list: List[float] = []
        for c in range(n_c):
            sites = np.asarray(clusters[c]["site_indices"], dtype=np.int32)
            pw = weights[sites]
            pw_sum = float(np.sum(pw))
            pw = (pw / pw_sum) if pw_sum > 1e-15 else np.full(len(sites), 1.0 / max(1, len(sites)))
            k_c = int(counts[c])
            cdf = np.cumsum(pw)
            u = (np.arange(k_c) + 0.5) / float(k_c)
            chosen = np.clip(np.searchsorted(cdf, u), 0, len(sites) - 1)
            for idx_local in chosen:
                h_idx_list.append(int(sites[idx_local]))
                h_w_list.append(float(c_probs[c]) / float(k_c))

        h_idx = np.asarray(h_idx_list[:n_hyp], dtype=np.int32)
        h_w = np.asarray(h_w_list[:n_hyp], dtype=np.float64)
        h_w = h_w / max(1e-12, float(np.sum(h_w)))
        h_tx = self.tx_xy_global[h_idx]                  # [32, 2]
        h_pz = self.p_z_given_xy[h_idx]                  # [32, 3]
        h_bhat = self._b_hat_a_xz[h_idx]                 # [32, 3]
        h_bvar = np.minimum(100.0, self._b_var_a_xz[h_idx])  # [32, 3]

        # 2. Evaluate candidate actions x 32 stratified XY hypotheses
        #    - For V3-Omni (`hasattr(wm, "run_obs_chunks")`): batch ALL [n_act * 32 <= 256, 104] in ONE ONNX call!
        #    - For full-map neural baselines (`NeuralRadioMapWorldModelAdapter`): 1 cached 64x64 map pass per pose!
        amask = np.ones(6, dtype=np.float32)
        mu_a_actions: List[np.ndarray] = []
        sig_a_actions: List[np.ndarray] = []

        if hasattr(self.wm, "run_obs_chunks"):
            # Batch ONE undirected Dijkstra over all unique action nodes (eliminates 16 separate Dijkstras -> 4x faster!)
            G = 64
            res_g = self.wm.extent_m / G
            _, go = self.prop_graphs
            uniq_nodes_list: List[int] = []
            act_node_idx: List[int] = []
            node_to_pos: Dict[int, int] = {}
            for ax, ay, _ in actions:
                nid = int(np.clip(math.floor(ax / res_g), 0, G - 1)) * G + int(np.clip(math.floor(ay / res_g), 0, G - 1))
                if nid not in node_to_pos:
                    node_to_pos[nid] = len(uniq_nodes_list)
                    uniq_nodes_list.append(nid)
                act_node_idx.append(node_to_pos[nid])
            dist_o_mat, pred_o_mat = dijkstra(
                go, directed=False, indices=np.asarray(uniq_nodes_list, dtype=np.int32), return_predecessors=True
            )

            feats_all = np.zeros((n_act * n_hyp, OMNI_INPUT_DIM), dtype=np.float32)
            phys_list = []
            pose_cache: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
            for ai, (ax, ay, angs) in enumerate(actions):
                pkey = (int(round(ax * 20)), int(round(ay * 20)))
                if pkey in pose_cache:
                    pack = pose_cache[pkey]
                else:
                    u_pos = act_node_idx[ai]
                    geod_a = compute_geodesic_portal_fields_omni(
                        (ax, ay), h_tx, self.last_geo_map, extent_m=self.wm.extent_m,
                        graphs=self.prop_graphs,
                        dist_o_precomp=dist_o_mat[u_pos],
                        pred_o_precomp=pred_o_mat[u_pos],
                        dist_k_precomp=dist_o_mat[u_pos],
                    )
                    pack = extract_multiangle_features_v3_omni(
                        self.geo_feat_map, self.last_geo_map, (ax, ay), angs, amask,
                        h_tx, extent_m=self.wm.extent_m,
                        segments=self.segments, prop_graphs=self.prop_graphs,
                        geod_precomp=geod_a, z_nodes=self.wm.z_nodes,
                    )
                    pose_cache[pkey] = pack
                feats_all[ai * n_hyp : (ai + 1) * n_hyp] = pack["cand_feat"]
                phys_list.append(pack)

            raw_256 = self.wm.run_obs_chunks(feats_all)  # 1 SINGLE ONNX CALL!
            freq_hz = float(getattr(self.wm, "frequency_hz", 3.0e9))
            fixed_sig = getattr(self.wm, "fixed_sigma_db", None)
            for ai in range(n_act):
                raw_a = raw_256[ai * n_hyp : (ai + 1) * n_hyp]
                mu_a, _, sig_a, _, mlog = combine_physics_skeleton_omni_numpy(raw_a, phys_list[ai], frequency_hz=freq_hz)
                if fixed_sig is not None:
                    sig_a = np.full_like(sig_a, float(fixed_sig), dtype=np.float32)
                else:
                    pred_mode = np.argmax(mlog, axis=-1)
                    sig_a = np.clip(sig_a * self.wm.mode_sigma_scales[pred_mode], 2.0, 18.0)
                mu_a_actions.append(mu_a)
                sig_a_actions.append(sig_a)
        else:
            for ax, ay, angs in actions:
                mu_a, _, sig_a, _, _ = self.wm.predict_keyframe(
                    self.geo_feat_map, self.last_geo_map, self.segments, self.prop_graphs,
                    (ax, ay), angs, amask, h_tx,
                )
                mu_a_actions.append(mu_a)
                sig_a_actions.append(sig_a)

        # 3. Moment-matched height-mixed location EIG:
        #    I_fast(a) = 0.5 * (log|C_bar + B_a| - log|C_bar|)
        eigs = np.zeros(n_act, dtype=np.float64)
        ones6 = np.ones((6, 6), dtype=np.float64)
        eye6 = np.eye(6, dtype=np.float64)

        for ai in range(n_act):
            mu_a = mu_a_actions[ai]
            sig_a = sig_a_actions[ai]

            # Predictive mean m_{ij,a} = mu_{ij,a} + b_hat_{ij}  [32, 3, 6]
            m_ij = mu_a.astype(np.float64) + h_bhat[:, :, None]
            # Center across hypotheses so common P0 offset cancels cleanly before squaring!
            m_i = np.sum(h_pz[:, :, None] * m_ij, axis=1)  # [32, 6]
            m_bar = np.sum(h_w[:, None] * m_i, axis=0, keepdims=True)  # [1, 6]

            # Between-location covariance B_a [6, 6]
            dm_loc = m_i - m_bar  # [32, 6]
            B_a = (dm_loc.T * h_w[None, :]) @ dm_loc

            # Within-location expected covariance C_bar [6, 6] (noise + P0 var + height-mixture spread!)
            # Diagonal noise term: sum_i w_i sum_j p(z_j|s_i) sig_{ij}^2
            exp_diag = np.sum((h_w[:, None] * h_pz)[:, :, None] * (sig_a.astype(np.float64) ** 2), axis=(0, 1))  # [6]
            # Rank-1 P0 uncertainty term: (sum_i w_i sum_j p(z_j|s_i) b_var_{ij}) * 1 1^T
            exp_bvar = float(np.sum((h_w[:, None] * h_pz) * h_bvar))
            # Height-mixture spread: sum_i w_i sum_j p(z_j|s_i) (m_ij - m_i)(m_ij - m_i)^T
            dm_z = m_ij - m_i[:, None, :]  # [32, 3, 6]
            wz = (h_w[:, None] * h_pz).reshape(-1)  # [96]
            dm_z_flat = dm_z.reshape(-1, 6)
            H_spread = (dm_z_flat.T * wz[None, :]) @ dm_z_flat

            C_bar = np.diag(exp_diag) + exp_bvar * ones6 + H_spread + 1e-4 * eye6
            _, ld_c = np.linalg.slogdet(C_bar)
            _, ld_tot = np.linalg.slogdet(C_bar + B_a)
            eigs[ai] = max(0.0, 0.5 * float(ld_tot - ld_c))

        return eigs

    def plan_active_waypoint_and_gimbal(
        self,
        robot_x: float,
        robot_y: float,
        yaw_cw_deg: float,
        occ_mapper: LocalOccupancyMapper,
    ) -> Tuple[Tuple[float, float], float, float, float]:
        """Select optimal waypoint & gimbal window via unified POMDP utility with fast location EIG."""
        tp0 = time.perf_counter()
        bsum = self.summary()
        mode_x, mode_y = float(bsum["mode_x"]), float(bsum["mode_y"])
        clusters = bsum["clusters"]
        std_pos = float(bsum["std_pos_m"])
        top_prob = float(bsum.get("top_cluster_prob", 0.0))
        dist_mode = math.hypot(mode_x - robot_x, mode_y - robot_y)

        # Compute robot's exact reachable component on inflated occupancy map when `reachable_goal_guard=True`
        occ_nav = occ_mapper.occupied_mask(thresh=0.60)
        inf_c = max(1, int(math.ceil(0.38 / occ_mapper.res)))
        yy, xx = np.ogrid[-inf_c : inf_c + 1, -inf_c : inf_c + 1]
        blocked = binary_dilation(occ_nav, structure=(xx * xx + yy * yy <= inf_c * inf_c))
        blocked[0, :] = blocked[-1, :] = blocked[:, 0] = blocked[:, -1] = True

        reach_mask: Optional[np.ndarray] = None
        reach_pts: Optional[np.ndarray] = None
        mode_reachable = True
        if self.reachable_goal_guard:
            rs_ix, rs_iy = occ_mapper.world_to_grid(robot_x, robot_y)
            blocked_r = blocked.copy()
            blocked_r[rs_ix, rs_iy] = False
            struct8 = np.ones((3, 3), dtype=np.int32)
            comp_lbl, _ = label(~blocked_r, structure=struct8)
            r_cid = int(comp_lbl[rs_ix, rs_iy])
            if r_cid == 0 or int(np.sum(comp_lbl == r_cid)) <= 1:
                # Carve 1-step escape bridge if robot grazed inside inflation halo
                free_all = np.argwhere(~blocked_r)
                if len(free_all) > 1:
                    d2_s = (free_all[:, 0] - rs_ix) ** 2 + (free_all[:, 1] - rs_iy) ** 2
                    d2_s[(free_all[:, 0] == rs_ix) & (free_all[:, 1] == rs_iy)] = 10**9
                    bi = int(np.argmin(d2_s))
                    tx_i, ty_i = int(free_all[bi, 0]), int(free_all[bi, 1])
                    steps = max(abs(tx_i - rs_ix), abs(ty_i - rs_iy), 1)
                    if steps <= inf_c + 1:
                        for k in range(1, steps + 1):
                            bx = int(round(rs_ix + (tx_i - rs_ix) * k / steps))
                            by = int(round(rs_iy + (ty_i - rs_iy) * k / steps))
                            if not occ_nav[bx, by]:
                                blocked_r[bx, by] = False
                        comp_lbl, _ = label(~blocked_r, structure=struct8)
                        r_cid = int(comp_lbl[rs_ix, rs_iy])
            if r_cid > 0:
                reach_mask = comp_lbl == r_cid
                reach_pts = np.argwhere(reach_mask)
                mx_i, my_i = occ_mapper.world_to_grid(mode_x, mode_y)
                mode_reachable = bool(reach_mask[mx_i, my_i])
                if not mode_reachable and self._last_reach_tx_mask is not None:
                    # Allow direct_mode when mode sits cleanly inside reach_tx (e.g., 20 cm from a reachable wall)
                    mode_reachable = bool(self._last_reach_tx_mask[mx_i, my_i])

        def project_reachable(px: float, py: float) -> Tuple[float, float]:
            if not self.reachable_goal_guard or reach_pts is None or len(reach_pts) == 0:
                return (px, py)
            gx_i, gy_i = occ_mapper.world_to_grid(px, py)
            if reach_mask is not None and reach_mask[gx_i, gy_i]:
                return (px, py)
            d2 = (reach_pts[:, 0] - gx_i) ** 2 + (reach_pts[:, 1] - gy_i) ** 2
            bi = int(np.argmin(d2))
            return occ_mapper.grid_to_world(int(reach_pts[bi, 0]), int(reach_pts[bi, 1]))

        direct_cond = (
            (dist_mode < 2.2 and (top_prob >= 0.35 or std_pos < 1.8))
            or (top_prob >= 0.45 and std_pos < 1.8)
        )
        if (not self.use_active_planner) or (not clusters) or (self.prop_graphs is None) or (
            mode_reachable and direct_cond
        ):
            dx_m, dy_m = mode_x - robot_x, mode_y - robot_y
            look_cw = -math.degrees(math.atan2(dy_m, dx_m))
            rel_body = wrap_deg(look_cw - yaw_cw_deg)
            raw_span = (116.0 if std_pos > 1.3 else 92.0) if self.wide_gimbal_span else (110.0 if std_pos > 2.0 else 72.0)
            g_center, g_span = clamp_gimbal_window(rel_body, raw_span)
            safe_mode = project_reachable(mode_x, mode_y)
            self._prev_committed_goal = safe_mode
            self._prev_action_lbl = "direct_mode"
            self._last_eig_candidates = [
                {"x": float(safe_mode[0]), "y": float(safe_mode[1]), "eig": 0.0, "label": "direct_mode", "selected": True}
            ]
            self.last_timing_ms["eig_ms"] = (time.perf_counter() - tp0) * 1e3
            return safe_mode, g_center, g_span, 0.0

        # Throttle full 8-action EIG evaluation to ~1.1 Hz (every 2nd plan tick)
        self._plan_tick += 1
        if (self._plan_tick % 2 == 0) and (self._last_active_result is not None):
            prev_g, _, _, prev_eig = self._last_active_result
            look_cw = -math.degrees(math.atan2(mode_y - robot_y, mode_x - robot_x))
            rel_body = wrap_deg(look_cw - yaw_cw_deg)
            g_center, g_span = clamp_gimbal_window(rel_body, (116.0 if std_pos > 1.3 else 94.0) if self.wide_gimbal_span else (110.0 if std_pos > 2.0 else 75.0))
            self.last_timing_ms["eig_ms"] = (time.perf_counter() - tp0) * 1e3
            return project_reachable(*prev_g), g_center, g_span, prev_eig

        w_glob = self.weights()
        G = 64
        res_g = self.wm.extent_m / G
        if self.topo_reachability_guard:
            go_plan, nav_blk_64 = self._get_navigable_graph_64(occ_mapper, blocked)

            def _snap_nav_node(wx: float, wy: float) -> int:
                gx_i = int(np.clip(math.floor(wx / res_g), 0, G - 1))
                gy_i = int(np.clip(math.floor(wy / res_g), 0, G - 1))
                if not nav_blk_64[gx_i, gy_i]:
                    return gx_i * G + gy_i
                best_n = gx_i * G + gy_i
                best_d2 = 999
                for dx_s in range(-2, 3):
                    for dy_s in range(-2, 3):
                        qx, qy = gx_i + dx_s, gy_i + dy_s
                        if 0 <= qx < G and 0 <= qy < G and not nav_blk_64[qx, qy]:
                            d2 = dx_s * dx_s + dy_s * dy_s
                            if d2 < best_d2:
                                best_d2 = d2
                                best_n = qx * G + qy
                return best_n

            r_node = _snap_nav_node(robot_x, robot_y)
            m_safe_x, m_safe_y = project_reachable(mode_x, mode_y)
            m_node = _snap_nav_node(m_safe_x, m_safe_y)
        else:
            _, go_plan = self.prop_graphs
            r_node = int(np.clip(math.floor(robot_x / res_g), 0, G - 1)) * G + int(np.clip(math.floor(robot_y / res_g), 0, G - 1))
            m_node = int(np.clip(math.floor(mode_x / res_g), 0, G - 1)) * G + int(np.clip(math.floor(mode_y / res_g), 0, G - 1))

        # Batched 2-source undirected Dijkstra from [robot_node, top_cluster_mode_node] (< 0.8 ms total!):
        # Gives EXACT geodesic travel cost from robot AND exact geodesic progress around L-bends/walls to mode!
        d_pair = dijkstra(go_plan, directed=False, indices=np.array([r_node, m_node], dtype=np.int32), return_predecessors=False)
        dist_from_r = d_pair[0]
        dist_from_m = d_pair[1]
        d_r_to_m = float(dist_from_m[r_node]) if math.isfinite(dist_from_m[r_node]) else math.hypot(mode_x - robot_x, mode_y - robot_y) + 4.0

        blocked[0, :] = blocked[-1, :] = blocked[:, 0] = blocked[:, -1] = False

        def is_safe_pt(px: float, py: float) -> bool:
            if not (0.45 < px < self.width_x - 0.45 and 0.45 < py < self.height_y - 0.45):
                return False
            ix, iy = occ_mapper.world_to_grid(px, py)
            if reach_mask is not None:
                return bool(reach_mask[ix, iy])
            return not bool(blocked[ix, iy])

        def make_scan_angs(ax: float, ay: float, target_x: float, target_y: float, span_deg: float) -> np.ndarray:
            look = -math.degrees(math.atan2(target_y - ay, target_x - ax))
            return np.array([wrap_deg(look + off) for off in np.linspace(-span_deg, span_deg, 6)], dtype=np.float32)

        # Construct up to 8 diverse actions: 2 cluster approaches + 2 frontiers + 2 lateral parallax + 1 rescan + 1 fallback
        raw_actions: List[Tuple[float, float, float, float, np.ndarray, float, str]] = []

        for ci in range(min(2, len(clusters))):
            cx, cy = float(clusters[ci]["medoid_x"]), float(clusters[ci]["medoid_y"])
            if self.topo_reachability_guard:
                cx, cy = project_reachable(cx, cy)
            d_c = math.hypot(cx - robot_x, cy - robot_y)
            frac = min(1.0, 2.2 / max(0.3, d_c))
            ox, oy = robot_x + frac * (cx - robot_x), robot_y + frac * (cy - robot_y)
            if not is_safe_pt(ox, oy):
                ox, oy = cx, cy
            raw_actions.append((cx, cy, ox, oy, make_scan_angs(ox, oy, cx, cy, 85.0), 0.0, f"cluster_{ci}"))

        frontiers = self._extract_frontier_viewpoints(
            occ_mapper, self.px, self.py, w_glob, (robot_x, robot_y), max_frontiers=2,
            reach_nav_mask=(reach_mask if self.topo_reachability_guard else None),
            reach_tx_mask=(self._last_reach_tx_mask if self.topo_reachability_guard else None),
        )
        for fi, (fx, fy, fgain) in enumerate(frontiers):
            raw_actions.append((fx, fy, fx, fy, make_scan_angs(fx, fy, mode_x, mode_y, 105.0), fgain, f"frontier_{fi}"))

        # 2 Lateral Mecanum parallax actions (1.0 m perpendicular to mode bearing!)
        bear_rad = math.atan2(mode_y - robot_y, mode_x - robot_x)
        for sign, lbl in ((+1.0, "strafe_L"), (-1.0, "strafe_R")):
            ang_p = bear_rad + sign * 0.5 * math.pi
            sx = robot_x + 1.0 * math.cos(ang_p)
            sy = robot_y + 1.0 * math.sin(ang_p)
            if is_safe_pt(sx, sy):
                raw_actions.append((sx, sy, sx, sy, make_scan_angs(sx, sy, mode_x, mode_y, 95.0), 0.0, lbl))

        # In-place complementary wide scan action
        raw_actions.append((
            robot_x, robot_y, robot_x, robot_y,
            make_scan_angs(robot_x, robot_y, mode_x, mode_y, 125.0), 0.0, "rescan",
        ))
        raw_actions = raw_actions[:8]

        eig_inputs = [(a[2], a[3], a[4]) for a in raw_actions]
        eigs = self._compute_fast_location_eig_1batch(eig_inputs, clusters, w_glob)

        # Score actions using exact geodesic progress around bends/walls + normalized bounded EIG!
        best_j = -1e18
        best_idx = 0
        for ai, (gx_a, gy_a, ox_a, oy_a, _, fgain, lbl) in enumerate(raw_actions):
            if lbl == "rescan" and self._prev_action_lbl == "rescan":
                continue  # Never stall in place on repeated rescan!
            if self.topo_reachability_guard:
                o_node = _snap_nav_node(ox_a, oy_a)
                g_node = _snap_nav_node(gx_a, gy_a)
                travel_o = float(dist_from_r[o_node])
                travel_g = float(dist_from_r[g_node])
                travel_d = travel_g if (lbl.startswith("frontier") and math.isfinite(travel_g)) else travel_o
            else:
                o_node = int(np.clip(math.floor(ox_a / res_g), 0, G - 1)) * G + int(np.clip(math.floor(oy_a / res_g), 0, G - 1))
                travel_d = float(dist_from_r[o_node])
            if not math.isfinite(travel_d):
                travel_d = math.hypot(ox_a - robot_x, oy_a - robot_y) + (14.0 if self.topo_reachability_guard else 6.0)

            if lbl == "rescan":
                delta_D = -0.35  # Small opportunity cost for standing still
            else:
                # Exact geodesic progress toward top posterior mode (handles L-corridors & walls!)
                d_a_to_m = float(dist_from_m[o_node]) if math.isfinite(dist_from_m[o_node]) else math.hypot(mode_x - ox_a, mode_y - oy_a) + 4.0
                geod_prog = d_r_to_m - d_a_to_m
                # Blend with cluster-weighted Euclidean progress for secondary modes
                eucl_prog = float(np.sum(w_glob * (np.hypot(self.px - robot_x, self.py - robot_y) - np.hypot(self.px - ox_a, self.py - oy_a))))
                delta_D = 0.70 * geod_prog + 0.30 * eucl_prog

            # Normalize 6-angle Gaussian MI per angle & cap so EIG guides tie-breaking without causing stalls!
            eig_norm = min(1.5, float(eigs[ai]) / 3.0)
            p_reach = float(np.sum(w_glob[np.hypot(self.px - gx_a, self.py - gy_a) <= 1.15]))
            t_cost = travel_d / 0.44
            switch_pen = 0.0
            if self._prev_committed_goal is not None:
                if math.hypot(gx_a - self._prev_committed_goal[0], gy_a - self._prev_committed_goal[1]) > 1.2:
                    switch_pen = 1.0

            J_val = (
                1.25 * delta_D
                + self.eig_weight * eig_norm
                + 1.50 * fgain
                + 2.40 * p_reach
                - 0.14 * t_cost
                - 0.25 * switch_pen
            )
            if J_val > best_j:
                best_j = J_val
                best_idx = ai

        gx_b, gy_b, _, _, _, _, best_lbl = raw_actions[best_idx]
        gx_b, gy_b = project_reachable(gx_b, gy_b)
        best_eig = float(eigs[best_idx])
        self._prev_committed_goal = (gx_b, gy_b)
        self._prev_action_lbl = best_lbl
        self._last_eig_candidates = [
            {
                "x": float(gx_a),
                "y": float(gy_a),
                "eig": round(float(eigs[ai]), 3),
                "label": lbl,
                "selected": bool(ai == best_idx),
            }
            for ai, (gx_a, gy_a, _, _, _, _, lbl) in enumerate(raw_actions)
        ]

        look_x, look_y = (mode_x, mode_y) if best_lbl.startswith(("strafe", "rescan")) else (gx_b, gy_b)
        look_cw = -math.degrees(math.atan2(look_y - robot_y, look_x - robot_x))
        rel_body = wrap_deg(look_cw - yaw_cw_deg)
        raw_span = 120.0 if best_lbl == "rescan" else ((116.0 if std_pos > 1.3 else 94.0) if self.wide_gimbal_span else (110.0 if std_pos > 2.2 else 78.0))
        g_center, g_span = clamp_gimbal_window(rel_body, raw_span)

        res = ((gx_b, gy_b), g_center, g_span, best_eig)
        self._last_active_result = res
        self.last_timing_ms["eig_ms"] = (time.perf_counter() - tp0) * 1e3
        return res

    def summary(self) -> Dict[str, object]:
        # Discover spatial clusters on the uniform-area 768 global grid so fine local patches
        # (9x smaller per-point weight) never lose cluster-seeding priority to coarse points!
        w_glob = self.weights()
        eff_occ_s = (
            self._last_occ_mask | (~self._last_reach_tx_mask)
            if (self.topo_reachability_guard and self._last_occ_mask is not None and self._last_reach_tx_mask is not None)
            else self._last_occ_mask
        )
        res = spatial_posterior_clusters(
            self.px, self.py, w_glob,
            cluster_radius_m=1.15, max_clusters=6,
            occ_mask=eff_occ_s, grid_res=self._last_grid_res,
        )
        if self._refined_mode_xy is not None:
            res["mode_x"] = self._refined_mode_xy[0]
            res["mode_y"] = self._refined_mode_xy[1]
            if res["clusters"]:
                res["clusters"][0]["medoid_x"] = self._refined_mode_xy[0]
                res["clusters"][0]["medoid_y"] = self._refined_mode_xy[1]
        _, _, cw = self._combined_xy
        res["ess"] = float(1.0 / max(1e-12, float(np.sum(cw ** 2))))
        return res
