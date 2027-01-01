"""Val-12 Closed-Loop Test of Reachability-Aware POMDP Active Exploration Hyperparameters (P0..P3).

Strictly Val-12 ONLY (48 eps: 24 Std + 24 Hard). Zero dB thresholds, zero room-specific hacks.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing as mp
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, label
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from control.active_rf_lidar_tracker import clamp_gimbal_window
from control.world_model_planner_v3_omni import WorldModelV3OmniBelief
import scripts.eval_ieee_cl_benchmark as ev
from sim.gimbal_mecanum import wrap_deg
from sim.lidar_sim import LocalOccupancyMapper
from sim.procedural_rooms import generate_procedural_room, sample_diverse_episodes
from sim.propagation_sionna import Sionna3GHzEngine

VAL_12_IDS = list(range(34, 40)) + list(range(142, 148))

P_CONFIGS: Dict[str, Dict] = {
    "P0_Base": {
        "use_upgrade": False,
    },
    "P1_Reach070": {
        "use_upgrade": True,
        "reach_tol_m": 0.70,
        "max_frontiers": 3,
        "fgain_w_hi": 1.50,
        "frontier_t_cost_w": 0.14,
        "stagnant_disc": 0.0,
        "eig_w_unc": 1.00,
        "p_reach_w_unc": 2.40,
    },
    "P2_Reach_Front": {
        "use_upgrade": True,
        "reach_tol_m": 0.70,
        "max_frontiers": 3,
        "fgain_w_hi": 2.80,
        "frontier_t_cost_w": 0.05,
        "stagnant_disc": 1.20,
        "eig_w_unc": 1.00,
        "p_reach_w_unc": 2.40,
    },
    "P3_Reach_Front_EIG": {
        "use_upgrade": True,
        "reach_tol_m": 0.75,
        "max_frontiers": 3,
        "fgain_w_hi": 3.20,
        "frontier_t_cost_w": 0.04,
        "stagnant_disc": 1.50,
        "eig_w_unc": 1.40,
        "p_reach_w_unc": 1.80,
    },
}


class UpgradedPOMDPBelief(WorldModelV3OmniBelief):
    """Reachability- & uncertainty-aware POMDP active planner built on WorldModelV3OmniBelief."""

    def __init__(self, wm, wx, wy, pomdp_cfg: Dict, **kw):
        super().__init__(wm, wx, wy, **kw)
        self.pomdp_cfg = dict(pomdp_cfg)
        self._recent_rob_xy: List[Tuple[float, float]] = []

    def plan_active_waypoint_and_gimbal(
        self,
        robot_x: float,
        robot_y: float,
        yaw_cw_deg: float,
        occ_mapper: LocalOccupancyMapper,
    ) -> Tuple[Tuple[float, float], float, float, float]:
        if not self.pomdp_cfg.get("use_upgrade", False):
            return super().plan_active_waypoint_and_gimbal(robot_x, robot_y, yaw_cw_deg, occ_mapper)

        tp0 = time.perf_counter()
        self._recent_rob_xy.append((float(robot_x), float(robot_y)))
        if len(self._recent_rob_xy) > 12:
            self._recent_rob_xy = self._recent_rob_xy[-12:]
        rob_span_5s = (
            max(math.hypot(robot_x - px, robot_y - py) for px, py in self._recent_rob_xy)
            if len(self._recent_rob_xy) >= 8 else 9.9
        )

        bsum = self.summary()
        mode_x, mode_y = float(bsum["mode_x"]), float(bsum["mode_y"])
        clusters = bsum["clusters"]
        std_pos = float(bsum["std_pos_m"])
        top_prob = float(bsum.get("top_cluster_prob", 0.0))
        dist_mode = math.hypot(mode_x - robot_x, mode_y - robot_y)

        # Compute robot's exact reachable connected component on inflated 0.38m LiDAR grid (~0.15 ms)
        occ_nav = occ_mapper.occupied_mask(thresh=0.60)
        inf_c = max(1, int(math.ceil(0.38 / occ_mapper.res)))
        yy, xx = np.ogrid[-inf_c : inf_c + 1, -inf_c : inf_c + 1]
        blocked = binary_dilation(occ_nav, structure=(xx * xx + yy * yy <= inf_c * inf_c))
        blocked[0, :] = blocked[-1, :] = blocked[:, 0] = blocked[:, -1] = True

        rs_ix, rs_iy = occ_mapper.world_to_grid(robot_x, robot_y)
        blocked_r = blocked.copy()
        blocked_r[rs_ix, rs_iy] = False
        comp_lbl, _ = label(~blocked_r)
        r_cid = int(comp_lbl[rs_ix, rs_iy])
        reach_mask = (comp_lbl == r_cid) if r_cid > 0 else (~blocked_r)
        reach_pts = np.argwhere(reach_mask)

        reach_tol_m = float(self.pomdp_cfg["reach_tol_m"])
        res_m = float(occ_mapper.res)

        def snap_if_reachable(px: float, py: float) -> Tuple[bool, Tuple[float, float], float]:
            if len(reach_pts) == 0:
                return True, (px, py), 0.0
            gx_i, gy_i = occ_mapper.world_to_grid(px, py)
            if reach_mask[gx_i, gy_i]:
                return True, (px, py), 0.0
            d2 = (reach_pts[:, 0] - gx_i) ** 2 + (reach_pts[:, 1] - gy_i) ** 2
            bi = int(np.argmin(d2))
            d_m = math.sqrt(float(d2[bi])) * res_m
            sx, sy = occ_mapper.grid_to_world(int(reach_pts[bi, 0]), int(reach_pts[bi, 1]))
            return (d_m <= reach_tol_m), (sx, sy), d_m

        mode_ok, mode_snapped, _ = snap_if_reachable(mode_x, mode_y)

        if (not self.use_active_planner) or (not clusters) or (self.prop_graphs is None) or (
            mode_ok and (
                (dist_mode < 2.2 and (top_prob >= 0.35 or std_pos < 1.8))
                or (top_prob >= 0.45 and std_pos < 1.8)
            )
        ):
            dx_m, dy_m = mode_x - robot_x, mode_y - robot_y
            look_cw = -math.degrees(math.atan2(dy_m, dx_m))
            rel_body = wrap_deg(look_cw - yaw_cw_deg)
            g_center, g_span = clamp_gimbal_window(rel_body, 110.0 if std_pos > 2.0 else 72.0)
            goal_out = mode_snapped if mode_ok else (mode_x, mode_y)
            self._prev_committed_goal = goal_out
            self._prev_action_lbl = "direct_mode"
            self.last_timing_ms["eig_ms"] = (time.perf_counter() - tp0) * 1e3
            return goal_out, g_center, g_span, 0.0

        # Throttle full EIG to ~1.1 Hz EXCEPT if previous goal became unreachable or robot stalled!
        self._plan_tick += 1
        if (self._plan_tick % 2 == 0) and (self._last_active_result is not None) and (rob_span_5s >= 0.55):
            prev_g, _, _, prev_eig = self._last_active_result
            prev_ok, prev_snap, _ = snap_if_reachable(prev_g[0], prev_g[1])
            if prev_ok:
                look_cw = -math.degrees(math.atan2(mode_y - robot_y, mode_x - robot_x))
                rel_body = wrap_deg(look_cw - yaw_cw_deg)
                g_center, g_span = clamp_gimbal_window(rel_body, 110.0 if std_pos > 2.0 else 75.0)
                self.last_timing_ms["eig_ms"] = (time.perf_counter() - tp0) * 1e3
                return prev_snap, g_center, g_span, prev_eig

        w_glob = self.weights()
        G = 64
        res_g = self.wm.extent_m / G
        _, go = self.prop_graphs

        r_node = int(np.clip(math.floor(robot_x / res_g), 0, G - 1)) * G + int(np.clip(math.floor(robot_y / res_g), 0, G - 1))
        m_node = int(np.clip(math.floor(mode_x / res_g), 0, G - 1)) * G + int(np.clip(math.floor(mode_y / res_g), 0, G - 1))
        d_pair = dijkstra(go, directed=False, indices=np.array([r_node, m_node], dtype=np.int32), return_predecessors=False)
        dist_from_r = d_pair[0]
        dist_from_m = d_pair[1]
        d_r_to_m = float(dist_from_m[r_node]) if math.isfinite(dist_from_m[r_node]) else math.hypot(mode_x - robot_x, mode_y - robot_y) + 4.0

        def is_safe_pt(px: float, py: float) -> bool:
            if not (0.45 < px < self.width_x - 0.45 and 0.45 < py < self.height_y - 0.45):
                return False
            ix, iy = occ_mapper.world_to_grid(px, py)
            return bool(reach_mask[ix, iy])

        def make_scan_angs(ax: float, ay: float, target_x: float, target_y: float, span_deg: float) -> np.ndarray:
            look = -math.degrees(math.atan2(target_y - ay, target_x - ax))
            return np.array([wrap_deg(look + off) for off in np.linspace(-span_deg, span_deg, 6)], dtype=np.float32)

        raw_actions: List[Tuple[float, float, float, float, np.ndarray, float, str]] = []

        # 1. Extract reachable frontiers FIRST so disconnected clusters never starve exploration!
        frontiers = self._extract_frontier_viewpoints(
            occ_mapper, self.px, self.py, w_glob, (robot_x, robot_y),
            max_frontiers=int(self.pomdp_cfg["max_frontiers"]),
        )
        reach_frontiers = []
        for fx, fy, fgain in frontiers:
            f_ok, f_snap, _ = snap_if_reachable(fx, fy)
            if f_ok:
                reach_frontiers.append((f_snap[0], f_snap[1], fgain))

        # 2. Candidate cluster approaches (ONLY if reachable within reach_tol_m, or if no frontiers exist!)
        for ci in range(min(2, len(clusters))):
            cx, cy = float(clusters[ci]["medoid_x"]), float(clusters[ci]["medoid_y"])
            c_ok, c_snap, _ = snap_if_reachable(cx, cy)
            if (not c_ok) and len(reach_frontiers) > 0:
                continue  # Disconnected behind unexplored wall -> explore frontiers instead of deadlocking!
            gx_c, gy_c = c_snap if c_ok else (cx, cy)
            d_c = math.hypot(gx_c - robot_x, gy_c - robot_y)
            frac = min(1.0, 2.2 / max(0.3, d_c))
            ox, oy = robot_x + frac * (gx_c - robot_x), robot_y + frac * (gy_c - robot_y)
            if not is_safe_pt(ox, oy):
                ox, oy = gx_c, gy_c
            raw_actions.append((gx_c, gy_c, ox, oy, make_scan_angs(ox, oy, cx, cy, 85.0), 0.0, f"cluster_{ci}"))

        for fi, (fx, fy, fgain) in enumerate(reach_frontiers):
            raw_actions.append((fx, fy, fx, fy, make_scan_angs(fx, fy, mode_x, mode_y, 105.0), fgain, f"frontier_{fi}"))

        # 3. Lateral Mecanum parallax actions (strictly inside reach_mask)
        bear_rad = math.atan2(mode_y - robot_y, mode_x - robot_x)
        for sign, lbl in ((+1.0, "strafe_L"), (-1.0, "strafe_R")):
            ang_p = bear_rad + sign * 0.5 * math.pi
            sx, sy = robot_x + 1.0 * math.cos(ang_p), robot_y + 1.0 * math.sin(ang_p)
            if is_safe_pt(sx, sy):
                raw_actions.append((sx, sy, sx, sy, make_scan_angs(sx, sy, mode_x, mode_y, 95.0), 0.0, lbl))

        raw_actions.append((
            robot_x, robot_y, robot_x, robot_y,
            make_scan_angs(robot_x, robot_y, mode_x, mode_y, 125.0), 0.0, "rescan",
        ))
        raw_actions = raw_actions[:8]

        eig_inputs = [(a[2], a[3], a[4]) for a in raw_actions]
        eigs = self._compute_fast_location_eig_1batch(eig_inputs, clusters, w_glob)

        high_unc = (std_pos > 2.3 and top_prob < 0.28)
        stagnant = (rob_span_5s < 0.70 and high_unc)
        fgain_w = float(self.pomdp_cfg["fgain_w_hi"]) if high_unc else 1.50
        eig_w = float(self.pomdp_cfg["eig_w_unc"]) if high_unc else self.eig_weight
        p_reach_w = float(self.pomdp_cfg["p_reach_w_unc"]) if high_unc else 2.40
        stag_disc = float(self.pomdp_cfg["stagnant_disc"])

        best_j = -1e18
        best_idx = 0
        for ai, (gx_a, gy_a, ox_a, oy_a, _, fgain, lbl) in enumerate(raw_actions):
            if lbl == "rescan" and (self._prev_action_lbl == "rescan" or stagnant):
                continue
            o_node = int(np.clip(math.floor(ox_a / res_g), 0, G - 1)) * G + int(np.clip(math.floor(oy_a / res_g), 0, G - 1))
            travel_d = float(dist_from_r[o_node])
            if not math.isfinite(travel_d):
                travel_d = math.hypot(ox_a - robot_x, oy_a - robot_y) + 6.0

            if lbl == "rescan":
                delta_D = -0.35
            else:
                d_a_to_m = float(dist_from_m[o_node]) if math.isfinite(dist_from_m[o_node]) else math.hypot(mode_x - ox_a, mode_y - oy_a) + 4.0
                geod_prog = d_r_to_m - d_a_to_m
                eucl_prog = float(np.sum(w_glob * (np.hypot(self.px - robot_x, self.py - robot_y) - np.hypot(self.px - ox_a, self.py - oy_a))))
                delta_D = 0.70 * geod_prog + 0.30 * eucl_prog

            eig_norm = min(1.5, float(eigs[ai]) / 3.0)
            p_reach = float(np.sum(w_glob[np.hypot(self.px - gx_a, self.py - gy_a) <= 1.15]))
            t_cost = travel_d / 0.44
            t_cost_w = float(self.pomdp_cfg["frontier_t_cost_w"]) if (lbl.startswith("frontier") and high_unc) else 0.14
            switch_pen = 0.0
            if self._prev_committed_goal is not None and not stagnant:
                if math.hypot(gx_a - self._prev_committed_goal[0], gy_a - self._prev_committed_goal[1]) > 1.2:
                    switch_pen = 1.0

            # Discount staying on an already-visited low-confidence cluster when posterior is globally uncertain!
            revisit_pen = 0.0
            if lbl.startswith("cluster") and high_unc and math.hypot(gx_a - robot_x, gy_a - robot_y) < 1.35:
                revisit_pen = stag_disc
            elif stagnant and lbl.startswith("cluster") and math.hypot(gx_a - robot_x, gy_a - robot_y) < 2.2:
                revisit_pen = stag_disc

            J_val = (
                1.25 * delta_D
                + eig_w * eig_norm
                + fgain_w * fgain
                + p_reach_w * p_reach
                - t_cost_w * t_cost
                - 0.25 * switch_pen
                - revisit_pen
            )
            if J_val > best_j:
                best_j = J_val
                best_idx = ai

        gx_b, gy_b, _, _, _, _, best_lbl = raw_actions[best_idx]
        best_eig = float(eigs[best_idx])
        self._prev_committed_goal = (gx_b, gy_b)
        self._prev_action_lbl = best_lbl

        look_x, look_y = (mode_x, mode_y) if best_lbl.startswith(("strafe", "rescan")) else (gx_b, gy_b)
        look_cw = -math.degrees(math.atan2(look_y - robot_y, look_x - robot_x))
        rel_body = wrap_deg(look_cw - yaw_cw_deg)
        raw_span = 120.0 if best_lbl == "rescan" else (110.0 if std_pos > 2.2 else 78.0)
        g_center, g_span = clamp_gimbal_window(rel_body, raw_span)

        res = ((gx_b, gy_b), g_center, g_span, best_eig)
        self._last_active_result = res
        self.last_timing_ms["eig_ms"] = (time.perf_counter() - tp0) * 1e3
        return res


def _worker(rid: int) -> Tuple[int, List[Dict]]:
    spec = generate_procedural_room(rid)
    is_hard = rid >= 100
    eps = sample_diverse_episodes(
        spec, n_episodes=4, seed=500_000 + rid * 31,
        min_sep_m=5.5 if is_hard else 4.5,
        min_geodesic_m=8.5 if is_hard else 5.5,
        prefer_deep_nlos=True,
    )
    p0_shifts = [float(np.random.default_rng(700_000 + rid * 19).uniform(-16.0, 16.0)) for _ in range(4)]
    eng = Sionna3GHzEngine(
        spec, ev.CACHE_DIR, tx_pose=tuple(eps[0]["tx_pose"]), tx_pattern="iso",
        frequency_hz=3.0e9, max_depth=3, samples_per_src=150_000,
    )

    out: List[Dict] = []
    for ep in eps:
        ei = int(ep["ep_idx"])
        gf, gr = ev.compute_tx_geodesic_field(spec, ep["tx_pose"][0], ep["tx_pose"][1])
        seed = int(zlib.crc32(f"R{rid:03d}::{ei}".encode("utf-8")) & 0xFFFFF)
        for cname, cfg in P_CONFIGS.items():
            orig_cls = ev.WorldModelV3OmniBelief
            ev.WorldModelV3OmniBelief = lambda wm, wx, wy, _c=cfg, **kw: UpgradedPOMDPBelief(wm, wx, wy, _c, **kw)
            r = ev.run_single_episode(
                "V3_Omni", eng, spec, gf, gr, tuple(ep["robot_start"]), tuple(ep["tx_pose"]),
                p0_shifts[ei], 3.0e9,
                {"suite": "val12_pomdp", "cluster_id": f"R{rid:03d}", "archetype": "hard" if is_hard else "std",
                 "ep_idx": ei, "difficulty": "hard" if is_hard else "std", "n_walls_los": ep["n_walls_crossed"]},
                seed=seed,
            )
            ev.WorldModelV3OmniBelief = orig_cls
            r["method"] = cname
            out.append(r)
    return rid, out


def main() -> None:
    t0 = time.perf_counter()
    print(f"[VAL-12 POMDP UPGRADE] {list(P_CONFIGS.keys())} x 48 eps...", flush=True)
    all_r: List[Dict] = []
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_worker, rid): rid for rid in VAL_12_IDS}
        for i, fut in enumerate(as_completed(futs), 1):
            rid, rs = fut.result()
            all_r.extend(rs)
            if i % 4 == 0 or i == 12:
                print(f"  [{i:2d}/12] elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    ev.print_suite_summary(all_r, "VAL-12 POMDP CLOSED-LOOP ALL (48 eps)")
    ev.print_suite_summary([r for r in all_r if r["difficulty"] == "std"], "VAL-12 POMDP CLOSED-LOOP STD (24 eps)")
    ev.print_suite_summary([r for r in all_r if r["difficulty"] == "hard"], "VAL-12 POMDP CLOSED-LOOP HARD (24 eps)")
    out_p = ev.RESULTS_DIR / "val12_pomdp_upgrade.json"
    out_p.write_text(json.dumps(all_r), encoding="utf-8")
    print(f"[SAVED] {out_p} (total={time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
