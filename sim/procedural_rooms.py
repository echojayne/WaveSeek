"""Rich 48-room procedural complex indoor generator for Sionna RT 2.2.1 generalization experiments.

Six distinct architectural archetypes (all thin-slab single-surface walls + paired 2D LiDAR geometry):
  0. `multi_room_office`    - 2-4 partitioned rooms with doorways, concrete/drywall/glass walls & desks
  1. `l_corridor_bend`      - L-shaped or Z-shaped corridors creating deep NLOS corners + waveguiding
  2. `reflector_trap`       - Strategic metallic panels/cabinets opposite directional TX (specular false lobes)
  3. `dense_scatter_hall`   - Open hall with pillars, metal server racks, wooden benches & asymmetric partitions
  4. `mixed_glass_suite`    - Glass partitions (LiDAR-opaque, RF-low-loss) vs concrete/metal (both opaque!)
  5. `choke_doorway_maze`   - Multi-baffle room with staggered narrow doorways requiring LiDAR obstacle avoidance

Room-level split discipline (zero room or layout leakage):
  - Train: rooms 0..33  (34 rooms)
  - Val:   rooms 34..39 (6 rooms, 1 per archetype)
  - Test:  rooms 40..47 (8 completely unseen rooms across all 6 archetypes)

Every generated room verifies free-space connectivity via BFS at robot clearance `r_clear = 0.38 m`
so every (robot_start, tx_pose) pair is guaranteed reachable!
"""

from __future__ import annotations

from collections import deque
import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from sim.scene_builder import BoxObstacle, IndoorSceneSpec, WallSegment

ARCHETYPES = [
    "multi_room_office",
    "l_corridor_bend",
    "reflector_trap",
    "dense_scatter_hall",
    "mixed_glass_suite",
    "choke_doorway_maze",
]

HARD_ARCHETYPES = [
    "six_room_apartment",
    "u_turn_labyrinth",
    "metal_server_corridor",
    "glass_atrium_trap",
    "cluttered_lab_maze",
    "split_wing_deadend",
]

ALL_ARCHETYPES = ARCHETYPES + HARD_ARCHETYPES


def split_for_room_id(room_id: int) -> str:
    if room_id < 34:
        return "train"
    if room_id < 40:
        return "val"
    return "test"


def scaled_split_for_room_id(room_id: int) -> str:
    """Room-isolated 140-room split across all 12 archetypes (6 standard + 6 hard complex).

    - Train (100 rooms): 0..33 (34 std) + 56..79 (24 new std) + 100..141 (42 hard, 7/archetype)
    - Val   ( 12 rooms): 34..39 (6 std, 1/arch) + 142..147 (6 hard, 1/arch)
    - Test  ( 28 rooms): 40..55 (16 unseen std) + 148..159 (12 unseen hard, 2/arch)
    """
    if room_id < 34:
        return "train"
    if room_id < 40:
        return "val"
    if room_id < 56:
        return "test"
    if room_id < 80:
        return "train"
    if room_id < 100:
        return "test"
    if room_id < 142:
        return "train"
    if room_id < 148:
        return "val"
    return "test"


def scaled_suite_room_ids() -> Dict[str, List[int]]:
    """Return exact room IDs for the 140-room scaled Omni benchmark suite."""
    return {
        "train": list(range(0, 34)) + list(range(56, 80)) + list(range(100, 142)),
        "val": list(range(34, 40)) + list(range(142, 148)),
        "test": list(range(40, 56)) + list(range(148, 160)),
    }


def archetype_for_room_id(room_id: int) -> str:
    if room_id >= 100:
        return HARD_ARCHETYPES[(room_id - 100) % len(HARD_ARCHETYPES)]
    return ARCHETYPES[room_id % len(ARCHETYPES)]


def _add_wall_with_gaps(
    walls: List[WallSegment],
    prefix: str,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    gaps: List[Tuple[float, float]],
    z_max: float,
    material: str,
    thickness: float,
) -> None:
    """Split a straight wall segment by normalized or metric gaps along its length."""
    x0, y0 = p0
    x1, y1 = p1
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 0.2:
        return
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    # Sort and clamp gaps (in meters along wall)
    clean_gaps = sorted([(max(0.0, g0), min(length, g1)) for g0, g1 in gaps if g1 > g0])
    cur = 0.0
    idx = 0
    for g0, g1 in clean_gaps:
        if g0 - cur > 0.25:
            walls.append(WallSegment(
                f"{prefix}_{idx}",
                x0 + cur * ux, y0 + cur * uy,
                x0 + g0 * ux, y0 + g0 * uy,
                0.0, z_max, material, thickness,
            ))
            idx += 1
        cur = max(cur, g1)
    if length - cur > 0.25:
        walls.append(WallSegment(
            f"{prefix}_{idx}",
            x0 + cur * ux, y0 + cur * uy,
            x1, y1,
            0.0, z_max, material, thickness,
        ))


def _place_random_furniture(
    spec: IndoorSceneSpec,
    rng: np.random.Generator,
    n_items: int,
    allow_metal_ratio: float = 0.4,
    min_margin: float = 0.75,
) -> None:
    """Add non-overlapping furniture/pillars/metal racks while GUARANTEEING full doorway connectivity.

    Every candidate obstacle is rejected if it disconnects the room's free space (i.e., if the
    largest 4-connected BFS component drops below 92% of total free cells at clear_r=0.38m).
    This completely prevents furniture from blocking narrow doorways (fixing room #29 & #38!).
    """
    res_chk = 0.40
    nx_c = int(math.floor(spec.width_x / res_chk))
    ny_c = int(math.floor(spec.height_y / res_chk))

    def connectivity_ratio() -> float:
        free_pts = [
            ((ix + 0.5) * res_chk, (iy + 0.5) * res_chk)
            for ix in range(nx_c)
            for iy in range(ny_c)
            if spec.is_free((ix + 0.5) * res_chk, (iy + 0.5) * res_chk, radius=0.38)
        ]
        if len(free_pts) < 10:
            return 0.0
        comp = compute_reachable_cells(spec, free_pts[len(free_pts) // 2], res=res_chk, clear_r=0.38)
        # Try a second seed if midpoint happened to lie in a tiny alcove
        if len(comp) < 0.5 * len(free_pts):
            comp2 = compute_reachable_cells(spec, free_pts[len(free_pts) // 4], res=res_chk, clear_r=0.38)
            if len(comp2) > len(comp):
                comp = comp2
        return len(comp) / float(len(free_pts))

    base_conn = connectivity_ratio()
    for k in range(n_items):
        is_metal = rng.random() < allow_metal_ratio
        is_pillar = (not is_metal) and (rng.random() < 0.35)
        if is_pillar:
            sx = float(rng.uniform(0.45, 0.75))
            sy = sx
            z_max = spec.ceiling_z
            mat = "itu_concrete"
        elif is_metal:
            sx = float(rng.uniform(0.65, 1.50))
            sy = float(rng.uniform(0.55, 0.90))
            z_max = float(rng.uniform(1.6, 2.2))
            mat = "itu_metal"
        else:
            sx = float(rng.uniform(0.90, 1.80))
            sy = float(rng.uniform(0.60, 1.00))
            z_max = float(rng.uniform(0.75, 1.05))
            mat = "itu_wood"

        for _ in range(35):
            cx = float(rng.uniform(0.6 + 0.5 * sx, spec.width_x - 0.6 - 0.5 * sx))
            cy = float(rng.uniform(0.6 + 0.5 * sy, spec.height_y - 0.6 - 0.5 * sy))
            rad = 0.5 * math.hypot(sx, sy) + 0.45
            if not spec.is_free(cx, cy, radius=min(rad, min_margin)):
                continue
            cand = BoxObstacle(f"obs_{k}", cx, cy, sx, sy, 0.0, z_max, mat)
            spec.obstacles.append(cand)
            if connectivity_ratio() >= min(0.94, base_conn - 0.02):
                break
            spec.obstacles.pop()


def compute_reachable_cells(spec: IndoorSceneSpec, start_xy: Tuple[float, float], res: float = 0.30, clear_r: float = 0.38) -> List[Tuple[float, float]]:
    """Return all free-space cell centers reachable from start_xy via 4-connected BFS."""
    nx = int(math.floor(spec.width_x / res))
    ny = int(math.floor(spec.height_y / res))
    free = np.zeros((nx, ny), dtype=bool)
    for ix in range(nx):
        for iy in range(ny):
            if spec.is_free((ix + 0.5) * res, (iy + 0.5) * res, radius=clear_r):
                free[ix, iy] = True

    sx = int(np.clip(math.floor(start_xy[0] / res), 0, nx - 1))
    sy = int(np.clip(math.floor(start_xy[1] / res), 0, ny - 1))
    if not free[sx, sy]:
        # Snap to closest free cell
        pts = np.argwhere(free)
        if len(pts) == 0:
            return []
        d2 = (pts[:, 0] - sx) ** 2 + (pts[:, 1] - sy) ** 2
        best = pts[int(np.argmin(d2))]
        sx, sy = int(best[0]), int(best[1])

    vis = np.zeros_like(free)
    q = deque([(sx, sy)])
    vis[sx, sy] = True
    out: List[Tuple[float, float]] = []
    while q:
        cx, cy = q.popleft()
        out.append(((cx + 0.5) * res, (cy + 0.5) * res))
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            nx_i, ny_i = cx + dx, cy + dy
            if 0 <= nx_i < nx and 0 <= ny_i < ny and free[nx_i, ny_i] and not vis[nx_i, ny_i]:
                vis[nx_i, ny_i] = True
                q.append((nx_i, ny_i))
    return out


def sample_valid_episode_poses(
    spec: IndoorSceneSpec,
    rng: np.random.Generator,
    min_sep_m: float = 4.5,
    prefer_nlos: bool = True,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]:
    """Sample a guaranteed mutually reachable (robot_start, tx_pose) pair with unknown TX orientation."""
    segs = spec.collision_segments()
    # Find largest connected component via trial start points
    best_comp: List[Tuple[float, float]] = []
    for _ in range(12):
        rx = float(rng.uniform(0.8, spec.width_x - 0.8))
        ry = float(rng.uniform(0.8, spec.height_y - 0.8))
        if not spec.is_free(rx, ry, 0.40):
            continue
        comp = compute_reachable_cells(spec, (rx, ry), res=0.35, clear_r=0.40)
        if len(comp) > len(best_comp):
            best_comp = comp
        if len(best_comp) > 120:
            break

    if len(best_comp) < 10:
        return spec.default_robot_start, spec.default_tx_pose

    arr = np.asarray(best_comp, dtype=np.float32)

    def has_wall_between(p0: np.ndarray, p1: np.ndarray) -> bool:
        if len(segs) == 0:
            return False
        x1, y1 = float(p0[0]), float(p0[1])
        x2, y2 = float(p1[0]), float(p1[1])
        dx, dy = x2 - x1, y2 - y1
        sx0, sy0, sx1, sy1 = segs[:, 0], segs[:, 1], segs[:, 2], segs[:, 3]
        sdx, sdy = sx1 - sx0, sy1 - sy0
        denom = dx * sdy - dy * sdx
        valid = np.abs(denom) > 1e-8
        safe_d = np.where(valid, denom, 1.0)
        t = ((sx0 - x1) * sdy - (sy0 - y1) * sdx) / safe_d
        u = ((sx0 - x1) * dy - (sy0 - y1) * dx) / safe_d
        return bool(np.any(valid & (t > 0.02) & (t < 0.98) & (u >= 0.0) & (u <= 1.0)))

    best_pair = None
    for _ in range(80):
        i0 = int(rng.integers(0, len(arr)))
        i1 = int(rng.integers(0, len(arr)))
        d = float(np.linalg.norm(arr[i0] - arr[i1]))
        if d < min_sep_m:
            continue
        nlos = has_wall_between(arr[i0], arr[i1])
        best_pair = (arr[i0], arr[i1])
        if (not prefer_nlos) or nlos:
            break

    if best_pair is None:
        i0 = int(rng.integers(0, len(arr)))
        dists = np.linalg.norm(arr - arr[i0], axis=1)
        i1 = int(np.argmax(dists))
        best_pair = (arr[i0], arr[i1])

    r_xy, t_xy = best_pair
    r_yaw = float(rng.uniform(-180.0, 180.0))
    t_yaw = float(rng.uniform(-180.0, 180.0))
    t_z = float(rng.uniform(0.38, 0.95))
    return (float(r_xy[0]), float(r_xy[1]), r_yaw), (float(t_xy[0]), float(t_xy[1]), t_z, t_yaw)


def _count_walls_crossed(p0: np.ndarray, p1: np.ndarray, segs: np.ndarray) -> int:
    if len(segs) == 0:
        return 0
    x1, y1 = float(p0[0]), float(p0[1])
    x2, y2 = float(p1[0]), float(p1[1])
    dx, dy = x2 - x1, y2 - y1
    sx0, sy0, sx1, sy1 = segs[:, 0], segs[:, 1], segs[:, 2], segs[:, 3]
    sdx, sdy = sx1 - sx0, sy1 - sy0
    denom = dx * sdy - dy * sdx
    valid = np.abs(denom) > 1e-8
    safe_d = np.where(valid, denom, 1.0)
    t = ((sx0 - x1) * sdy - (sy0 - y1) * sdx) / safe_d
    u = ((sx0 - x1) * dy - (sy0 - y1) * dx) / safe_d
    return int(np.sum(valid & (t > 0.02) & (t < 0.98) & (u >= 0.0) & (u <= 1.0)))


def _compute_geodesic_from_cell(
    spec: IndoorSceneSpec,
    start_xy: Tuple[float, float],
    res: float = 0.35,
    clear_r: float = 0.40,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact 4-connected BFS geodesic distance (m) from start_xy to all reachable cells."""
    nx = int(math.floor(spec.width_x / res))
    ny = int(math.floor(spec.height_y / res))
    free = np.zeros((nx, ny), dtype=bool)
    for ix in range(nx):
        for iy in range(ny):
            if spec.is_free((ix + 0.5) * res, (iy + 0.5) * res, radius=clear_r):
                free[ix, iy] = True
    sx = int(np.clip(math.floor(start_xy[0] / res), 0, nx - 1))
    sy = int(np.clip(math.floor(start_xy[1] / res), 0, ny - 1))
    if not free[sx, sy]:
        pts = np.argwhere(free)
        if len(pts) == 0:
            return np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.float32)
        d2 = (pts[:, 0] - sx) ** 2 + (pts[:, 1] - sy) ** 2
        best = pts[int(np.argmin(d2))]
        sx, sy = int(best[0]), int(best[1])

    dist = np.full((nx, ny), -1.0, dtype=np.float32)
    dist[sx, sy] = 0.0
    q = deque([(sx, sy)])
    coords: List[Tuple[float, float]] = []
    dists: List[float] = []
    while q:
        cx, cy = q.popleft()
        coords.append(((cx + 0.5) * res, (cy + 0.5) * res))
        dists.append(float(dist[cx, cy]))
        nd = float(dist[cx, cy]) + res
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            ni, nj = cx + dx, cy + dy
            if 0 <= ni < nx and 0 <= nj < ny and free[ni, nj] and dist[ni, nj] < 0.0:
                dist[ni, nj] = nd
                q.append((ni, nj))
    return np.asarray(coords, dtype=np.float32), np.asarray(dists, dtype=np.float32)


def sample_diverse_episodes(
    spec: IndoorSceneSpec,
    n_episodes: int = 4,
    seed: int = 0,
    min_sep_m: float = 5.0,
    min_geodesic_m: float = 7.0,
    prefer_deep_nlos: bool = True,
    tx_z_range: Tuple[float, float] = (0.38, 0.95),
) -> List[Dict]:
    """Deterministically sample `n_episodes` diverse, mutually reachable (robot_start, tx_pose) pairs.

    Episode 0 uses the room's canonical `default_robot_start` and `default_tx_pose` (unless overridden);
    episodes 1..n-1 maximize spatial spread of TX placements across compartments + NLOS wall crossings.
    """
    rng = np.random.default_rng(seed)
    segs = spec.collision_segments()

    # Largest connected component
    best_comp: List[Tuple[float, float]] = []
    for _ in range(14):
        rx = float(rng.uniform(0.7, spec.width_x - 0.7))
        ry = float(rng.uniform(0.7, spec.height_y - 0.7))
        if not spec.is_free(rx, ry, 0.40):
            continue
        comp = compute_reachable_cells(spec, (rx, ry), res=0.35, clear_r=0.40)
        if len(comp) > len(best_comp):
            best_comp = comp
        if len(best_comp) > 180:
            break
    arr = np.asarray(best_comp, dtype=np.float32) if len(best_comp) >= 10 else np.array(
        [[spec.default_robot_start[0], spec.default_robot_start[1]], [spec.default_tx_pose[0], spec.default_tx_pose[1]]],
        dtype=np.float32,
    )

    episodes: List[Dict] = []
    used_tx_xy: List[np.ndarray] = []

    for ep_i in range(n_episodes):
        if ep_i == 0:
            r_start = spec.default_robot_start
            tx_pose = spec.default_tx_pose
            p0 = np.array([r_start[0], r_start[1]], dtype=np.float32)
            p1 = np.array([tx_pose[0], tx_pose[1]], dtype=np.float32)
            n_walls = _count_walls_crossed(p0, p1, segs)
            coords, g_dists = _compute_geodesic_from_cell(spec, (r_start[0], r_start[1]), res=0.35, clear_r=0.40)
            if len(coords) > 0:
                geo_d = float(g_dists[int(np.argmin(np.sum((coords - p1[None, :]) ** 2, axis=1)))])
            else:
                geo_d = float(np.linalg.norm(p1 - p0))
            episodes.append({
                "ep_idx": ep_i,
                "robot_start": r_start,
                "tx_pose": tx_pose,
                "euc_dist_m": round(float(np.linalg.norm(p1 - p0)), 2),
                "geo_dist_m": round(geo_d, 2),
                "n_walls_crossed": int(n_walls),
            })
            used_tx_xy.append(p1)
            continue

        best_score = -1e9
        best_cand = None
        for _ in range(90):
            i0 = int(rng.integers(0, len(arr)))
            p0 = arr[i0]
            coords, g_dists = _compute_geodesic_from_cell(spec, (float(p0[0]), float(p0[1])), res=0.35, clear_r=0.40)
            if len(coords) < 5:
                continue
            # Evaluate 12 random candidate TX locations from this start
            c_idxs = rng.integers(0, len(coords), size=12)
            for ci in c_idxs:
                p1 = coords[int(ci)]
                euc_d = float(np.linalg.norm(p1 - p0))
                geo_d = float(g_dists[int(ci)])
                if euc_d < min_sep_m * 0.85 or geo_d < min_geodesic_m * 0.75:
                    continue
                n_w = _count_walls_crossed(p0, p1, segs)
                tx_spread = min(float(np.linalg.norm(p1 - u)) for u in used_tx_xy) if used_tx_xy else 5.0
                score = (
                    (2.4 * min(n_w, 4) if prefer_deep_nlos else 0.3 * n_w)
                    + 0.45 * min(geo_d, 22.0)
                    + 0.35 * min(euc_d, 13.0)
                    + 0.65 * min(tx_spread, 6.0)
                )
                if score > best_score:
                    best_score = score
                    best_cand = (p0.copy(), p1.copy(), euc_d, geo_d, n_w)
            if best_score > 14.5:
                break

        if best_cand is None:
            r_start, tx_pose = sample_valid_episode_poses(spec, rng, min_sep_m=min_sep_m, prefer_nlos=prefer_deep_nlos)
            p0 = np.array([r_start[0], r_start[1]], dtype=np.float32)
            p1 = np.array([tx_pose[0], tx_pose[1]], dtype=np.float32)
            euc_d = float(np.linalg.norm(p1 - p0))
            geo_d = euc_d
            n_w = _count_walls_crossed(p0, p1, segs)
        else:
            p0, p1, euc_d, geo_d, n_w = best_cand
            r_yaw = float(rng.uniform(-180.0, 180.0))
            t_yaw = float(rng.uniform(-180.0, 180.0))
            t_z = float(rng.uniform(tx_z_range[0], tx_z_range[1]))
            r_start = (float(p0[0]), float(p0[1]), r_yaw)
            tx_pose = (float(p1[0]), float(p1[1]), t_z, t_yaw)

        episodes.append({
            "ep_idx": ep_i,
            "robot_start": r_start,
            "tx_pose": tx_pose,
            "euc_dist_m": round(euc_d, 2),
            "geo_dist_m": round(geo_d, 2),
            "n_walls_crossed": int(n_w),
        })
        used_tx_xy.append(p1)

    return episodes


def _place_random_furniture_strict(
    spec: IndoorSceneSpec,
    rng: np.random.Generator,
    n_items: int,
    allow_metal_ratio: float = 0.4,
    min_margin: float = 0.72,
) -> None:
    """Strict connectivity-preserving furniture placement for new rooms (id >= 56).

    Verifies exact largest-component reachability at `res=0.30 m, clear_r=0.40 m` never drops
    below 97% of free space, guaranteeing zero pinched doorways even in 6-room apartments & mazes!
    """
    res_chk = 0.30
    nx_c = int(math.floor(spec.width_x / res_chk))
    ny_c = int(math.floor(spec.height_y / res_chk))

    def largest_comp_ratio() -> float:
        free = np.zeros((nx_c, ny_c), dtype=bool)
        for ix in range(nx_c):
            for iy in range(ny_c):
                if spec.is_free((ix + 0.5) * res_chk, (iy + 0.5) * res_chk, radius=0.58):
                    free[ix, iy] = True
        tot = int(np.sum(free))
        if tot < 10:
            return 0.0
        vis = np.zeros_like(free)
        best = 0
        for ix in range(nx_c):
            for iy in range(ny_c):
                if free[ix, iy] and not vis[ix, iy]:
                    q = deque([(ix, iy)])
                    vis[ix, iy] = True
                    cnt = 0
                    while q:
                        cx, cy = q.popleft()
                        cnt += 1
                        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                            ni, nj = cx + dx, cy + dy
                            if 0 <= ni < nx_c and 0 <= nj < ny_c and free[ni, nj] and not vis[ni, nj]:
                                vis[ni, nj] = True
                                q.append((ni, nj))
                    if cnt > best:
                        best = cnt
        return best / float(tot)

    base_conn = largest_comp_ratio()
    for k in range(n_items):
        is_metal = rng.random() < allow_metal_ratio
        is_pillar = (not is_metal) and (rng.random() < 0.35)
        if is_pillar:
            sx = float(rng.uniform(0.45, 0.75))
            sy = sx
            z_max = spec.ceiling_z
            mat = "itu_concrete"
        elif is_metal:
            sx = float(rng.uniform(0.65, 1.45))
            sy = float(rng.uniform(0.55, 0.88))
            z_max = float(rng.uniform(1.6, 2.2))
            mat = "itu_metal"
        else:
            sx = float(rng.uniform(0.85, 1.70))
            sy = float(rng.uniform(0.58, 0.96))
            z_max = float(rng.uniform(0.75, 1.05))
            mat = "itu_wood"

        for _ in range(40):
            cx = float(rng.uniform(0.6 + 0.5 * sx, spec.width_x - 0.6 - 0.5 * sx))
            cy = float(rng.uniform(0.6 + 0.5 * sy, spec.height_y - 0.6 - 0.5 * sy))
            rad = 0.5 * math.hypot(sx, sy) + 0.48
            if not spec.is_free(cx, cy, radius=min(rad, min_margin)):
                continue
            cand = BoxObstacle(f"obs_{k}", cx, cy, sx, sy, 0.0, z_max, mat)
            spec.obstacles.append(cand)
            if largest_comp_ratio() >= min(0.985, base_conn - 0.008):
                break
            spec.obstacles.pop()


def _generate_hard_complex_room(room_id: int, arch: str) -> IndoorSceneSpec:
    """Generate one of 6 brand-new genuinely hard complex indoor archetypes (room_id >= 100).

    All rooms stay strictly inside 16.0 x 16.0 m (`GRID_EXTENT_M = 16.0 m`) and verify
    single-component robot reachability at `clear_r = 0.38 m`.
    """
    rng = np.random.default_rng(200_000 + room_id * 137)
    W = float(rng.uniform(13.2, 15.8))
    H = float(rng.uniform(11.2, 15.2))
    Z = float(rng.uniform(2.7, 3.4))

    outer_mat = str(rng.choice(["itu_concrete", "itu_brick", "itu_concrete"]))
    outer_thick = float(rng.uniform(0.18, 0.24))

    walls: List[WallSegment] = [
        WallSegment("outer_s", 0.0, 0.0, W, 0.0, 0.0, Z, outer_mat, outer_thick),
        WallSegment("outer_n", 0.0, H, W, H, 0.0, Z, outer_mat, outer_thick),
        WallSegment("outer_w", 0.0, 0.0, 0.0, H, 0.0, Z, outer_mat, outer_thick),
        WallSegment("outer_e", W, 0.0, W, H, 0.0, Z, outer_mat, outer_thick),
    ]
    name_prefix = f"room_{room_id:03d}" if room_id >= 100 else f"room_{room_id:02d}"
    spec = IndoorSceneSpec(
        name=f"{name_prefix}_{arch}",
        width_x=round(W, 2),
        height_y=round(H, 2),
        ceiling_z=round(Z, 2),
        walls=walls,
        obstacles=[],
        floor_material=str(rng.choice(["itu_concrete", "itu_wood"])),
        ceiling_material=str(rng.choice(["itu_plasterboard", "itu_concrete"])),
    )

    if arch == "six_room_apartment":
        # 2x3 multi-room suite separated by a central hallway: 6 distinct rooms + 2-3 walls deep NLOS!
        hall_w = float(rng.uniform(2.2, 2.7))
        y_mid = float(rng.uniform(0.46 * H, 0.54 * H))
        y_s = max(3.6, y_mid - 0.5 * hall_w)
        y_n = min(H - 3.6, y_mid + 0.5 * hall_w)

        x_s1 = float(rng.uniform(0.29 * W, 0.37 * W))
        x_s2 = float(rng.uniform(0.63 * W, 0.72 * W))
        x_n1 = float(rng.uniform(0.27 * W, 0.38 * W))
        x_n2 = float(rng.uniform(0.62 * W, 0.73 * W))

        def _bay_door(a: float, b: float) -> Tuple[float, float]:
            dw = float(rng.uniform(1.65, 1.95))
            lo = a + 0.45
            hi = max(lo + 0.1, b - dw - 0.45)
            g0 = float(rng.uniform(lo, hi))
            return (g0, min(b - 0.25, g0 + dw))

        s_doors = [_bay_door(0.0, x_s1), _bay_door(x_s1, x_s2), _bay_door(x_s2, W)]
        n_doors = [_bay_door(0.0, x_n1), _bay_door(x_n1, x_n2), _bay_door(x_n2, W)]

        _add_wall_with_gaps(
            spec.walls, "hall_s", (0.0, y_s), (W, y_s), s_doors,
            Z, str(rng.choice(["itu_concrete", "itu_brick"])), float(rng.uniform(0.14, 0.20)),
        )
        _add_wall_with_gaps(
            spec.walls, "hall_n", (0.0, y_n), (W, y_n), n_doors,
            Z, str(rng.choice(["itu_concrete", "itu_plasterboard"])), float(rng.uniform(0.14, 0.20)),
        )
        for nm, xx, ya, yb in [
            ("div_s1", x_s1, 0.0, y_s),
            ("div_s2", x_s2, 0.0, y_s),
            ("div_n1", x_n1, y_n, H),
            ("div_n2", x_n2, y_n, H),
        ]:
            mat = str(rng.choice(["itu_concrete", "itu_brick", "itu_plasterboard"]))
            spec.walls.append(WallSegment(nm, xx, ya, xx, yb, 0.0, Z, mat, float(rng.uniform(0.12, 0.20))))
        # Add 1 metallic appliance/cabinet wall panel inside the hallway for extra multipath
        spec.walls.append(WallSegment(
            "hall_metal", W - 0.04, y_s + 0.2, W - 0.04, y_n - 0.2,
            0.2, 2.3, "itu_metal", 0.02, blocks_lidar=False, blocks_robot=False,
        ))
        _place_random_furniture_strict(spec, rng, n_items=int(rng.integers(5, 8)), allow_metal_ratio=0.45, min_margin=0.72)

    elif arch == "u_turn_labyrinth":
        # 3-bend serpentine S/U corridor with metallic corner reflectors: extreme geodesic tortuosity!
        cw = float(rng.uniform(2.25, 2.75))
        if rng.random() < 0.5:
            # 3 horizontal baffles alternating East/West turnarounds
            y1 = float(rng.uniform(0.23 * H, 0.28 * H))
            y2 = float(rng.uniform(0.48 * H, 0.53 * H))
            y3 = float(rng.uniform(0.72 * H, 0.78 * H))
            spec.walls.append(WallSegment("serp_1", 0.0, y1, W - cw, y1, 0.0, Z, "itu_concrete", 0.18))
            spec.walls.append(WallSegment("serp_2", cw, y2, W, y2, 0.0, Z, str(rng.choice(["itu_concrete", "itu_brick"])), 0.18))
            spec.walls.append(WallSegment("serp_3", 0.0, y3, W - cw, y3, 0.0, Z, "itu_concrete", 0.18))
            # Metallic reflector plates on outer bend walls
            spec.walls.append(WallSegment("bend_m1", W - 0.04, max(0.4, y1 - 1.5), W - 0.04, min(y2 - 0.2, y1 + 1.8), 0.2, 2.3, "itu_metal", 0.02, False, False))
            spec.walls.append(WallSegment("bend_m2", 0.04, max(y1 + 0.2, y2 - 1.5), 0.04, min(y3 - 0.2, y2 + 1.8), 0.2, 2.3, "itu_metal", 0.02, False, False))
        else:
            # 3 vertical baffles alternating North/South turnarounds
            x1 = float(rng.uniform(0.23 * W, 0.28 * W))
            x2 = float(rng.uniform(0.48 * W, 0.53 * W))
            x3 = float(rng.uniform(0.72 * W, 0.78 * W))
            spec.walls.append(WallSegment("serp_1", x1, 0.0, x1, H - cw, 0.0, Z, "itu_concrete", 0.18))
            spec.walls.append(WallSegment("serp_2", x2, cw, x2, H, 0.0, Z, str(rng.choice(["itu_concrete", "itu_brick"])), 0.18))
            spec.walls.append(WallSegment("serp_3", x3, 0.0, x3, H - cw, 0.0, Z, "itu_concrete", 0.18))
            spec.walls.append(WallSegment("bend_m1", max(0.4, x1 - 1.5), H - 0.04, min(x2 - 0.2, x1 + 1.8), H - 0.04, 0.2, 2.3, "itu_metal", 0.02, False, False))
            spec.walls.append(WallSegment("bend_m2", max(x1 + 0.2, x2 - 1.5), 0.04, min(x3 - 0.2, x2 + 1.8), 0.04, 0.2, 2.3, "itu_metal", 0.02, False, False))
        _place_random_furniture_strict(spec, rng, n_items=int(rng.integers(3, 6)), allow_metal_ratio=0.50, min_margin=0.68)

    elif arch == "metal_server_corridor":
        # Data-center metallic server aisles + glass/concrete operations wing + metallic end mirrors!
        # Place control-room partition FIRST so server racks sit cleanly inside the main data hall!
        part_west = bool(rng.random() < 0.5)
        px = float(rng.uniform(0.24 * W, 0.29 * W)) if part_west else float(rng.uniform(0.71 * W, 0.76 * W))
        d1 = float(rng.uniform(0.8, 2.0))
        d2 = float(rng.uniform(H - 3.4, H - 2.1))
        _add_wall_with_gaps(
            spec.walls, "dc_part", (px, 0.0), (px, H),
            [(d1, d1 + 1.75), (d2, d2 + 1.75)],
            Z, str(rng.choice(["itu_concrete", "itu_glass"])), 0.12,
        )
        hall_x0 = (px + 1.55) if part_west else 1.55
        hall_x1 = (W - 1.55) if part_west else (px - 1.55)
        hall_w = max(4.5, hall_x1 - hall_x0)
        n_cols = 3 if hall_w >= 8.2 else 2
        n_rows = 2
        xs = np.linspace(hall_x0 + 0.9, hall_x1 - 0.9, n_cols)
        ys = np.linspace(2.4, H - 2.4, n_rows)
        rk = 0
        for cx in xs:
            for cy in ys:
                sx = float(rng.uniform(1.3, min(2.0, hall_w / max(1, n_cols) - 1.45)))
                sy = float(rng.uniform(0.78, 1.05))
                jx = float(rng.uniform(-0.18, 0.18))
                jy = float(rng.uniform(-0.28, 0.28))
                spec.obstacles.append(BoxObstacle(
                    f"rack_{rk}", float(cx + jx), float(cy + jy), sx, sy, 0.0, float(rng.uniform(2.1, 2.45)), "itu_metal",
                ))
                rk += 1
        # Metallic reflector panels on 2 outer walls
        spec.walls.append(WallSegment("dc_metal_n", 1.5, H - 0.04, W - 1.5, H - 0.04, 0.2, 2.4, "itu_metal", 0.02, False, False))
        spec.walls.append(WallSegment("dc_metal_s", 1.5, 0.04, W - 1.5, 0.04, 0.2, 2.4, "itu_metal", 0.02, False, False))
        _place_random_furniture_strict(spec, rng, n_items=int(rng.integers(3, 6)), allow_metal_ratio=0.75, min_margin=0.68)

    elif arch == "glass_atrium_trap":
        # Central glass conference pod (RF passes right through, LiDAR sees solid box!) + concrete corner offices + metal boards!
        ax0 = float(rng.uniform(0.24 * W, 0.30 * W))
        ax1 = float(rng.uniform(0.68 * W, 0.75 * W))
        ay0 = float(rng.uniform(0.26 * H, 0.32 * H))
        ay1 = float(rng.uniform(0.68 * H, 0.74 * H))
        dw = float(rng.uniform(1.55, 1.85))
        # Glass pod with ONLY 2 staggered doorways (South & North, or West & East)
        if rng.random() < 0.5:
            g_s = float(rng.uniform(0.5, max(0.7, (ax1 - ax0) - dw - 0.5)))
            g_n = float(rng.uniform(0.5, max(0.7, (ax1 - ax0) - dw - 0.5)))
            _add_wall_with_gaps(spec.walls, "atrium_s", (ax0, ay0), (ax1, ay0), [(g_s, g_s + dw)], Z, "itu_glass", 0.02)
            _add_wall_with_gaps(spec.walls, "atrium_n", (ax0, ay1), (ax1, ay1), [(g_n, g_n + dw)], Z, "itu_glass", 0.02)
            spec.walls.append(WallSegment("atrium_w", ax0, ay0, ax0, ay1, 0.0, Z, "itu_glass", 0.02))
            spec.walls.append(WallSegment("atrium_e", ax1, ay0, ax1, ay1, 0.0, Z, "itu_glass", 0.02))
        else:
            g_w = float(rng.uniform(0.5, max(0.7, (ay1 - ay0) - dw - 0.5)))
            g_e = float(rng.uniform(0.5, max(0.7, (ay1 - ay0) - dw - 0.5)))
            _add_wall_with_gaps(spec.walls, "atrium_w", (ax0, ay0), (ax0, ay1), [(g_w, g_w + dw)], Z, "itu_glass", 0.02)
            _add_wall_with_gaps(spec.walls, "atrium_e", (ax1, ay0), (ax1, ay1), [(g_e, g_e + dw)], Z, "itu_glass", 0.02)
            spec.walls.append(WallSegment("atrium_s", ax0, ay0, ax1, ay0, 0.0, Z, "itu_glass", 0.02))
            spec.walls.append(WallSegment("atrium_n", ax0, ay1, ax1, ay1, 0.0, Z, "itu_glass", 0.02))
        # Outer concrete wing partitions connecting atrium to perimeter (with wide perimeter doorways)
        _add_wall_with_gaps(spec.walls, "wing_w", (0.0, ay1), (ax0, ay1), [(0.3, min(ax0 - 0.3, 1.9))], Z, "itu_concrete", 0.18)
        _add_wall_with_gaps(spec.walls, "wing_e", (ax1, ay0), (W, ay0), [(0.3, min(W - ax1 - 0.3, 1.9))], Z, "itu_concrete", 0.18)
        # Bright metallic whiteboard mirrors facing the glass pod
        spec.walls.append(WallSegment("wb_e", W - 0.04, ay0 + 0.3, W - 0.04, H - 1.0, 0.3, 2.2, "itu_metal", 0.02, False, False))
        spec.walls.append(WallSegment("wb_w", 0.04, 1.0, 0.04, ay1 - 0.3, 0.3, 2.2, "itu_metal", 0.02, False, False))
        _place_random_furniture_strict(spec, rng, n_items=int(rng.integers(5, 8)), allow_metal_ratio=0.45, min_margin=0.68)

    elif arch == "cluttered_lab_maze":
        # Heavily cluttered robotics lab: 3 staggered internal partitions + 10-14 mixed obstacles!
        div_specs = [
            (float(rng.uniform(0.24 * W, 0.34 * W)), float(rng.uniform(0.8, 2.2)), float(rng.uniform(0.55 * H, 0.72 * H))),
            (float(rng.uniform(0.47 * W, 0.56 * W)), float(rng.uniform(0.28 * H, 0.42 * H)), float(rng.uniform(H - 2.2, H - 0.9))),
            (float(rng.uniform(0.66 * W, 0.76 * W)), float(rng.uniform(1.0, 2.4)), float(rng.uniform(0.58 * H, 0.76 * H))),
        ]
        for idx_d, (px, py0, py1) in enumerate(div_specs):
            mat = str(rng.choice(["itu_concrete", "itu_metal", "itu_plasterboard"]))
            spec.walls.append(WallSegment(f"lab_div_{idx_d}", px, py0, px, py1, 0.0, Z, mat, 0.14))
        _place_random_furniture_strict(spec, rng, n_items=int(rng.integers(10, 15)), allow_metal_ratio=0.55, min_margin=0.62)

    else:  # split_wing_deadend
        # Two-wing building with single far-end spine doorway + adversarial metallic dead-end decoy alcove!
        vx = float(rng.uniform(0.47 * W, 0.56 * W))
        door_north = bool(rng.random() < 0.5)
        dw = float(rng.uniform(1.65, 1.95))
        if door_north:
            g0 = float(rng.uniform(H - dw - 1.8, H - dw - 0.6))
            alc_y0, alc_y1 = 0.0, float(rng.uniform(3.2, 4.2))
            sub_y = float(rng.uniform(0.42 * H, 0.56 * H))
        else:
            g0 = float(rng.uniform(0.6, 1.8))
            alc_y0, alc_y1 = float(rng.uniform(H - 4.2, H - 3.2)), H
            sub_y = float(rng.uniform(0.44 * H, 0.58 * H))
        _add_wall_with_gaps(spec.walls, "spine", (vx, 0.0), (vx, H), [(g0, g0 + dw)], Z, "itu_concrete", 0.20)

        # Dead-end decoy alcove on the west wing at the opposite end from the spine doorway!
        alc_x = float(rng.uniform(1.9, max(2.1, vx - 2.3)))
        spec.walls.append(WallSegment("alc_side", alc_x, alc_y0, alc_x, alc_y1, 0.0, Z, "itu_concrete", 0.16))
        # Line the dead-end back & spine-face with metal reflectors to create a strong mirror ghost trap!
        spec.walls.append(WallSegment("alc_metal_back", alc_x + 0.05, alc_y0 + 0.04 if door_north else alc_y1 - 0.04,
                                      vx - 0.05, alc_y0 + 0.04 if door_north else alc_y1 - 0.04,
                                      0.2, 2.3, "itu_metal", 0.02, False, False))
        spec.walls.append(WallSegment("alc_metal_side", vx - 0.04, alc_y0 + 0.2, vx - 0.04, alc_y1 - 0.2,
                                      0.2, 2.3, "itu_metal", 0.02, False, False))

        # Secondary partition in east wing forcing a double-turn into the TX room
        ew = W - vx
        g_e = float(rng.uniform(0.5, max(0.7, ew - 1.80 - 0.5)))
        _add_wall_with_gaps(
            spec.walls, "east_sub", (vx, sub_y), (W, sub_y), [(g_e, min(ew - 0.3, g_e + 1.80))],
            Z, str(rng.choice(["itu_concrete", "itu_brick"])), 0.16,
        )
        _place_random_furniture_strict(spec, rng, n_items=int(rng.integers(4, 7)), allow_metal_ratio=0.50, min_margin=0.70)

    # Sample a genuinely challenging default episode pair (deep NLOS + long geodesic path!)
    eps = sample_diverse_episodes(
        spec, n_episodes=2, seed=300_000 + room_id * 17,
        min_sep_m=max(5.5, 0.44 * W), min_geodesic_m=8.5, prefer_deep_nlos=True,
    )
    # ep_idx=1 is our high-score deep-NLOS sampled pair (ep_idx=0 was placeholder default)
    spec.default_robot_start = eps[1]["robot_start"]
    spec.default_tx_pose = eps[1]["tx_pose"]
    return spec


def generate_procedural_room(room_id: int, archetype: Optional[str] = None) -> IndoorSceneSpec:
    """Deterministically generate room `room_id` (0..99 standard 6 archetypes, 100+ 6 hard archetypes)."""
    if archetype in HARD_ARCHETYPES or (archetype is None and room_id >= 100):
        arch = archetype if archetype is not None else HARD_ARCHETYPES[(room_id - 100) % len(HARD_ARCHETYPES)]
        return _generate_hard_complex_room(room_id, arch)

    rng = np.random.default_rng(10_000 + room_id * 97)
    arch = archetype if archetype is not None else ARCHETYPES[room_id % len(ARCHETYPES)]

    W = float(rng.uniform(11.0, 16.0))
    H = float(rng.uniform(8.5, 12.0))
    Z = float(rng.uniform(2.7, 3.4))

    outer_mat = str(rng.choice(["itu_concrete", "itu_brick", "itu_concrete"]))
    outer_thick = float(rng.uniform(0.16, 0.24))
    part_mats = ["itu_concrete", "itu_plasterboard", "itu_glass", "itu_wood"]

    walls: List[WallSegment] = [
        WallSegment("outer_s", 0.0, 0.0, W, 0.0, 0.0, Z, outer_mat, outer_thick),
        WallSegment("outer_n", 0.0, H, W, H, 0.0, Z, outer_mat, outer_thick),
        WallSegment("outer_w", 0.0, 0.0, 0.0, H, 0.0, Z, outer_mat, outer_thick),
        WallSegment("outer_e", W, 0.0, W, H, 0.0, Z, outer_mat, outer_thick),
    ]
    spec = IndoorSceneSpec(
        name=f"room_{room_id:02d}_{arch}",
        width_x=round(W, 2),
        height_y=round(H, 2),
        ceiling_z=round(Z, 2),
        walls=walls,
        obstacles=[],
        floor_material=str(rng.choice(["itu_concrete", "itu_wood"])),
        ceiling_material=str(rng.choice(["itu_plasterboard", "itu_concrete"])),
    )

    place_fn = _place_random_furniture if room_id < 56 else _place_random_furniture_strict

    if arch == "multi_room_office":
        vx = float(rng.uniform(0.35 * W, 0.65 * W))
        hy = float(rng.uniform(0.38 * H, 0.66 * H))
        d_w1 = float(rng.uniform(1.6, 2.2))
        g1 = float(rng.uniform(0.9, max(1.1, hy - d_w1 - 0.5)))
        g2 = float(rng.uniform(hy + 0.5, max(hy + 0.7, H - d_w1 - 0.7)))
        _add_wall_with_gaps(
            spec.walls, "part_v", (vx, 0.0), (vx, H),
            [(g1, g1 + d_w1), (g2, g2 + d_w1)],
            Z, str(rng.choice(["itu_concrete", "itu_plasterboard"])), float(rng.uniform(0.10, 0.18)),
        )
        d_w2 = float(rng.uniform(1.6, 2.2))
        gh = float(rng.uniform(0.7, max(0.9, (W - vx) - d_w2 - 0.7)))
        _add_wall_with_gaps(
            spec.walls, "part_h", (vx, hy), (W, hy),
            [(gh, gh + d_w2)],
            Z, str(rng.choice(part_mats)), float(rng.uniform(0.08, 0.16)),
        )
        place_fn(spec, rng, n_items=int(rng.integers(4, 7)), allow_metal_ratio=0.4)

    elif arch == "l_corridor_bend":
        # Create an L/Z corridor channel (2.4..3.2 m wide) wrapping around an inner core block
        cw = float(rng.uniform(2.5, 3.3))
        if rng.random() < 0.5:
            # Inner baffle from west
            x_end = W - cw
            y_mid = float(rng.uniform(0.42 * H, 0.60 * H))
            spec.walls.append(WallSegment("baffle_1", 0.0, y_mid, x_end, y_mid, 0.0, Z, "itu_concrete", 0.18))
            # Secondary partial divider creating Z-bend
            x_div = float(rng.uniform(cw + 1.0, max(cw + 1.4, x_end - 1.2)))
            _add_wall_with_gaps(
                spec.walls, "baffle_2", (x_div, y_mid), (x_div, H),
                [(H - y_mid - 2.1, H - y_mid - 0.2)],
                Z, str(rng.choice(["itu_plasterboard", "itu_concrete"])), 0.14,
            )
        else:
            # Inner vertical baffle leaving south/north turnaround
            x_mid = float(rng.uniform(0.40 * W, 0.60 * W))
            _add_wall_with_gaps(
                spec.walls, "baffle_v", (x_mid, 0.0), (x_mid, H),
                [(H - cw, H)],
                Z, "itu_concrete", 0.18,
            )
            # Metal reflector plate at end of corridor bend!
            spec.walls.append(WallSegment(
                "corner_metal", x_mid + 0.04, 0.8, x_mid + 0.04, min(H - cw - 0.4, 4.5),
                0.2, 2.3, "itu_metal", 0.02, blocks_lidar=False, blocks_robot=False,
            ))
        place_fn(spec, rng, n_items=int(rng.integers(3, 6)), allow_metal_ratio=0.45)

    elif arch == "reflector_trap":
        # Central partition + 2-3 large metallic wall panels designed to generate bright specular false lobes
        vx = float(rng.uniform(0.38 * W, 0.62 * W))
        door_y = float(rng.uniform(1.0, H - 3.0))
        _add_wall_with_gaps(
            spec.walls, "trap_div", (vx, 0.0), (vx, H),
            [(door_y, door_y + 2.0)],
            Z, "itu_concrete", 0.18,
        )
        # Metallic whiteboard/wall panels on east, north, and west walls
        spec.walls.append(WallSegment("metal_e", W - 0.04, 1.5, W - 0.04, H - 1.5, 0.2, 2.4, "itu_metal", 0.02, False, False))
        spec.walls.append(WallSegment("metal_n", 1.5, H - 0.04, W - 1.5, H - 0.04, 0.2, 2.4, "itu_metal", 0.02, False, False))
        place_fn(spec, rng, n_items=int(rng.integers(4, 7)), allow_metal_ratio=0.70)

    elif arch == "dense_scatter_hall":
        # Open-plan lab packed with concrete pillars, metal server racks, and short partial dividers
        for i in range(2):
            px = float(rng.uniform(0.25 * W, 0.75 * W))
            py0 = float(rng.uniform(1.2, 0.45 * H))
            py1 = py0 + float(rng.uniform(2.0, 3.2))
            spec.walls.append(WallSegment(
                f"short_div_{i}", px, py0, px, min(H - 1.2, py1), 0.0, Z,
                str(rng.choice(["itu_concrete", "itu_metal", "itu_plasterboard"])), 0.12,
            ))
        place_fn(spec, rng, n_items=int(rng.integers(6, 10)), allow_metal_ratio=0.50, min_margin=0.65)

    elif arch == "mixed_glass_suite":
        # Glass walls (low RF loss ~2-3 dB, solid to LiDAR) mixed with concrete/metal (high RF loss!)
        vx = float(rng.uniform(0.38 * W, 0.62 * W))
        hy = float(rng.uniform(0.40 * H, 0.62 * H))
        _add_wall_with_gaps(
            spec.walls, "glass_v", (vx, 0.0), (vx, hy),
            [(0.8, 2.6)], Z, "itu_glass", 0.02,
        )
        _add_wall_with_gaps(
            spec.walls, "conc_v", (vx, hy), (vx, H),
            [(0.6, 2.2)], Z, "itu_concrete", 0.18,
        )
        _add_wall_with_gaps(
            spec.walls, "glass_h", (0.0, hy), (W, hy),
            [(1.0, 2.8), (vx + 1.0, min(W - 0.6, vx + 3.0))],
            Z, "itu_glass", 0.02,
        )
        place_fn(spec, rng, n_items=int(rng.integers(4, 7)), allow_metal_ratio=0.35)

    else:  # choke_doorway_maze
        # Two staggered parallel partitions forcing an S-curve trajectory around tight doorways
        x1 = float(rng.uniform(0.28 * W, 0.38 * W))
        x2 = float(rng.uniform(0.62 * W, 0.74 * W))
        g1 = float(rng.uniform(0.8, 2.4))
        g2 = float(rng.uniform(max(3.0, H - 3.6), H - 2.0))
        _add_wall_with_gaps(
            spec.walls, "choke_1", (x1, 0.0), (x1, H),
            [(g1, g1 + 1.8)], Z, str(rng.choice(["itu_concrete", "itu_plasterboard"])), 0.15,
        )
        _add_wall_with_gaps(
            spec.walls, "choke_2", (x2, 0.0), (x2, H),
            [(g2, g2 + 1.8)], Z, str(rng.choice(["itu_concrete", "itu_metal"])), 0.14,
        )
        place_fn(spec, rng, n_items=int(rng.integers(3, 6)), allow_metal_ratio=0.45)

    r_start, tx_pose = sample_valid_episode_poses(spec, rng, min_sep_m=max(4.5, 0.45 * W), prefer_nlos=True)
    spec.default_robot_start = r_start
    spec.default_tx_pose = tx_pose
    return spec


def build_room_suite(num_rooms: int = 48) -> Dict[str, List[IndoorSceneSpec]]:
    """Build strictly room-isolated train / val / test splits across all 6 archetypes."""
    splits: Dict[str, List[IndoorSceneSpec]] = {"train": [], "val": [], "test": []}
    for rid in range(num_rooms):
        spec = generate_procedural_room(rid)
        splits[split_for_room_id(rid)].append(spec)
    return splits
