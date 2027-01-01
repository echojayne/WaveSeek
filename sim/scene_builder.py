"""Procedural indoor 3D Mitsuba 3 / Sionna RT scene builder with paired 2D LiDAR/collision geometry.

Design rules (aligned with Sionna RT 2.2.1):
- Every wall/partition is modeled as a SINGLE-SURFACE thin slab (NOT a 20cm solid box) so
  Sionna RT's thin-slab transmission model does not double-count wall attenuation.
- Volumetric metal/wood obstacles (cabinets, pillars, desks) are modeled as closed boxes or
  explicit panels with matching 2D footprints for RPLIDAR A1 raycasting and collision checks.
- Right-handed world coordinates: +X forward (0 deg), +Y left (-90 deg CW), +Z up (floor z=0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import math
import numpy as np


@dataclass
class WallSegment:
    """Single-surface vertical wall or thin partition segment from (x0, y0) to (x1, y1)."""
    name: str
    x0: float
    y0: float
    x1: float
    y1: float
    z_min: float = 0.0
    z_max: float = 3.0
    material: str = "itu_concrete"
    thickness_m: float = 0.15
    blocks_lidar: bool = True
    blocks_robot: bool = True


@dataclass
class BoxObstacle:
    """Axis-aligned 3D obstacle (cabinet, desk, pillar) with paired 2D collision/LiDAR box."""
    name: str
    cx: float
    cy: float
    sx: float  # full size along X
    sy: float  # full size along Y
    z_min: float = 0.0
    z_max: float = 1.6
    material: str = "itu_wood"
    thickness_m: float = 0.05
    blocks_lidar: bool = True
    blocks_robot: bool = True

    def segments_2d(self) -> List[Tuple[float, float, float, float]]:
        hx, hy = 0.5 * self.sx, 0.5 * self.sy
        x0, x1 = self.cx - hx, self.cx + hx
        y0, y1 = self.cy - hy, self.cy + hy
        return [
            (x0, y0, x1, y0),
            (x1, y0, x1, y1),
            (x1, y1, x0, y1),
            (x0, y1, x0, y0),
        ]


@dataclass
class IndoorSceneSpec:
    """Complete indoor scene containing paired RF thin-slab meshes and 2D navigation geometry."""
    name: str
    width_x: float
    height_y: float
    ceiling_z: float = 3.0
    walls: List[WallSegment] = field(default_factory=list)
    obstacles: List[BoxObstacle] = field(default_factory=list)
    include_floor: bool = True
    include_ceiling: bool = True
    floor_material: str = "itu_concrete"
    ceiling_material: str = "itu_plasterboard"
    default_robot_start: Tuple[float, float, float] = (1.5, 1.5, 0.0)  # (x, y, yaw_cw_deg)
    default_tx_pose: Tuple[float, float, float, float] = (10.5, 8.0, 0.55, 180.0)  # (x, y, z, yaw_cw_deg)

    def lidar_segments(self) -> np.ndarray:
        """Return (M, 4) float32 array of 2D line segments [x0, y0, x1, y1] blocking LiDAR."""
        segs: List[Tuple[float, float, float, float]] = []
        for w in self.walls:
            if w.blocks_lidar:
                segs.append((w.x0, w.y0, w.x1, w.y1))
        for b in self.obstacles:
            if b.blocks_lidar:
                segs.extend(b.segments_2d())
        if not segs:
            return np.zeros((0, 4), dtype=np.float32)
        return np.asarray(segs, dtype=np.float32)

    def collision_segments(self) -> np.ndarray:
        """Return (M, 4) float32 array of 2D line segments blocking robot body."""
        segs: List[Tuple[float, float, float, float]] = []
        for w in self.walls:
            if w.blocks_robot:
                segs.append((w.x0, w.y0, w.x1, w.y1))
        for b in self.obstacles:
            if b.blocks_robot:
                segs.extend(b.segments_2d())
        if not segs:
            return np.zeros((0, 4), dtype=np.float32)
        return np.asarray(segs, dtype=np.float32)

    def is_free(self, x: float, y: float, radius: float = 0.28) -> bool:
        """Check whether disk (x, y, radius) is collision-free and inside arena bounds."""
        if x < radius or x > self.width_x - radius or y < radius or y > self.height_y - radius:
            return False
        for b in self.obstacles:
            if not b.blocks_robot:
                continue
            hx, hy = 0.5 * b.sx + radius, 0.5 * b.sy + radius
            if abs(x - b.cx) < hx and abs(y - b.cy) < hy:
                return False
        segs = self.collision_segments()
        if len(segs) == 0:
            return True
        return float(min_distance_to_segments(x, y, segs)) >= radius


def min_distance_to_segments(x: float, y: float, segs: np.ndarray) -> float:
    """Minimum Euclidean distance from point (x, y) to an array (M, 4) of 2D segments."""
    if len(segs) == 0:
        return float("inf")
    x0, y0, x1, y1 = segs[:, 0], segs[:, 1], segs[:, 2], segs[:, 3]
    dx = x1 - x0
    dy = y1 - y0
    len2 = dx * dx + dy * dy + 1e-12
    t = np.clip(((x - x0) * dx + (y - y0) * dy) / len2, 0.0, 1.0)
    px = x0 + t * dx
    py = y0 + t * dy
    dist = np.hypot(x - px, y - py)
    return float(np.min(dist))


def _write_ply(path: Path, vertices: List[Tuple[float, float, float]], faces: List[Tuple[int, int, int]]) -> None:
    """Write an ASCII PLY triangle mesh readable by Mitsuba 3."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for vx, vy, vz in vertices:
            f.write(f"{vx:.6f} {vy:.6f} {vz:.6f}\n")
        for i0, i1, i2 in faces:
            f.write(f"3 {i0} {i1} {i2}\n")


def _quad_mesh(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    p2: Tuple[float, float, float],
    p3: Tuple[float, float, float],
) -> Tuple[List[Tuple[float, float, float]], List[Tuple[int, int, int]]]:
    return [p0, p1, p2, p3], [(0, 1, 2), (0, 2, 3)]


def _box_mesh(
    cx: float, cy: float, sx: float, sy: float, z_min: float, z_max: float
) -> Tuple[List[Tuple[float, float, float]], List[Tuple[int, int, int]]]:
    hx, hy = 0.5 * sx, 0.5 * sy
    x0, x1 = cx - hx, cx + hx
    y0, y1 = cy - hy, cy + hy
    verts = [
        (x0, y0, z_min), (x1, y0, z_min), (x1, y1, z_min), (x0, y1, z_min),
        (x0, y0, z_max), (x1, y0, z_max), (x1, y1, z_max), (x0, y1, z_max),
    ]
    faces = [
        (0, 2, 1), (0, 3, 2),  # bottom
        (4, 5, 6), (4, 6, 7),  # top
        (0, 1, 5), (0, 5, 4),  # -y
        (1, 2, 6), (1, 6, 5),  # +x
        (2, 3, 7), (2, 7, 6),  # +y
        (3, 0, 4), (3, 4, 7),  # -x
    ]
    return verts, faces


# Material RGB colors for Mitsuba XML (visual preview + Sionna ITU material binding via bsdf id)
ITU_VISUAL_RGB: Dict[str, Tuple[float, float, float]] = {
    "itu_concrete": (0.65, 0.65, 0.68),
    "itu_plasterboard": (0.85, 0.83, 0.78),
    "itu_glass": (0.55, 0.78, 0.85),
    "itu_metal": (0.45, 0.50, 0.58),
    "itu_wood": (0.62, 0.45, 0.30),
    "itu_brick": (0.70, 0.38, 0.30),
}


def export_mitsuba_xml(spec: IndoorSceneSpec, output_dir: Path) -> Path:
    """Export an IndoorSceneSpec into a Mitsuba 3 / Sionna RT 2.2.1 XML scene + PLY meshes.

    Each BSDF id is named `mat-<itu_type>` (e.g. `mat-itu_concrete`), which Sionna RT 2.2.1
    automatically maps to ITU radio materials upon `load_scene(...)`!
    """
    output_dir = Path(output_dir)
    mesh_dir = output_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    used_materials = set()
    shapes: List[Tuple[str, str, str]] = []  # (shape_id, rel_ply, mat_name)

    def add_mesh(shape_id: str, verts: List[Tuple[float, float, float]], faces: List[Tuple[int, int, int]], mat: str) -> None:
        ply_name = f"{shape_id}.ply"
        _write_ply(mesh_dir / ply_name, verts, faces)
        used_materials.add(mat)
        shapes.append((shape_id, f"meshes/{ply_name}", mat))

    # Floor & ceiling (single surfaces)
    if spec.include_floor:
        v, f = _quad_mesh(
            (0.0, 0.0, 0.0),
            (spec.width_x, 0.0, 0.0),
            (spec.width_x, spec.height_y, 0.0),
            (0.0, spec.height_y, 0.0),
        )
        add_mesh("floor", v, f, spec.floor_material)

    if spec.include_ceiling:
        v, f = _quad_mesh(
            (0.0, 0.0, spec.ceiling_z),
            (0.0, spec.height_y, spec.ceiling_z),
            (spec.width_x, spec.height_y, spec.ceiling_z),
            (spec.width_x, 0.0, spec.ceiling_z),
        )
        add_mesh("ceiling", v, f, spec.ceiling_material)

    # Single-surface walls
    for w in spec.walls:
        v, f = _quad_mesh(
            (w.x0, w.y0, w.z_min),
            (w.x1, w.y1, w.z_min),
            (w.x1, w.y1, w.z_max),
            (w.x0, w.y0, w.z_max),
        )
        add_mesh(w.name, v, f, w.material)

    # 3D box obstacles
    for b in spec.obstacles:
        v, f = _box_mesh(b.cx, b.cy, b.sx, b.sy, b.z_min, b.z_max)
        add_mesh(b.name, v, f, b.material)

    xml_path = output_dir / f"{spec.name}.xml"
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<scene version="3.0.0">',
    ]
    for mat in sorted(used_materials):
        r, g, b = ITU_VISUAL_RGB.get(mat, (0.6, 0.6, 0.6))
        lines.extend([
            f'  <bsdf type="diffuse" id="mat-{mat}">',
            f'    <rgb name="reflectance" value="{r:.3f}, {g:.3f}, {b:.3f}"/>',
            '  </bsdf>',
        ])
    for shape_id, rel_ply, mat in shapes:
        lines.extend([
            f'  <shape type="ply" id="{shape_id}">',
            f'    <string name="filename" value="{rel_ply}"/>',
            f'    <ref id="mat-{mat}"/>',
            '  </shape>',
        ])
    lines.append("</scene>\n")
    xml_path.write_text("\n".join(lines), encoding="utf-8")
    return xml_path


# ---------------------------------------------------------------------------
# Predefined benchmark scenes (Phase 0 verification + complex indoor NLOS)
# ---------------------------------------------------------------------------

def build_free_space_scene() -> IndoorSceneSpec:
    """Empty arena with no walls/floor/ceiling for analytical Friis & HT5 pattern verification."""
    return IndoorSceneSpec(
        name="free_space",
        width_x=20.0,
        height_y=20.0,
        ceiling_z=10.0,
        walls=[],
        obstacles=[],
        include_floor=False,
        include_ceiling=False,
        default_robot_start=(5.0, 10.0, 0.0),
        default_tx_pose=(10.0, 10.0, 0.42, 180.0),
    )


def build_single_wall_reflection_scene(wall_y: float = 8.0) -> IndoorSceneSpec:
    """Single ideal metallic wall at y=wall_y (no floor/ceiling) for image-source reflection check."""
    return IndoorSceneSpec(
        name="single_wall_reflection",
        width_x=20.0,
        height_y=12.0,
        ceiling_z=6.0,
        walls=[
            WallSegment("metal_reflector", 0.0, wall_y, 20.0, wall_y, 0.0, 6.0, material="itu_metal", thickness_m=0.05),
        ],
        obstacles=[],
        include_floor=False,
        include_ceiling=False,
        default_robot_start=(4.0, 4.0, 0.0),
        default_tx_pose=(12.0, 4.0, 0.42, 180.0),
    )


def build_corridor_los_scene() -> IndoorSceneSpec:
    """16 m x 3.2 m indoor corridor aligned to the real-car 13.45 m baseline run."""
    W, H, Z = 16.0, 3.2, 3.0
    walls = [
        WallSegment("outer_south", 0.0, 0.0, W, 0.0, 0.0, Z, "itu_concrete", 0.20),
        WallSegment("outer_north", 0.0, H, W, H, 0.0, Z, "itu_concrete", 0.20),
        WallSegment("outer_west", 0.0, 0.0, 0.0, H, 0.0, Z, "itu_concrete", 0.20),
        WallSegment("outer_east", W, 0.0, W, H, 0.0, Z, "itu_concrete", 0.20),
    ]
    return IndoorSceneSpec(
        name="corridor_los",
        width_x=W,
        height_y=H,
        ceiling_z=Z,
        walls=walls,
        obstacles=[],
        default_robot_start=(1.2, 1.6, 0.0),
        default_tx_pose=(14.6, 1.6, 0.45, 180.0),
    )


def build_complex_indoor_nlos_scene() -> IndoorSceneSpec:
    """14 m x 10 m complex multi-zone indoor office/lab with NLOS partitions, doorway,
    metallic reflector wall/cabinet, glass partition, and furniture obstacles.

    Layout overview (14m x 10m):
    - Robot starts in SW lobby (1.6, 1.8) facing +X (0 deg CW).
    - Central concrete/drywall partition along x=5.5 (doorway gap y in [1.4, 3.2]) and
      horizontal partition along y=5.5 (doorway gap x in [7.2, 9.4]).
    - Large metallic reflector panel along north/west corner of east hall to induce strong
      specular multipath false lobes when the directional TX points toward it.
    - Wooden desks & concrete pillar create realistic LiDAR obstacle-avoidance constraints.
    - Directional 3 GHz TX sits in NE room (11.6, 8.2) behind partitions (NLOS from start!).
    """
    W, H, Z = 14.0, 10.0, 3.0
    walls = [
        # Outer concrete perimeter
        WallSegment("outer_south", 0.0, 0.0, W, 0.0, 0.0, Z, "itu_concrete", 0.20),
        WallSegment("outer_north", 0.0, H, W, H, 0.0, Z, "itu_concrete", 0.20),
        WallSegment("outer_west", 0.0, 0.0, 0.0, H, 0.0, Z, "itu_concrete", 0.20),
        WallSegment("outer_east", W, 0.0, W, H, 0.0, Z, "itu_concrete", 0.20),
        # Interior vertical partition at x=5.5 with doorway y in [1.2, 3.2] and upper doorway y in [6.8, 8.4]
        WallSegment("part_v1_low", 5.5, 0.0, 5.5, 1.2, 0.0, Z, "itu_plasterboard", 0.12),
        WallSegment("part_v1_mid", 5.5, 3.2, 5.5, 6.8, 0.0, Z, "itu_concrete", 0.16),
        WallSegment("part_v1_top", 5.5, 8.4, 5.5, H, 0.0, Z, "itu_plasterboard", 0.12),
        # Interior horizontal partition separating south-east lab from north-east room at y=5.6
        # Doorway gap at x in [7.6, 9.6]
        WallSegment("part_h1_left", 5.5, 5.6, 7.6, 5.6, 0.0, Z, "itu_glass", 0.02),
        WallSegment("part_h1_right", 9.6, 5.6, W, 5.6, 0.0, Z, "itu_concrete", 0.16),
        # Metallic whiteboard/panel on east wall (south-east zone) creating strong specular bounce
        WallSegment("metal_panel_east", W - 0.05, 1.8, W - 0.05, 4.8, 0.2, 2.4, "itu_metal", 0.02, blocks_lidar=False, blocks_robot=False),
    ]
    obstacles = [
        # Concrete structural pillar in SW lobby
        BoxObstacle("pillar_sw", cx=3.2, cy=3.5, sx=0.65, sy=0.65, z_min=0.0, z_max=Z, material="itu_concrete"),
        # Metal server cabinet in NW room (strong reflector)
        BoxObstacle("metal_cabinet_nw", cx=2.4, cy=7.8, sx=1.4, sy=0.8, z_min=0.0, z_max=2.0, material="itu_metal"),
        # Wooden workbench in SE corridor
        BoxObstacle("desk_se", cx=10.5, cy=2.4, sx=1.8, sy=0.9, z_min=0.0, z_max=0.9, material="itu_wood"),
        # Low wooden table near NE doorway
        BoxObstacle("table_ne", cx=7.8, cy=8.2, sx=1.2, sy=0.8, z_min=0.0, z_max=0.85, material="itu_wood"),
        # Metal file cabinet near east wall in NE room
        BoxObstacle("metal_cabinet_ne", cx=12.8, cy=6.5, sx=0.7, sy=1.1, z_min=0.0, z_max=1.8, material="itu_metal"),
    ]
    return IndoorSceneSpec(
        name="complex_indoor_nlos",
        width_x=W,
        height_y=H,
        ceiling_z=Z,
        walls=walls,
        obstacles=obstacles,
        default_robot_start=(1.6, 1.8, 0.0),
        # TX in NE room, pointing SW-ish (towards doorway/reflectors -> rich multipath + NLOS!)
        default_tx_pose=(11.6, 8.3, 0.55, 145.0),
    )
