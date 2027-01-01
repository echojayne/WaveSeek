"""Sionna RT 2.2.1 3 GHz multipath propagation engine (L0 Full Dual-RX + L1 Path-Cached Fast Mode).

Key physical guarantees:
- Explicit `normalize_delays=False` and `normalize=False` on every `cir()` / `cfr()` call!
- RF-A and RF-B are modeled as TWO physically distinct RX antenna phase centers (staggered height +
  radial lever arm from the gimbal pan axis, 180 deg opposite boresight, H-polarized HT5 pattern).
- Coherent path summation within each FFT frequency bin, linear power averaging across the 86 signal bins.
- Supports both:
  * L0 (`query_dual_rx_l0`): Exact Sionna RT solve at the 2 staggered RX positions & orientations.
  * L1 (`cache_paths_at_pose` + `eval_gimbal_from_cache`): Solves RX-pattern-decoupled (`iso`, H-pol)
    paths once at the chassis pivot, then analytically applies exact HT5 directional pattern +
    3D eccentric phase-center shift `exp(-j * k_l . dr_q)` for any gimbal angle in <0.1 ms!
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple
import math
import numpy as np

try:
    import drjit as dr
    import mitsuba as mi
    if mi.variant() is None:
        mi.set_variant("cuda_ad_mono_polarized")
    import sionna.rt as rt
    from sionna.rt import PathSolver, PlanarArray, Receiver, Transmitter, load_scene
    _HAS_SIONNA = True
except ImportError:
    dr = None  # type: ignore
    mi = None  # type: ignore
    rt = None  # type: ignore
    _HAS_SIONNA = False

from sim.antenna_ht5 import ht5_field_amp_numpy, register_ht5_pattern
from sim.scene_builder import IndoorSceneSpec, export_mitsuba_xml

C_LIGHT = 299792458.0


@dataclass
class DualAntennaGeometry:
    """Physical mounting offsets of RF-A and RF-B relative to robot chassis center (body frame)."""
    rf_a_height_m: float = 0.40
    rf_b_height_m: float = 0.45      # ~5 cm vertical stagger (~0.5 lambda at 3 GHz!)
    phase_center_radial_m: float = 0.07  # 3 GHz effective phase center offset along boresight
    lateral_half_sep_m: float = 0.028    # ~5.6 cm lateral spacing across U-bracket


@dataclass
class CachedPivotPaths:
    """Pattern-decoupled path set at a robot chassis position for fast L1 gimbal evaluation."""
    pivot_xyz: np.ndarray          # (3,)
    a_complex: np.ndarray          # (P,) complex64 path amplitudes with iso H-pol RX
    tau_s: np.ndarray              # (P,) float64 physical delays [s]
    theta_r: np.ndarray            # (P,) float32 world arrival zenith [rad]
    phi_r: np.ndarray              # (P,) float32 world arrival azimuth [rad] (CCW from +X)
    interactions: np.ndarray       # (P, max_depth) int32 interaction types


def compute_dual_rx_poses(
    robot_x: float,
    robot_y: float,
    rf_a_world_cw_deg: float,
    geom: DualAntennaGeometry,
) -> Tuple[np.ndarray, float, np.ndarray, float]:
    """Compute 3D phase-center positions and Sionna CCW yaw radians for RF-A and RF-B."""
    yaw_a_ccw = -math.radians(rf_a_world_cw_deg)
    yaw_b_ccw = yaw_a_ccw + math.pi

    # Unit forward & left vectors for RF-A boresight in world right-handed coordinates
    fa_x, fa_y = math.cos(yaw_a_ccw), math.sin(yaw_a_ccw)
    la_x, la_y = -fa_y, fa_x

    # RF-A sits forward + slight right arm; RF-B sits backward + slight left arm, staggered in Z
    pos_a = np.array([
        robot_x + geom.phase_center_radial_m * fa_x - geom.lateral_half_sep_m * la_x,
        robot_y + geom.phase_center_radial_m * fa_y - geom.lateral_half_sep_m * la_y,
        geom.rf_a_height_m,
    ], dtype=np.float32)

    pos_b = np.array([
        robot_x - geom.phase_center_radial_m * fa_x + geom.lateral_half_sep_m * la_x,
        robot_y - geom.phase_center_radial_m * fa_y + geom.lateral_half_sep_m * la_y,
        geom.rf_b_height_m,
    ], dtype=np.float32)

    return pos_a, yaw_a_ccw, pos_b, yaw_b_ccw


class Sionna3GHzEngine:
    """GPU-accelerated 3 GHz Sionna RT 2.2.1 engine supporting L0 exact and L1 cached queries."""

    def __init__(
        self,
        spec: IndoorSceneSpec,
        scene_cache_dir: Path,
        tx_pose: Optional[Tuple[float, float, float, float]] = None,
        tx_pattern: str = "ht5",
        frequency_hz: float = 3.0e9,
        max_depth: int = 3,
        samples_per_src: int = 200_000,
        refraction: bool = True,
        diffraction: bool = False,
        geom: Optional[DualAntennaGeometry] = None,
    ):
        register_ht5_pattern("ht5")
        self.spec = spec
        self.frequency_hz = float(frequency_hz)
        self.wavelength_m = C_LIGHT / self.frequency_hz
        self.max_depth = int(max_depth)
        self.samples_per_src = int(samples_per_src)
        self.refraction = bool(refraction)
        self.diffraction = bool(diffraction)
        self.geom = geom or DualAntennaGeometry()
        self.tx_pattern = tx_pattern

        xml_path = export_mitsuba_xml(spec, Path(scene_cache_dir) / spec.name)
        self.xml_path = xml_path

        # Load two lightweight scene handles (one for L0 HT5 dual-RX, or dynamically swap rx_array)
        self.scene = load_scene(str(xml_path))
        self.scene.frequency = self.frequency_hz
        self.scene.bandwidth = 10.0e6

        # Apply thin-slab material thicknesses from spec
        mat_thickness: Dict[str, float] = {}
        for w in spec.walls:
            mat_thickness[f"itu_{w.material.replace('itu_', '')}"] = w.thickness_m
        for mat_name, mat_obj in self.scene.radio_materials.items():
            for key, thick in mat_thickness.items():
                if key in mat_name and hasattr(mat_obj, "thickness"):
                    mat_obj.thickness = thick

        self._tx_array_ht5 = PlanarArray(
            num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
            pattern=tx_pattern, polarization="H",
        )
        self._rx_array_ht5 = PlanarArray(
            num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
            pattern="ht5", polarization="H",
        )
        self._rx_array_iso = PlanarArray(
            num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
            pattern="iso", polarization="H",
        )
        self.scene.tx_array = self._tx_array_ht5
        self.scene.rx_array = self._rx_array_ht5

        tx_x, tx_y, tx_z, tx_yaw_cw = tx_pose if tx_pose is not None else spec.default_tx_pose
        self.tx_pose = (float(tx_x), float(tx_y), float(tx_z), float(tx_yaw_cw))
        self._tx = Transmitter(
            name="tx_source",
            position=[tx_x, tx_y, tx_z],
            orientation=[-math.radians(tx_yaw_cw), 0.0, 0.0],
        )
        self.scene.add(self._tx)

        # Persistent RX slots updated in-place to avoid XML reloads
        self._rx_a = Receiver(name="rx_a", position=[1.0, 1.0, self.geom.rf_a_height_m], orientation=[0.0, 0.0, 0.0])
        self._rx_b = Receiver(name="rx_b", position=[1.0, 1.0, self.geom.rf_b_height_m], orientation=[math.pi, 0.0, 0.0])
        self.scene.add(self._rx_a)
        self.scene.add(self._rx_b)
        self._rx_mode = "dual"  # "dual" (rx_a + rx_b with ht5) or "pivot_iso" (rx_a only with iso)

        self.solver = PathSolver()

    def set_tx_pose(self, x: float, y: float, z: float, yaw_cw_deg: float) -> None:
        self.tx_pose = (float(x), float(y), float(z), float(yaw_cw_deg))
        self._tx.position = mi.Point3f(float(x), float(y), float(z))
        self._tx.orientation = mi.Point3f(-math.radians(yaw_cw_deg), 0.0, 0.0)

    def _ensure_mode(self, mode: str) -> None:
        if self._rx_mode == mode:
            return
        if mode == "dual":
            self.scene.rx_array = self._rx_array_ht5
            if "rx_b" not in self.scene.receivers:
                self.scene.add(self._rx_b)
        elif mode == "pivot_iso":
            self.scene.rx_array = self._rx_array_iso
            if "rx_b" in self.scene.receivers:
                self.scene.remove("rx_b")
        self._rx_mode = mode

    def query_dual_rx_l0(
        self,
        robot_x: float,
        robot_y: float,
        rf_a_world_cw_deg: float,
        subcarrier_offsets_hz: np.ndarray,
        return_paths: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[object]]:
        """Exact L0 Sionna RT evaluation at the two distinct staggered HT5 RX positions."""
        self._ensure_mode("dual")
        pos_a, yaw_a_ccw, pos_b, yaw_b_ccw = compute_dual_rx_poses(
            robot_x, robot_y, rf_a_world_cw_deg, self.geom
        )
        self._rx_a.position = mi.Point3f(float(pos_a[0]), float(pos_a[1]), float(pos_a[2]))
        self._rx_a.orientation = mi.Point3f(float(yaw_a_ccw), 0.0, 0.0)
        self._rx_b.position = mi.Point3f(float(pos_b[0]), float(pos_b[1]), float(pos_b[2]))
        self._rx_b.orientation = mi.Point3f(float(yaw_b_ccw), 0.0, 0.0)

        paths = self.solver(
            scene=self.scene,
            max_depth=self.max_depth,
            samples_per_src=self.samples_per_src,
            synthetic_array=True,
            los=True,
            specular_reflection=True,
            diffuse_reflection=False,
            refraction=self.refraction,
            diffraction=self.diffraction,
        )
        freqs_mi = mi.Float(np.asarray(subcarrier_offsets_hz, dtype=np.float32))
        cfr = paths.cfr(
            frequencies=freqs_mi,
            normalize_delays=False,
            normalize=False,
            out_type="numpy",
        )
        # cfr shape: [num_rx, num_rx_ant, num_tx, num_tx_ant, num_time_steps, num_freqs]
        h_a = np.asarray(cfr[0, 0, 0, 0, 0, :], dtype=np.complex64)
        h_b = np.asarray(cfr[1, 0, 0, 0, 0, :], dtype=np.complex64)
        return h_a, h_b, (paths if return_paths else None)

    def cache_paths_at_pose(self, robot_x: float, robot_y: float) -> CachedPivotPaths:
        """Solve pattern-decoupled (`iso`, H-pol) multipath set once at robot pivot for L1 acceleration."""
        self._ensure_mode("pivot_iso")
        z_mid = 0.5 * (self.geom.rf_a_height_m + self.geom.rf_b_height_m)
        self._rx_a.position = mi.Point3f(float(robot_x), float(robot_y), float(z_mid))
        self._rx_a.orientation = mi.Point3f(0.0, 0.0, 0.0)

        paths = self.solver(
            scene=self.scene,
            max_depth=self.max_depth,
            samples_per_src=self.samples_per_src,
            synthetic_array=True,
            los=True,
            specular_reflection=True,
            diffuse_reflection=False,
            refraction=self.refraction,
            diffraction=self.diffraction,
        )
        a_np, tau_np = paths.cir(normalize_delays=False, out_type="numpy")
        # a_np: [num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths, num_time_steps]
        a_1d = np.asarray(a_np[0, 0, 0, 0, :, 0], dtype=np.complex64)
        tau_1d = np.asarray(tau_np[0, 0, :], dtype=np.float64)
        valid = np.asarray(paths.valid.numpy(), dtype=bool).reshape(-1)
        theta_r = np.asarray(paths.theta_r.numpy(), dtype=np.float32).reshape(-1)
        phi_r = np.asarray(paths.phi_r.numpy(), dtype=np.float32).reshape(-1)
        inter = np.asarray(paths.interactions.numpy(), dtype=np.int32)
        # interactions shape: [max_depth, num_rx, num_tx, num_paths]
        inter_2d = inter[:, 0, 0, :].T if inter.ndim == 4 else np.zeros((len(valid), self.max_depth), dtype=np.int32)

        mask = valid & (np.abs(a_1d) > 0.0) & np.isfinite(tau_1d)
        return CachedPivotPaths(
            pivot_xyz=np.array([robot_x, robot_y, z_mid], dtype=np.float32),
            a_complex=a_1d[mask],
            tau_s=tau_1d[mask],
            theta_r=theta_r[mask],
            phi_r=phi_r[mask],
            interactions=inter_2d[mask],
        )

    def eval_gimbal_from_cache(
        self,
        cache: CachedPivotPaths,
        robot_x: float,
        robot_y: float,
        rf_a_world_cw_deg: float,
        subcarrier_offsets_hz: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fast L1 analytical evaluation of RF-A and RF-B CFR at arbitrary gimbal angle & micro-offset."""
        n_f = len(subcarrier_offsets_hz)
        if len(cache.a_complex) == 0:
            z = np.zeros(n_f, dtype=np.complex64)
            return z, z

        pos_a, yaw_a_ccw, pos_b, yaw_b_ccw = compute_dual_rx_poses(
            robot_x, robot_y, rf_a_world_cw_deg, self.geom
        )
        dr_a = pos_a - cache.pivot_xyz  # (3,)
        dr_b = pos_b - cache.pivot_xyz  # (3,)

        # Arrival unit vector k_hat pointing FROM receiver TOWARD incoming ray source
        # In spherical coordinates (theta_r zenith from +Z, phi_r azimuth CCW from +X):
        sin_t = np.sin(cache.theta_r)
        ux = sin_t * np.cos(cache.phi_r)
        uy = sin_t * np.sin(cache.phi_r)
        uz = np.cos(cache.theta_r)

        # Plane-wave path-length reduction when RX shifts by dr along u_arrival: delta_d = -u . dr
        # So phase shift is exp(+j * 2*pi/lambda * (u . dr))
        k0 = 2.0 * math.pi / self.wavelength_m
        proj_a = ux * dr_a[0] + uy * dr_a[1] + uz * dr_a[2]
        proj_b = ux * dr_b[0] + uy * dr_b[1] + uz * dr_b[2]

        # Directional HT5 electric-field amplitude (remember `iso` had gain 1.0 = 0 dBi)
        gain_a = ht5_field_amp_numpy(cache.theta_r, cache.phi_r - yaw_a_ccw)
        gain_b = ht5_field_amp_numpy(cache.theta_r, cache.phi_r - yaw_b_ccw)

        a_eff_a = cache.a_complex * gain_a * np.exp(1j * k0 * proj_a)
        a_eff_b = cache.a_complex * gain_b * np.exp(1j * k0 * proj_b)

        # Frequency-dependent phase across baseband offsets f_k: exp(-j 2*pi f_k * tau_l)
        # (Notice carrier phase is already inside cache.a_complex!)
        phase_f = np.exp(-1j * 2.0 * math.pi * cache.tau_s[:, None] * subcarrier_offsets_hz[None, :])
        h_a = (a_eff_a[:, None] * phase_f).sum(axis=0).astype(np.complex64)
        h_b = (a_eff_b[:, None] * phase_f).sum(axis=0).astype(np.complex64)
        return h_a, h_b

    def batch_solve_grid(
        self,
        positions_xy: np.ndarray,
        z_height: float = 0.425,
        pattern: str = "iso",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batch-solve a grid of RX points in a single GPU Sionna RT call (for radio map viz & benchmarks).

        Returns:
            total_power_db: (N,) total received power 10*log10(|sum a_l|^2) at center frequency
            los_mask: (N,) boolean array indicating whether a direct LOS path exists
        """
        # Build a dedicated clean scene for multi-RX batch solving so we don't perturb persistent rx_a/rx_b
        bscene = load_scene(str(self.xml_path))
        bscene.frequency = self.frequency_hz
        bscene.tx_array = self._tx_array_ht5
        bscene.rx_array = PlanarArray(
            num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
            pattern=pattern, polarization="H",
        )
        tx_x, tx_y, tx_z, tx_yaw_cw = self.tx_pose
        bscene.add(Transmitter(
            name="tx_source",
            position=[tx_x, tx_y, tx_z],
            orientation=[-math.radians(tx_yaw_cw), 0.0, 0.0],
        ))
        for idx, (px, py) in enumerate(positions_xy):
            bscene.add(Receiver(name=f"rx_{idx}", position=[float(px), float(py), float(z_height)]))

        paths = self.solver(
            scene=bscene,
            max_depth=self.max_depth,
            samples_per_src=self.samples_per_src,
            synthetic_array=True,
            los=True,
            specular_reflection=True,
            diffuse_reflection=False,
            refraction=self.refraction,
            diffraction=self.diffraction,
        )
        a_np, _ = paths.cir(normalize_delays=False, out_type="numpy")
        # a_np shape: [num_rx, 1, 1, 1, num_paths, 1]
        a_mat = np.asarray(a_np[:, 0, 0, 0, :, 0], dtype=np.complex64)
        h_sum = np.sum(a_mat, axis=1)
        pow_db = 10.0 * np.log10(np.maximum(1e-20, np.abs(h_sum) ** 2))
        inter = np.asarray(paths.interactions.numpy(), dtype=np.int32)
        valid = np.asarray(paths.valid.numpy(), dtype=bool)
        # A path is LOS if valid and all interaction entries == 0
        # inter shape: [max_depth, num_rx, 1, num_paths], valid shape: [num_rx, 1, num_paths]
        is_los_path = valid[:, 0, :] & np.all(inter[:, :, 0, :] == 0, axis=0)
        los_mask = np.any(is_los_path, axis=1)
        return pow_db.astype(np.float32), los_mask
