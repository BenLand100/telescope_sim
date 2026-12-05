"""ZWO ASI2600MM Pro mono APS-C camera + Ogma Z'Tilter model.

Target reference specs:
  - Sensor: Sony IMX571 mono APS-C active area 23.5 x 15.7 mm (28.3 mm diagonal),
    6248 x 4176 pixels (3.76 um pitch), ~91% peak QE, realistic silicon reflectivity
    for capturing sensor-to-window and sensor-to-filter ghosts.
  - Protective window: D60 x 2.0 mm AR-coated fused-silica window.
  - Front plate: Ogma Z'Tilter replacing the stock 5 mm ZWO tilt plate with
    zero added backfocus (maintaining the 17.5 mm flange focal distance) and
    optional sensor tilt adjustment.
  - Camera body: 90 mm OD cylindrical housing with anodized internal sensor chamber.

Local coordinate convention (before mounting on the OTA focuser/EFW):
  - Optical axis along ``+z`` (converging beam enters from ``-z``).
  - Front M54 mounting flange (front face of Ogma Z'Tilter) sits at ``z = 0.0``.
  - Active silicon sensor plane sits at ``z = flange_focal_distance_mm`` (17.5 mm).
  - Under ``R_y(+90 deg)`` mounting onto the ``+x`` focuser axis, local ``x`` maps
    to ``-z`` (detector ``u``) and local ``y`` maps to ``+y`` (detector ``v``).
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from chroma.event import SURFACE_DETECT, SURFACE_TRANSMIT
from chroma.geometry import Solid

from telescope_sim.geometry.meshes import (
    cylinder_mesh,
    hollow_cylinder_mesh,
    optical_flat_mesh,
    rect_plane_mesh,
)
from telescope_sim.geometry.train import OpticalTrain
from telescope_sim.geometry.transforms import RigidTransform, rotation_x, rotation_y
from telescope_sim.optics.materials import (
    make_glass,
    opaque_metal,
    sellmeier_n,
    GLASS_CATALOG,
)
from telescope_sim.optics.surfaces import (
    bare_glass_edge,
    black_anodized_aluminum,
    blackened_glass_edge,
    broadband_ar_coating,
    ideal_absorber,
    ideal_ar_coating,
    ideal_detector,
    matte_black_paint,
    silicon_sensor,
    velvet_flocking,
)


@dataclass
class ASI2600MMConfig:
    """Parameterized ZWO ASI2600MM Pro + Ogma Z'Tilter configuration (mm)."""

    # --- Active sensor (Sony IMX571 mono APS-C) ---
    sensor_width_mm: float = 23.5
    sensor_height_mm: float = 15.7
    n_pixels_u: int = 6248
    n_pixels_v: int = 4176
    pixel_pitch_um: float = 3.76
    sensor_surface: str = "silicon"       # "silicon" or "ideal"
    sensor_peak_qe: float = 0.91
    sensor_specular_reflectivity: float = 0.08
    sensor_diffuse_reflectivity: float = 0.01

    # --- Flange focal distance & Ogma Z'Tilter (zero added backfocus) ---
    flange_focal_distance_mm: float = 17.5
    include_tilter: bool = True
    tilter_thickness_mm: float = 5.0      # occupies z=0..5 mm (replaces ZWO 5 mm plate)
    tilter_bore_diameter_mm: float = 50.0 # M54 clear bore
    tilt_u_arcmin: float = 0.0            # optional sensor tilt along u (arcmin)
    tilt_v_arcmin: float = 0.0            # optional sensor tilt along v (arcmin)

    # --- Protective AR window (D60 x 2.0 mm) ---
    include_window: bool = True
    window_diameter_mm: float = 60.0
    window_thickness_mm: float = 2.0
    window_front_z_mm: float = 8.5        # front surface z; leaves 7.0 mm gap to sensor
    window_glass: str = "fused_silica"
    window_ar_coating: str = "broadband"  # "broadband", "ideal", or "uncoated"
    window_edge: str = "blackened"        # "blackened", "bare", or "ideal_absorber"

    # --- Camera body & internal sensor chamber ---
    include_body: bool = True
    body_outer_diameter_mm: float = 90.0
    body_length_mm: float = 78.0          # behind the 5 mm front tilter
    chamber_interior: str = "anodized"    # "anodized", "matte_black", "flocking", "ideal_absorber"

    @property
    def window_focus_shift_mm(self) -> float:
        """Paraxial focus shift ``t * (1 - 1/n)`` at 550 nm from the AR window."""
        if not self.include_window:
            return 0.0
        spec = GLASS_CATALOG[self.window_glass.lower()]
        n550 = float(sellmeier_n(np.array([550.0]), spec.B, spec.C)[0])
        return self.window_thickness_mm * (1.0 - 1.0 / n550)


def _make_color(alpha_hex: int, rgb_hex: int) -> int:
    return ((int(alpha_hex) & 0xFF) << 24) | (int(rgb_hex) & 0xFFFFFF)


def _select_window_ar(cfg: ASI2600MMConfig, wavelengths: np.ndarray):
    if cfg.window_ar_coating == "broadband":
        return broadband_ar_coating(wavelengths, name="camera_window_bbar")
    if cfg.window_ar_coating == "ideal":
        return ideal_ar_coating(wavelengths, name="camera_window_ideal_ar")
    if cfg.window_ar_coating == "uncoated":
        return None
    raise ValueError(f"Unknown window_ar_coating: {cfg.window_ar_coating!r}")


def _select_window_edge(cfg: ASI2600MMConfig, wavelengths: np.ndarray):
    if cfg.window_edge == "blackened":
        return blackened_glass_edge(wavelengths, name="camera_window_black_edge")
    if cfg.window_edge == "bare":
        return bare_glass_edge(wavelengths, name="camera_window_bare_edge")
    if cfg.window_edge == "ideal_absorber":
        return ideal_absorber(wavelengths, name="camera_window_ideal_edge")
    raise ValueError(f"Unknown window_edge: {cfg.window_edge!r}")


def _select_chamber_surface(cfg: ASI2600MMConfig, wavelengths: np.ndarray):
    if cfg.chamber_interior == "anodized":
        return black_anodized_aluminum(wavelengths, name="camera_chamber_anodized")
    if cfg.chamber_interior == "matte_black":
        return matte_black_paint(wavelengths, name="camera_chamber_matte")
    if cfg.chamber_interior == "flocking":
        return velvet_flocking(wavelengths, name="camera_chamber_flocking")
    if cfg.chamber_interior == "ideal_absorber":
        return ideal_absorber(wavelengths, name="camera_chamber_ideal")
    raise ValueError(f"Unknown chamber_interior: {cfg.chamber_interior!r}")


def _select_sensor_surface(cfg: ASI2600MMConfig, wavelengths: np.ndarray):
    if cfg.sensor_surface == "silicon":
        return silicon_sensor(
            wavelengths,
            peak_qe=cfg.sensor_peak_qe,
            specular_reflectivity=cfg.sensor_specular_reflectivity,
            diffuse_reflectivity=cfg.sensor_diffuse_reflectivity,
            name="imx571_silicon_sensor",
        )
    if cfg.sensor_surface == "ideal":
        return ideal_detector(wavelengths, name="imx571_ideal_detector")
    raise ValueError(f"Unknown sensor_surface: {cfg.sensor_surface!r}")


def _tilt_transform(cfg: ASI2600MMConfig) -> RigidTransform:
    """Small-angle sensor/camera tilt pivoted at the sensor center."""
    if abs(cfg.tilt_u_arcmin) < 1e-12 and abs(cfg.tilt_v_arcmin) < 1e-12:
        return RigidTransform.identity()
    ang_u = np.deg2rad(cfg.tilt_u_arcmin / 60.0)
    ang_v = np.deg2rad(cfg.tilt_v_arcmin / 60.0)
    rot = rotation_x(ang_v) @ rotation_y(ang_u)
    pivot = np.array([0.0, 0.0, cfg.flange_focal_distance_mm], dtype=np.float32)
    disp = pivot - (rot @ pivot)
    return RigidTransform(rot, disp)


def add_camera_to_train(
    train: OpticalTrain,
    config: Optional[ASI2600MMConfig] = None,
    mount_transform: Optional[RigidTransform] = None,
    ambient_material=None,
) -> List[str]:
    """Build and add the ZWO ASI2600MM Pro + Ogma Z'Tilter assembly to ``train``.

    Args:
        train: Target ``OpticalTrain``.
        config: ``ASI2600MMConfig`` (defaults to ASI2600MM Pro + Ogma Z'Tilter).
        mount_transform: Rigid transform mapping camera local ``+z`` (with front
            flange at local ``z = 0``) into world coordinates.
        ambient_material: Exterior medium (defaults to ``train.ambient_material``).

    Returns:
        List of registered component names added to ``train``.
    """
    cfg = ASI2600MMConfig() if config is None else config
    wls = train.wavelengths
    vac = train.ambient_material if ambient_material is None else ambient_material
    metal = opaque_metal("camera_metal", wls)
    chamber_surf = _select_chamber_surface(cfg, wls)
    sensor_surf = _select_sensor_surface(cfg, wls)

    base_tf = RigidTransform.identity() if mount_transform is None else mount_transform
    tilted_tf = base_tf.compose(_tilt_transform(cfg))
    added: List[str] = []

    r_body = 0.5 * cfg.body_outer_diameter_mm
    r_bore = 0.5 * cfg.tilter_bore_diameter_mm
    r_win = 0.5 * cfg.window_diameter_mm

    # --- 1. Ogma Z'Tilter front plate (z = 0 .. tilter_thickness_mm, zero added backfocus) ---
    if cfg.include_tilter:
        tilter_mesh = hollow_cylinder_mesh(
            r_bore, r_body, 0.0, cfg.tilter_thickness_mm, n_phi=72
        )
        train.add_component(
            "camera_ogma_tilter",
            Solid(
                tilter_mesh,
                metal,
                vac,
                surface=chamber_surf,
                color=_make_color(0x11, 0x262C36),
            ),
            transform=base_tf,
            category="camera",
        )
        added.append("camera_ogma_tilter")

    # --- 2. Protective D60 x 2 mm AR-coated window ---
    win_z_min = cfg.window_front_z_mm
    win_z_max = win_z_min + cfg.window_thickness_mm
    if cfg.include_window:
        win_mesh, win_tags = optical_flat_mesh(r_win, win_z_min, win_z_max, n_phi=96)
        ar_surf = _select_window_ar(cfg, wls)
        edge_surf = _select_window_edge(cfg, wls)
        face_mask = (win_tags == "front") | (win_tags == "back")
        win_surfs = np.empty(len(win_tags), dtype=object)
        win_surfs[face_mask] = ar_surf
        win_surfs[~face_mask] = edge_surf
        win_colors = np.where(
            face_mask,
            np.uint32(_make_color(0x66, 0x67E8F9)),
            np.uint32(_make_color(0x00, 0x1E293B)),
        )
        win_mat = make_glass(cfg.window_glass, wavelengths=wls, name="camera_window_glass")
        train.add_component(
            "camera_window",
            Solid(win_mesh, win_mat, vac, surface=win_surfs, color=win_colors),
            transform=tilted_tf,
            nominal_mask=int(SURFACE_TRANSMIT),
            category="window",
        )
        added.append("camera_window")

    # --- 3. Camera body & anodized internal sensor chamber ---
    if cfg.include_body:
        z_body_start = cfg.tilter_thickness_mm if cfg.include_tilter else 0.0
        z_sensor = cfg.flange_focal_distance_mm
        z_body_end = z_body_start + cfg.body_length_mm

        # Front throat wall between tilter and window (clears window clear aperture)
        r_throat_in = min(r_bore + 2.0, r_win - 2.0)
        if win_z_min > z_body_start + 0.1:
            throat_mesh = hollow_cylinder_mesh(
                r_throat_in, r_body, z_body_start, win_z_min - 0.05, n_phi=72
            )
            train.add_component(
                "camera_front_throat",
                Solid(
                    throat_mesh,
                    metal,
                    vac,
                    surface=chamber_surf,
                    color=_make_color(0x22, 0xB91C1C),
                ),
                transform=tilted_tf,
                category="camera",
            )
            added.append("camera_front_throat")

        # Window bezel wall surrounding the D60 window rim
        bezel_mesh = hollow_cylinder_mesh(
            r_win + 0.15, r_body, win_z_min - 0.05, win_z_max + 0.05, n_phi=72
        )
        train.add_component(
            "camera_window_bezel",
            Solid(
                bezel_mesh,
                metal,
                vac,
                surface=chamber_surf,
                color=_make_color(0x22, 0xB91C1C),
            ),
            transform=tilted_tf,
            category="camera",
        )
        added.append("camera_window_bezel")

        # Internal anodized sensor chamber wall between window and sensor PCB
        r_chamber_in = 22.0  # 44 mm ID well clears the 28.3 mm APS-C diagonal
        if z_sensor > win_z_max + 0.2:
            chamber_mesh = hollow_cylinder_mesh(
                r_chamber_in, r_body, win_z_max + 0.05, z_sensor + 0.3, n_phi=72
            )
            train.add_component(
                "camera_sensor_chamber",
                Solid(
                    chamber_mesh,
                    metal,
                    vac,
                    surface=chamber_surf,
                    color=_make_color(0x22, 0xDC2626),
                ),
                transform=tilted_tf,
                category="camera",
            )
            added.append("camera_sensor_chamber")

        # Solid opaque sensor backing & rear ZWO red camera body (seals rear light)
        rear_body_mesh = cylinder_mesh(r_body, z_sensor + 0.3, z_body_end, n_phi=72)
        train.add_component(
            "camera_body",
            Solid(
                rear_body_mesh,
                metal,
                vac,
                surface=chamber_surf,
                color=_make_color(0x11, 0xDC2626),
            ),
            transform=tilted_tf,
            category="camera",
        )
        added.append("camera_body")

    # --- 4. Active Sony IMX571 mono APS-C sensor plane ---
    # Local rect_plane_mesh with normal_sign=-1 faces -z (incoming light).
    sensor_mesh = rect_plane_mesh(
        cfg.sensor_width_mm,
        cfg.sensor_height_mm,
        z=cfg.flange_focal_distance_mm,
        normal_sign=-1,
    )
    train.add_component(
        "focal_plane",
        Solid(
            sensor_mesh,
            vac,
            vac,
            surface=sensor_surf,
            color=_make_color(0x00, 0xFF6B35),
        ),
        transform=tilted_tf,
        nominal_mask=int(SURFACE_DETECT),
        is_detector=True,
        category="detector",
    )
    added.append("focal_plane")

    return added
