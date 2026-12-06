"""Sky-Watcher Quattro 200P (8" f/4 Imaging Newtonian) OTA model.

Coordinate convention (Chroma native units: mm, ns, nm):
  - Primary mirror optical axis along ``+z`` (starlight enters from ``+z`` toward ``-z``).
  - Primary mirror vertex at ``(0, 0, 0)``.
  - Secondary mirror at ``z = z_secondary = focal_length - focal_plane_x`` tilted 45 deg
    to reflect the converging ``+z`` beam along ``+x`` into the 2" focuser.
  - Focal plane centered at ``(focal_plane_x + focal_plane_offset_mm, 0, z_secondary)``
    with local focal-plane coordinates ``(u, v) = (z - z_secondary, y)``.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from chroma.event import REFLECT_SPECULAR, SURFACE_DETECT
from chroma.geometry import Solid

from telescope_sim.geometry.meshes import (
    box_mesh,
    cylinder_mesh,
    disk_mesh,
    elliptical_mirror_mesh,
    hollow_cylinder_arc_mesh,
    hollow_cylinder_mesh,
    knife_edge_baffle_mesh,
    paraboloid_mirror_mesh,
    rect_plane_mesh,
    spider_vanes_mesh,
)
from telescope_sim.geometry.train import OpticalTrain
from telescope_sim.geometry.transforms import RigidTransform, rotation_x, rotation_y, rotation_z
from telescope_sim.instruments.camera import (
    ASI2600MMConfig,
    add_camera_to_train,
)
from telescope_sim.instruments.coma_corrector import (
    ComaCorrectorConfig,
    add_coma_corrector_to_train,
)
from telescope_sim.instruments.filter_wheel import (
    EFWConfig,
    add_efw_to_train,
)
from telescope_sim.optics.materials import (
    DEFAULT_WAVELENGTHS,
    borosilicate,
    opaque_metal,
    vacuum_lossless,
)
from telescope_sim.optics.surfaces import (
    bare_glass_edge,
    black_anodized_aluminum,
    blackened_glass_edge,
    ideal_absorber,
    ideal_detector,
    ideal_mirror,
    matte_black_paint,
    raq_mirror_coating,
    velvet_flocking,
)


@dataclass
class Quattro200PConfig:
    """Parameterized Sky-Watcher Quattro 200P 8\" f/4 Imaging Newtonian specs (mm)."""

    # --- Primary mirror ---
    primary_clear_diameter: float = 200.0
    primary_outer_diameter: float = 205.0
    focal_length: float = 800.0
    primary_thickness: float = 25.0
    primary_n_rad: int = 48
    primary_n_phi: int = 256
    smooth_normals: bool = True

    # --- Secondary mirror & CNC spider stem ---
    secondary_minor_axis: float = 70.0
    secondary_thickness: float = 12.0
    secondary_bevel_width: float = 0.5
    secondary_offset_mm: float = 4.375  # away from focuser (-x) & toward primary (-z)
    secondary_holder_radius: float = 12.5  # 25 mm diameter stem
    secondary_holder_length: Optional[float] = None  # None => span from secondary back to spider hub (~90-100 mm)

    # --- Machined 4-vane spider ---
    include_spider: bool = True
    spider_n_vanes: int = 4
    spider_thickness: float = 2.5
    spider_height: float = 20.0
    spider_front_recess_mm: float = 30.0  # distance from tube_z_max to front edge of vanes
    spider_angle_offset_deg: float = 0.0  # 0 deg => vanes along +/-X, +/-Y

    # --- OTA tube & baffles ---
    include_tube: bool = True
    tube_inner_diameter: float = 235.0
    tube_wall_thickness: float = 1.5
    tube_z_min: float = -55.0
    tube_z_max: float = 690.0
    include_baffles: bool = True
    n_baffles: int = 6
    baffle_inner_diameter: float = 214.0
    include_front_ring: bool = True
    front_ring_inner_diameter: float = 216.0
    include_mirror_clips: bool = True
    mirror_clip_overhang: float = 3.0
    include_primary_mask: bool = True
    primary_mask_inner_diameter: float = 192.0  # masks clips & outer 4 mm primary rim
    primary_mask_thickness: float = 2.0
    rear_light_seal: bool = True

    # --- Optional 12" flocked lens hood / dew shield (default ON) ---
    include_lens_hood: bool = True
    lens_hood_length_mm: float = 304.8  # 12 inches past front of OTA tube
    lens_hood_wall_thickness: float = 2.5
    lens_hood_interior: str = "flocking"  # "flocking", "matte_black", or "ideal_absorber"

    # --- 2" Focuser & drawtube (Sky-Watcher 2" Linear Power geometry) ---
    include_focuser: bool = True
    focal_plane_x: float = 258.0  # distance from optical axis to nominal bare focus (z_sec = 542 mm)
    drawtube_inner_diameter: float = 50.8
    drawtube_outer_diameter: float = 55.0
    drawtube_length: float = 85.0
    # Drawtube back (camera-side) shoulder at travel=0 is 180 mm from axis (~61 mm above
    # the 238 mm OD tube wall; at travel=0 drawtube extends inward to x=95 mm into the OTA,
    # while at ~31 mm travel with the 4-element CC it clears the OTA wall cleanly).
    drawtube_base_shoulder_x: float = 180.0
    focuser_travel_mm: float = 25.0  # +x outward travel from racked-in position

    # --- Optional 2" 4-element coma corrector, ZWO 7x2" EFW, and ASI2600MM camera ---
    coma_corrector: Optional[ComaCorrectorConfig] = None
    filter_wheel: Optional[EFWConfig] = None
    camera: Optional[ASI2600MMConfig] = None

    # --- Focal plane detector ---
    focal_plane_offset_mm: float = 0.0  # defocus along +x relative to nominal focus
    detector_width_u: float = 23.5      # along z (APS-C width)
    detector_height_v: float = 15.7     # along y (APS-C height)

    # --- Optional mechanical misalignments / collimation perturbations (all 0.0 = nominal) ---
    primary_tilt_x_arcmin: float = 0.0       # primary mirror tilt about +x (shifts beam along -v)
    primary_tilt_y_arcmin: float = 0.0       # primary mirror tilt about +y (shifts beam along +u)
    secondary_z_error_mm: float = 0.0        # axial z-offset error of secondary mirror (+z = toward front)
    secondary_tilt_x_arcmin: float = 0.0     # secondary mirror tilt about +x
    secondary_tilt_y_arcmin: float = 0.0     # secondary mirror tilt about +y
    imaging_train_shift_u_mm: float = 0.0    # lateral shift of drawtube+CC+EFW+camera along +z (+u)
    imaging_train_shift_v_mm: float = 0.0    # lateral shift of drawtube+CC+EFW+camera along +y (+v)
    imaging_train_tilt_u_arcmin: float = 0.0 # tilt of drawtube+CC+EFW+camera about +y (pivoting at drawtube shoulder)
    imaging_train_tilt_v_arcmin: float = 0.0 # tilt of drawtube+CC+EFW+camera about +z (pivoting at drawtube shoulder)

    # --- Surface / coating presets ---
    mirror_coating: str = "raq"            # "raq" or "ideal"
    tube_interior: str = "matte_black"     # "matte_black", "flocking", or "ideal_absorber"
    mirror_edges: str = "matte_black"      # "matte_black", "blackened", or "bare"

    # --- Visualization (Chroma 0xAARRGGBB where AA=0x00 is opaque, 0xFF is transparent) ---
    tube_alpha_hex: int = 0xCC  # ~20% opaque in Chroma viewer so internal optics are visible

    @property
    def z_secondary(self) -> float:
        return self.focal_length - self.focal_plane_x

    @property
    def drawtube_x_max(self) -> float:
        return self.drawtube_base_shoulder_x + self.focuser_travel_mm

    @property
    def drawtube_x_min(self) -> float:
        return self.drawtube_x_max - self.drawtube_length

    @property
    def corrector_shoulder_x(self) -> Optional[float]:
        if self.coma_corrector is None:
            return None
        return self.drawtube_x_max - self.coma_corrector.insertion_offset_mm

    @property
    def corrector_front_x(self) -> Optional[float]:
        if self.coma_corrector is None:
            return None
        return self.corrector_shoulder_x - self.coma_corrector.shoulder_z_mm

    @property
    def tube_outer_diameter(self) -> float:
        return self.tube_inner_diameter + 2.0 * self.tube_wall_thickness

    @property
    def lens_hood_z_min(self) -> float:
        return self.tube_z_max + (4.0 if self.include_front_ring else 0.0)

    @property
    def lens_hood_z_max(self) -> float:
        if self.include_tube and self.include_lens_hood:
            return self.lens_hood_z_min + self.lens_hood_length_mm
        return self.tube_z_max

    @property
    def total_glass_focus_shift_mm(self) -> float:
        """Combined paraxial focus shift from active EFW filter + camera AR window."""
        shift = 0.0
        if self.filter_wheel is not None:
            shift += self.filter_wheel.filter_focus_shift_mm
        if self.camera is not None:
            shift += self.camera.window_focus_shift_mm
        return shift

    @property
    def efw_front_x(self) -> Optional[float]:
        if self.filter_wheel is None:
            return None
        if self.coma_corrector is not None:
            return self.corrector_shoulder_x
        return self.drawtube_x_max

    @property
    def camera_flange_x(self) -> Optional[float]:
        if self.camera is None:
            return None
        if self.filter_wheel is not None:
            return self.efw_front_x + self.filter_wheel.total_length_mm + self.focal_plane_offset_mm
        if self.coma_corrector is not None:
            return (
                self.corrector_shoulder_x
                + self.coma_corrector.backfocus_mm
                - self.camera.flange_focal_distance_mm
                + self.focal_plane_offset_mm
            )
        return self.focal_plane_x - self.camera.flange_focal_distance_mm + self.focal_plane_offset_mm

    @property
    def detector_x(self) -> float:
        if self.camera is not None:
            return self.camera_flange_x + self.camera.flange_focal_distance_mm
        if self.coma_corrector is not None:
            return (
                self.corrector_shoulder_x
                + self.coma_corrector.backfocus_mm
                + self.focal_plane_offset_mm
            )
        return self.focal_plane_x + self.focal_plane_offset_mm

    @classmethod
    def with_coma_corrector(
        cls,
        corrector: Optional[ComaCorrectorConfig] = None,
        **kwargs,
    ) -> "Quattro200PConfig":
        """Build a ``Quattro200PConfig`` with the 4-element coma corrector at nominal focus."""
        cc = ComaCorrectorConfig() if corrector is None else corrector
        focal_length = kwargs.get("focal_length", 800.0)
        focal_plane_x = kwargs.get("focal_plane_x", 258.0)
        base_shoulder = kwargs.get("drawtube_base_shoulder_x", 180.0)
        if "focuser_travel_mm" not in kwargs:
            z_sec = focal_length - focal_plane_x
            x_l1 = cc.nominal_primary_to_l1_mm - z_sec
            x_shoulder = x_l1 + cc.shoulder_z_mm
            kwargs["focuser_travel_mm"] = (x_shoulder + cc.insertion_offset_mm) - base_shoulder
        return cls(coma_corrector=cc, **kwargs)

    @classmethod
    def with_imaging_train(
        cls,
        active_filter: str = "L",
        corrector: Optional[ComaCorrectorConfig] = None,
        filter_wheel: Optional[EFWConfig] = None,
        camera: Optional[ASI2600MMConfig] = None,
        auto_focus: bool = True,
        **kwargs,
    ) -> "Quattro200PConfig":
        """Build the complete Quattro 200P imaging train at nominal focus.

        Assembles: 12" flocked lens hood (default ON) + 4-element coma corrector +
        17.5 mm flocked M48 spacer + ZWO 7x2" EFW (Antlia LRGB Dark / 4.5 nm EDGE SHO) +
        ZWO ASI2600MM Pro + zero-backfocus Ogma Z'Tilter.
        """
        cc = ComaCorrectorConfig() if corrector is None else corrector
        efw = EFWConfig(active_filter=active_filter) if filter_wheel is None else filter_wheel
        cam = ASI2600MMConfig() if camera is None else camera

        focal_length = kwargs.get("focal_length", 800.0)
        focal_plane_x = kwargs.get("focal_plane_x", 258.0)
        base_shoulder = kwargs.get("drawtube_base_shoulder_x", 180.0)
        if "focuser_travel_mm" not in kwargs:
            z_sec = focal_length - focal_plane_x
            x_l1 = cc.nominal_primary_to_l1_mm - z_sec
            x_shoulder = x_l1 + cc.shoulder_z_mm
            # Mechanical stack from M48 shoulder to sensor vs nominal 55.0 mm backfocus
            mech_bf = efw.total_length_mm + cam.flange_focal_distance_mm
            glass_shift = efw.filter_focus_shift_mm + cam.window_focus_shift_mm
            # Paraxial glass shift pushes focus outward by +glass_shift; if mech_bf == 55.0 mm,
            # racking focuser outward by +(glass_shift - (mech_bf - nominal_bf)) lands at best focus.
            delta_travel = (
                (glass_shift - (mech_bf - cc.nominal_backfocus_mm))
                if auto_focus
                else 0.0
            )
            kwargs["focuser_travel_mm"] = (
                (x_shoulder + cc.insertion_offset_mm) - base_shoulder + delta_travel
            )
        return cls(
            coma_corrector=cc,
            filter_wheel=efw,
            camera=cam,
            detector_width_u=cam.sensor_width_mm,
            detector_height_v=cam.sensor_height_mm,
            **kwargs,
        )

    @property
    def entrance_pupil_z(self) -> float:
        return self.lens_hood_z_max + 20.0

    @property
    def f_number(self) -> float:
        return self.focal_length / self.primary_clear_diameter


def _select_mirror_surface(cfg: Quattro200PConfig, wavelengths: np.ndarray):
    if cfg.mirror_coating == "ideal":
        return ideal_mirror(wavelengths)
    if cfg.mirror_coating == "raq":
        return raq_mirror_coating(wavelengths)
    raise ValueError(f"Unknown mirror_coating: {cfg.mirror_coating!r}")


def _select_tube_surface(cfg: Quattro200PConfig, wavelengths: np.ndarray):
    if cfg.tube_interior == "matte_black":
        return matte_black_paint(wavelengths)
    if cfg.tube_interior == "flocking":
        return velvet_flocking(wavelengths)
    if cfg.tube_interior == "ideal_absorber":
        return ideal_absorber(wavelengths)
    raise ValueError(f"Unknown tube_interior: {cfg.tube_interior!r}")


def _select_edge_surface(cfg: Quattro200PConfig, wavelengths: np.ndarray):
    if cfg.mirror_edges == "matte_black":
        return matte_black_paint(wavelengths, name="mirror_edge_matte_black")
    if cfg.mirror_edges == "blackened":
        return blackened_glass_edge(wavelengths)
    if cfg.mirror_edges == "bare":
        return bare_glass_edge(wavelengths)
    raise ValueError(f"Unknown mirror_edges: {cfg.mirror_edges!r}")


def _select_hood_surface(cfg: Quattro200PConfig, wavelengths: np.ndarray):
    if cfg.tube_interior == "ideal_absorber" or cfg.lens_hood_interior == "ideal_absorber":
        return ideal_absorber(wavelengths, name="lens_hood_ideal")
    if cfg.lens_hood_interior == "flocking":
        return velvet_flocking(wavelengths, name="lens_hood_flocking")
    if cfg.lens_hood_interior == "matte_black":
        return matte_black_paint(wavelengths, name="lens_hood_matte")
    raise ValueError(f"Unknown lens_hood_interior: {cfg.lens_hood_interior!r}")


def _make_color(alpha_hex: int, rgb_hex: int) -> int:
    return ((int(alpha_hex) & 0xFF) << 24) | (int(rgb_hex) & 0xFFFFFF)


def build_quattro200p(
    config: Optional[Quattro200PConfig] = None,
    wavelengths: Optional[np.ndarray] = None,
    build_bvh: bool = False,
) -> OpticalTrain:
    """Assemble the Sky-Watcher Quattro 200P OTA into a composable OpticalTrain."""
    cfg = Quattro200PConfig() if config is None else config
    wls = DEFAULT_WAVELENGTHS if wavelengths is None else np.asarray(wavelengths, dtype=np.float32)

    vac = vacuum_lossless(wls)
    glass = borosilicate(wls)
    metal = opaque_metal("ota_metal", wls)

    mirror_surf = _select_mirror_surface(cfg, wls)
    tube_surf = _select_tube_surface(cfg, wls)
    edge_surf = _select_edge_surface(cfg, wls)
    anodized_surf = (
        ideal_absorber(wls, name="ideal_anodized")
        if cfg.tube_interior == "ideal_absorber"
        else black_anodized_aluminum(wls)
    )
    det_surf = ideal_detector(wls)

    train = OpticalTrain(ambient_material=vac, wavelengths=wls)
    z_sec = cfg.z_secondary
    r_tube_in = 0.5 * cfg.tube_inner_diameter
    r_tube_out = r_tube_in + cfg.tube_wall_thickness

    # --- 1. Primary mirror ---
    prim_mesh, prim_tags = paraboloid_mirror_mesh(
        clear_radius=0.5 * cfg.primary_clear_diameter,
        focal_length=cfg.focal_length,
        outer_radius=0.5 * cfg.primary_outer_diameter,
        center_thickness=cfg.primary_thickness,
        n_rad=cfg.primary_n_rad,
        n_phi=cfg.primary_n_phi,
        smooth=cfg.smooth_normals,
    )
    prim_surfs = np.where(prim_tags == "face", mirror_surf, edge_surf)
    prim_colors = np.where(
        prim_tags == "face",
        np.uint32(_make_color(0x00, 0xA8D8FF)),
        np.uint32(_make_color(0x00, 0x4A6070)),
    )
    prim_rot = rotation_y(np.deg2rad(cfg.primary_tilt_y_arcmin / 60.0)) @ rotation_x(
        np.deg2rad(cfg.primary_tilt_x_arcmin / 60.0)
    )
    train.add_component(
        "primary_mirror",
        Solid(prim_mesh, glass, vac, surface=prim_surfs, color=prim_colors),
        transform=RigidTransform(prim_rot.astype(np.float32), np.zeros(3, dtype=np.float32)),
        nominal_mask=int(REFLECT_SPECULAR),
        category="mirror",
    )

    # --- 2. Secondary mirror (45 deg reflecting +z -> +x, with geometric offset) ---
    sec_mesh, sec_tags = elliptical_mirror_mesh(
        minor_axis=cfg.secondary_minor_axis,
        thickness=cfg.secondary_thickness,
        bevel_width=cfg.secondary_bevel_width,
    )
    sec_surfs = np.where(sec_tags == "face", mirror_surf, edge_surf)
    sec_colors = np.where(
        sec_tags == "face",
        np.uint32(_make_color(0x00, 0xA8D8FF)),
        np.uint32(_make_color(0x00, 0x4A6070)),
    )
    # R_y(+135 deg) rotates local +z normal to (+1/sqrt(2), 0, -1/sqrt(2))
    sec_tilt = rotation_y(np.deg2rad(cfg.secondary_tilt_y_arcmin / 60.0)) @ rotation_x(
        np.deg2rad(cfg.secondary_tilt_x_arcmin / 60.0)
    )
    sec_rot = (sec_tilt @ rotation_y(3.0 * np.pi / 4.0)).astype(np.float32)
    sec_disp = np.array(
        [
            -cfg.secondary_offset_mm,
            0.0,
            z_sec - cfg.secondary_offset_mm + cfg.secondary_z_error_mm,
        ],
        dtype=np.float32,
    )
    train.add_component(
        "secondary_mirror",
        Solid(sec_mesh, glass, vac, surface=sec_surfs, color=sec_colors),
        transform=RigidTransform(sec_rot, sec_disp),
        nominal_mask=int(REFLECT_SPECULAR),
        category="mirror",
    )

    # --- 3. Secondary holder stem & machined 4-vane spider ---
    if cfg.include_spider:
        vane_z_max = cfg.tube_z_max - cfg.spider_front_recess_mm
        vane_z_center = vane_z_max - 0.5 * cfg.spider_height
        # Back face of 45-deg sheared secondary reaches z_sec + thickness*sqrt(2) + r_holder
        holder_z_min = z_sec + cfg.secondary_thickness * np.sqrt(2.0) + cfg.secondary_holder_radius + 0.5
        if cfg.secondary_holder_length is None:
            holder_z_max = max(vane_z_max, holder_z_min + 10.0)
        else:
            holder_z_max = holder_z_min + cfg.secondary_holder_length
        holder_mesh = cylinder_mesh(
            radius=cfg.secondary_holder_radius,
            z_min=holder_z_min,
            z_max=holder_z_max,
            n_phi=48,
        )
        train.add_component(
            "secondary_holder",
            Solid(holder_mesh, metal, vac, surface=anodized_surf, color=_make_color(0x00, 0x353A42)),
            category="spider",
        )

        vane_mesh = spider_vanes_mesh(
            inner_radius=cfg.secondary_holder_radius - 1.0,
            outer_radius=r_tube_in,
            thickness=cfg.spider_thickness,
            height=cfg.spider_height,
            z_center=vane_z_center,
            n_vanes=cfg.spider_n_vanes,
            angle_offset_rad=np.deg2rad(cfg.spider_angle_offset_deg),
        )
        train.add_component(
            "spider_vanes",
            Solid(vane_mesh, metal, vac, surface=anodized_surf, color=_make_color(0x00, 0x48505C)),
            category="spider",
        )

    # --- 4. Primary mirror clips (3 clips at 120 deg intervals) ---
    if cfg.include_mirror_clips:
        r_clear = 0.5 * cfg.primary_clear_diameter
        r_outer = 0.5 * cfg.primary_outer_diameter
        z_edge = (r_clear * r_clear) / (4.0 * cfg.focal_length)
        clip_rad_len = (r_outer - r_clear) + cfg.mirror_clip_overhang + 4.0
        clip_r_mid = r_clear - cfg.mirror_clip_overhang + 0.5 * clip_rad_len
        clip_width = 12.0
        clip_height = 3.0
        clip_z = z_edge + 0.5 * clip_height + 0.3

        for idx in range(3):
            ang = np.deg2rad(30.0 + idx * 120.0)
            c_m = box_mesh(clip_rad_len, clip_width, clip_height, center=(clip_r_mid, 0.0, clip_z))
            c, s = np.cos(ang), np.sin(ang)
            vx, vy = c_m.vertices[:, 0].copy(), c_m.vertices[:, 1].copy()
            c_m.vertices[:, 0] = c * vx - s * vy
            c_m.vertices[:, 1] = s * vx + c * vy
            train.add_component(
                f"mirror_clip_{idx}",
                Solid(c_m, metal, vac, surface=anodized_surf, color=_make_color(0x00, 0x2A2A2E)),
                category="mechanical",
            )

    # --- 4b. Primary mirror aperture mask (sits above clips & primary bevel) ---
    if cfg.include_primary_mask:
        r_clear = 0.5 * cfg.primary_clear_diameter
        z_edge = (r_clear * r_clear) / (4.0 * cfg.focal_length)
        mask_z_min = z_edge + 3.6  # clears the 3 mm clips sitting at z_edge + 0.3..3.3 mm
        mask_z_max = mask_z_min + cfg.primary_mask_thickness
        mask_r_in = 0.5 * cfg.primary_mask_inner_diameter
        mask_r_out = min(0.5 * cfg.primary_outer_diameter + 4.0, r_tube_in - 0.5)
        mask_mesh = hollow_cylinder_mesh(mask_r_in, mask_r_out, mask_z_min, mask_z_max, n_phi=128)
        train.add_component(
            "primary_mirror_mask",
            Solid(mask_mesh, metal, vac, surface=tube_surf, color=_make_color(0x00, 0x181C22)),
            category="baffle",
        )

    # --- 5. OTA Tube with focuser side port, baffles, front ring, rear seal ---
    if cfg.include_tube:
        tube_color = _make_color(cfg.tube_alpha_hex, 0x263242)
        r_port = 0.5 * cfg.drawtube_outer_diameter + 3.0
        z_port_lo = z_sec - r_port
        z_port_hi = z_sec + r_port
        phi_port = float(np.arcsin(min(r_port / r_tube_in, 0.95)))

        # Lower tube (below focuser port)
        train.add_component(
            "ota_tube_lower",
            Solid(
                hollow_cylinder_mesh(r_tube_in, r_tube_out, cfg.tube_z_min, z_port_lo, n_phi=96),
                metal, vac, surface=tube_surf, color=tube_color,
            ),
            category="tube",
        )
        # Middle slotted tube (around focuser port)
        train.add_component(
            "ota_tube_port_band",
            Solid(
                hollow_cylinder_arc_mesh(
                    r_tube_in, r_tube_out, z_port_lo, z_port_hi,
                    phi_start=phi_port, phi_end=2.0 * np.pi - phi_port, n_phi=84,
                ),
                metal, vac, surface=tube_surf, color=tube_color,
            ),
            category="tube",
        )
        # Upper tube (above focuser port)
        train.add_component(
            "ota_tube_upper",
            Solid(
                hollow_cylinder_mesh(r_tube_in, r_tube_out, z_port_hi, cfg.tube_z_max, n_phi=96),
                metal, vac, surface=tube_surf, color=tube_color,
            ),
            category="tube",
        )

        # Front aperture ring
        if cfg.include_front_ring:
            r_front_in = 0.5 * cfg.front_ring_inner_diameter
            train.add_component(
                "front_aperture_ring",
                Solid(
                    hollow_cylinder_mesh(
                        r_front_in, r_tube_out + 4.0,
                        cfg.tube_z_max - 4.0, cfg.tube_z_max + 4.0, n_phi=96,
                    ),
                    metal, vac, surface=anodized_surf, color=_make_color(0x00, 0xC8D0D8),
                ),
                category="baffle",
            )

        # Optional 12" flocked lens hood / dew shield (ID = OTA tube OD, default ON)
        if cfg.include_lens_hood and cfg.lens_hood_length_mm > 0.0:
            r_hood_in = r_tube_out
            r_hood_out = r_hood_in + cfg.lens_hood_wall_thickness
            hood_surf = _select_hood_surface(cfg, wls)
            hood_color = _make_color(cfg.tube_alpha_hex, 0x1A222E)
            train.add_component(
                "lens_hood",
                Solid(
                    hollow_cylinder_mesh(
                        r_hood_in, r_hood_out,
                        cfg.lens_hood_z_min, cfg.lens_hood_z_max, n_phi=96,
                    ),
                    metal, vac, surface=hood_surf, color=hood_color,
                ),
                category="hood",
            )

        # Internal knife-edge baffles along the main tube (between primary and focuser port)
        if cfg.include_baffles and cfg.n_baffles > 0:
            r_baf_in = 0.5 * cfg.baffle_inner_diameter
            z_baffles = np.linspace(45.0, z_port_lo - 25.0, cfg.n_baffles)
            for idx, zb in enumerate(z_baffles):
                train.add_component(
                    f"baffle_{idx}",
                    Solid(
                        knife_edge_baffle_mesh(r_baf_in, r_tube_in - 0.1, float(zb), n_phi=96),
                        metal, vac, surface=tube_surf, color=_make_color(0x55, 0x1E242C),
                    ),
                    category="baffle",
                )

        # Rear primary-cell cap (closed light seal vs. open ring)
        if cfg.rear_light_seal:
            rear_mesh = cylinder_mesh(r_tube_out, cfg.tube_z_min - 3.0, cfg.tube_z_min, n_phi=96)
            train.add_component(
                "rear_light_seal",
                Solid(rear_mesh, metal, vac, surface=tube_surf, color=_make_color(0x66, 0x202630)),
                category="mechanical",
            )
        else:
            rear_ring = hollow_cylinder_mesh(
                0.5 * cfg.primary_outer_diameter + 3.0, r_tube_out,
                cfg.tube_z_min - 3.0, cfg.tube_z_min, n_phi=96,
            )
            train.add_component(
                "rear_cell_ring",
                Solid(rear_ring, metal, vac, surface=tube_surf, color=_make_color(0x44, 0x28303A)),
                category="mechanical",
            )

    # --- 6. 2" Focuser housing & movable drawtube (axis along +x at z = z_sec) ---
    train_y = cfg.imaging_train_shift_v_mm
    train_z = z_sec + cfg.imaging_train_shift_u_mm
    # Rigid-body tilt of the imaging train (drawtube + CC + EFW + camera) pivoting at
    # the compression-ring / drawtube shoulder plane (x_pivot = drawtube_x_max).
    tilt_u_rad = np.deg2rad(cfg.imaging_train_tilt_u_arcmin / 60.0)
    tilt_v_rad = np.deg2rad(cfg.imaging_train_tilt_v_arcmin / 60.0)
    train_tilt_rot = (rotation_z(tilt_v_rad) @ rotation_y(tilt_u_rad)).astype(np.float32)
    train_pivot = np.array([cfg.drawtube_x_max, train_y, train_z], dtype=np.float32)
    train_tilt_tf = RigidTransform(
        rotation=train_tilt_rot,
        translation=(train_pivot - train_tilt_rot @ train_pivot).astype(np.float32),
    )

    if cfg.include_focuser:
        # Rotate local +z cylinder to align with +x: R_y(+90 deg) maps +z -> +x
        rot_z_to_x = rotation_y(0.5 * np.pi)
        foc_origin = np.array([0.0, 0.0, z_sec], dtype=np.float32)
        dt_origin = np.array([0.0, train_y, train_z], dtype=np.float32)

        r_dt_in = 0.5 * cfg.drawtube_inner_diameter
        r_dt_out = 0.5 * cfg.drawtube_outer_diameter

        # Outer focuser base housing sealing the port on the OTA wall
        housing_x_min = r_tube_in - 1.0
        housing_x_max = cfg.drawtube_base_shoulder_x - 2.0
        housing_mesh = hollow_cylinder_mesh(
            r_dt_out + 0.5, r_dt_out + 14.0, housing_x_min, housing_x_max, n_phi=64
        )
        train.add_component(
            "focuser_housing",
            Solid(housing_mesh, metal, vac, surface=anodized_surf, color=_make_color(0xCC, 0x3A4452)),
            transform=RigidTransform(rot_z_to_x, foc_origin),
            category="focuser",
        )

        # Movable 2" drawtube (protrudes inward when focuser_travel_mm is small)
        dt_mesh = hollow_cylinder_mesh(
            r_dt_in, r_dt_out, cfg.drawtube_x_min, cfg.drawtube_x_max, n_phi=64
        )
        train.add_component(
            "focuser_drawtube",
            Solid(dt_mesh, metal, vac, surface=anodized_surf, color=_make_color(0xCC, 0x526070)),
            transform=train_tilt_tf.compose(RigidTransform(rot_z_to_x, dt_origin)),
            category="focuser",
        )

    # --- 6b. Optional 2" 4-element coma corrector ---
    rot_z_to_x = rotation_y(0.5 * np.pi)
    if cfg.coma_corrector is not None:
        cc_origin = np.array([cfg.corrector_front_x, train_y, train_z], dtype=np.float32)
        add_coma_corrector_to_train(
            train,
            config=cfg.coma_corrector,
            mount_transform=train_tilt_tf.compose(RigidTransform(rot_z_to_x, cc_origin)),
            ambient_material=vac,
        )

    # --- 6c. Optional flocked M48 spacer + ZWO 7x2" EFW + Antlia filter ---
    if cfg.filter_wheel is not None:
        efw_origin = np.array([cfg.efw_front_x, train_y, train_z], dtype=np.float32)
        add_efw_to_train(
            train,
            config=cfg.filter_wheel,
            mount_transform=train_tilt_tf.compose(RigidTransform(rot_z_to_x, efw_origin)),
            ambient_material=vac,
        )

    # --- 7. Camera (ZWO ASI2600MM + Ogma Z'Tilter) or bare focal-plane detector ---
    if cfg.camera is not None:
        cam_origin = np.array([cfg.camera_flange_x, train_y, train_z], dtype=np.float32)
        add_camera_to_train(
            train,
            config=cfg.camera,
            mount_transform=train_tilt_tf.compose(RigidTransform(rot_z_to_x, cam_origin)),
            ambient_material=vac,
        )
    else:
        # Local rect_plane_mesh has width along local x, height along local y, normal +z.
        # Under R_y(-90 deg): local +z -> -x (facing incoming light from secondary),
        # local +x -> +z (so detector u = z - z_sec!), local +y -> +y (v = y!).
        det_rot = rotation_y(-0.5 * np.pi)
        det_disp = np.array([cfg.detector_x, train_y, train_z], dtype=np.float32)
        det_mesh = rect_plane_mesh(cfg.detector_width_u, cfg.detector_height_v, z=0.0, normal_sign=1)
        train.add_component(
            "focal_plane",
            Solid(det_mesh, vac, vac, surface=det_surf, color=_make_color(0x00, 0xFF6B35)),
            transform=train_tilt_tf.compose(RigidTransform(det_rot, det_disp)),
            nominal_mask=int(SURFACE_DETECT),
            is_detector=True,
            category="detector",
        )

    if build_bvh:
        train.build(update_bvh_cache=False)

    return train
