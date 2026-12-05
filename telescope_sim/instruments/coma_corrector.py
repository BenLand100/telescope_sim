"""Sky-Watcher Quattro / GPU-style 4-element 2\" aplanatic f/4 coma corrector.

Optical prescription optimized for the 200 mm f/4 (800 mm FL) paraboloid primary
using 4 air-spaced spherical elements (N-BK7, Ohara S-FPL51 ED, N-SF2, N-SK16):
  - Magnification: ~1.00x (0.998x across APS-C)
  - Nominal backfocus: 55.0 mm from the M48 camera-side shoulder
  - Clear aperture: 44.0 mm inside a 2\" (50.6 mm OD) barrel
  - Polychromatic (450-656 nm) RMS spot radius: ~1.2 um on-axis, ~6.9 um at
    the 28.3 mm APS-C corner (~10x reduction vs. bare f/4 Newtonian coma).

Local coordinate convention (before mounting in the OTA focuser):
  - Optical axis along ``+z`` (converging beam enters from ``-z`` into L1 at ``z = 0``).
  - L4 rear vertex sits at ``z = stack_length_mm`` (~93.39 mm).
  - M48 camera-side shoulder sits at ``z = shoulder_z_mm = stack_length_mm + rear_recess_mm``.
  - Nominal focal plane sits at ``z = shoulder_z_mm + backfocus_mm``.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from chroma.event import SURFACE_TRANSMIT
from chroma.geometry import Solid

from telescope_sim.geometry.meshes import (
    _conic_sag_and_slope,
    hollow_cylinder_mesh,
    spherical_lens_mesh,
)
from telescope_sim.geometry.train import OpticalTrain
from telescope_sim.geometry.transforms import RigidTransform
from telescope_sim.optics.materials import (
    DEFAULT_WAVELENGTHS,
    make_glass,
    opaque_metal,
    vacuum_lossless,
)
from telescope_sim.optics.surfaces import (
    bare_glass_edge,
    black_anodized_aluminum,
    blackened_glass_edge,
    broadband_ar_coating,
    ideal_absorber,
    ideal_ar_coating,
    matte_black_paint,
    velvet_flocking,
)


@dataclass(frozen=True)
class LensElementSpec:
    """Single spherical lens element in the coma corrector prescription."""

    name: str
    glass: str
    r1_mm: float
    r2_mm: float
    center_thickness_mm: float
    air_gap_after_mm: float = 0.0
    aperture_radius_mm: float = 22.0


# Optimized 4-element GPU-style spherical prescription for 200 mm f/4 (800 mm FL) paraboloid.
# Nominal distance from primary vertex to L1 front vertex: 657.6759 mm.
# Nominal M48 shoulder backfocus: 55.0 mm (L4 rear vertex to focal plane: 57.0 mm).
QUATTRO_GPU_ELEMENTS: Tuple[LensElementSpec, ...] = (
    LensElementSpec(
        name="corrector_l1_nbk7",
        glass="n_bk7",
        r1_mm=47.3019,
        r2_mm=42.5398,
        center_thickness_mm=9.1451,
        air_gap_after_mm=12.0414,
        aperture_radius_mm=22.0,
    ),
    LensElementSpec(
        name="corrector_l2_fpl51",
        glass="fpl51",
        r1_mm=-63.8988,
        r2_mm=-65.1800,
        center_thickness_mm=10.5831,
        air_gap_after_mm=31.1455,
        aperture_radius_mm=22.0,
    ),
    LensElementSpec(
        name="corrector_l3_nsf2",
        glass="n_sf2",
        r1_mm=49.4177,
        r2_mm=41.3545,
        center_thickness_mm=3.0010,
        air_gap_after_mm=23.4633,
        aperture_radius_mm=22.0,
    ),
    LensElementSpec(
        name="corrector_l4_nsk16",
        glass="n_sk16",
        r1_mm=-867.9261,
        r2_mm=-163.0009,
        center_thickness_mm=4.0126,
        air_gap_after_mm=0.0,
        aperture_radius_mm=22.0,
    ),
)

NOMINAL_PRIMARY_TO_L1_MM: float = 657.6759


@dataclass
class ComaCorrectorConfig:
    """Parameterized 2\" 4-element coma corrector configuration (mm)."""

    elements: Tuple[LensElementSpec, ...] = QUATTRO_GPU_ELEMENTS
    nominal_primary_to_l1_mm: float = NOMINAL_PRIMARY_TO_L1_MM

    # Mechanical 2" barrel & cell dimensions
    barrel_outer_diameter: float = 50.6   # slips inside 50.8 mm 2" focuser drawtube
    barrel_inner_diameter: float = 45.0   # clears 44.0 mm lens OD with 0.5 mm radial margin
    front_recess_mm: float = 3.0          # front barrel lip ahead of L1
    rear_recess_mm: float = 2.0           # L4 rear vertex recessed inside M48 shoulder

    # Independently adjustable mounting & spacing parameters
    nominal_backfocus_mm: float = 55.0    # M48 shoulder to nominal focal plane
    backfocus_offset_mm: float = 0.0      # delta backfocus (+ = camera farther from M48)
    insertion_offset_mm: float = 0.0      # + = pushed deeper into drawtube (toward secondary)

    # Optical coatings & mechanical finishes
    ar_coating: str = "broadband"         # "broadband", "ideal", or "uncoated"
    lens_edges: str = "blackened"         # "blackened" or "bare"
    barrel_interior: str = "anodized"     # "anodized", "matte_black", "flocking", or "ideal_absorber"
    include_barrel: bool = True
    include_spacers: bool = True

    # Fine tessellation (~0.6-0.96 mm triangle edges) + smooth vertex normals
    n_rad: int = 36
    n_phi: int = 144
    smooth_normals: bool = True

    @property
    def stack_length_mm(self) -> float:
        """Distance from L1 front vertex to L4 rear vertex."""
        total = 0.0
        for idx, el in enumerate(self.elements):
            total += el.center_thickness_mm
            if idx < len(self.elements) - 1:
                total += el.air_gap_after_mm
        return total

    @property
    def shoulder_z_mm(self) -> float:
        """Local z coordinate of the M48 camera-side shoulder relative to L1 front vertex."""
        return self.stack_length_mm + self.rear_recess_mm

    @property
    def backfocus_mm(self) -> float:
        """Effective M48-shoulder-to-focal-plane distance."""
        return self.nominal_backfocus_mm + self.backfocus_offset_mm

    @property
    def nominal_unfolded_focal_z_mm(self) -> float:
        """Unfolded distance from primary vertex to corrected focal plane."""
        return (
            self.nominal_primary_to_l1_mm
            + self.shoulder_z_mm
            + self.nominal_backfocus_mm
        )


def _make_color(alpha_hex: int, rgb_hex: int) -> int:
    return ((int(alpha_hex) & 0xFF) << 24) | (int(rgb_hex) & 0xFFFFFF)


def _select_ar_surface(cfg: ComaCorrectorConfig, wavelengths: np.ndarray):
    if cfg.ar_coating == "broadband":
        return broadband_ar_coating(wavelengths, name="corrector_bbar")
    if cfg.ar_coating == "ideal":
        return ideal_ar_coating(wavelengths, name="corrector_ideal_ar")
    if cfg.ar_coating == "uncoated":
        return None
    raise ValueError(f"Unknown ar_coating: {cfg.ar_coating!r}")


def _select_edge_surface(cfg: ComaCorrectorConfig, wavelengths: np.ndarray):
    if cfg.lens_edges == "blackened":
        return blackened_glass_edge(wavelengths, name="corrector_black_edge")
    if cfg.lens_edges == "bare":
        return bare_glass_edge(wavelengths, name="corrector_bare_edge")
    if cfg.lens_edges == "ideal_absorber":
        return ideal_absorber(wavelengths, name="corrector_ideal_edge")
    raise ValueError(f"Unknown lens_edges: {cfg.lens_edges!r}")


def _select_barrel_surface(cfg: ComaCorrectorConfig, wavelengths: np.ndarray):
    if cfg.barrel_interior == "anodized":
        return black_anodized_aluminum(wavelengths, name="corrector_barrel_anodized")
    if cfg.barrel_interior == "matte_black":
        return matte_black_paint(wavelengths, name="corrector_barrel_matte")
    if cfg.barrel_interior == "flocking":
        return velvet_flocking(wavelengths, name="corrector_barrel_flocking")
    if cfg.barrel_interior == "ideal_absorber":
        return ideal_absorber(wavelengths, name="corrector_barrel_ideal")
    raise ValueError(f"Unknown barrel_interior: {cfg.barrel_interior!r}")


def add_coma_corrector_to_train(
    train: OpticalTrain,
    config: Optional[ComaCorrectorConfig] = None,
    mount_transform: Optional[RigidTransform] = None,
    ambient_material=None,
) -> List[str]:
    """Build and add the 4-element coma corrector assembly to ``train``.

    Args:
        train: Target ``OpticalTrain``.
        config: ``ComaCorrectorConfig`` (defaults to Quattro/GPU 4-element spec).
        mount_transform: Rigid transform mapping corrector local ``+z`` (with L1
            front vertex at local ``(0, 0, 0)``) into world coordinates.
        ambient_material: Exterior medium (defaults to ``train.ambient_material``).

    Returns:
        List of registered component names added to ``train``.
    """
    cfg = ComaCorrectorConfig() if config is None else config
    wls = train.wavelengths
    vac = train.ambient_material if ambient_material is None else ambient_material
    metal = opaque_metal("corrector_metal", wls)
    ar_surf = _select_ar_surface(cfg, wls)
    edge_surf = _select_edge_surface(cfg, wls)
    barrel_surf = _select_barrel_surface(cfg, wls)

    base_tf = RigidTransform.identity() if mount_transform is None else mount_transform
    added: List[str] = []

    lens_colors_rgb = [0x38BDF8, 0x22D3EE, 0x818CF8, 0x60A5FA]
    z_cursor = 0.0
    rim_intervals: List[Tuple[float, float]] = []

    for idx, el in enumerate(cfg.elements):
        mesh, tags = spherical_lens_mesh(
            aperture_radius=el.aperture_radius_mm,
            r1=el.r1_mm,
            r2=el.r2_mm,
            center_thickness=el.center_thickness_mm,
            n_rad=cfg.n_rad,
            n_phi=cfg.n_phi,
            smooth=cfg.smooth_normals,
        )
        # Per-triangle surface binding: AR (or None for uncoated Fresnel) on faces, blackened on rim
        surfs = np.empty(len(tags), dtype=object)
        face_mask = (tags == "front") | (tags == "back")
        surfs[face_mask] = ar_surf
        surfs[~face_mask] = edge_surf

        rgb = lens_colors_rgb[idx % len(lens_colors_rgb)]
        colors = np.where(
            face_mask,
            np.uint32(_make_color(0x55, rgb)),
            np.uint32(_make_color(0x00, 0x1E293B)),
        )

        glass_mat = make_glass(el.glass, wavelengths=wls, name=f"{el.name}_{el.glass}")
        local_tf = RigidTransform.from_parts(translation=[0.0, 0.0, z_cursor])
        world_tf = base_tf.compose(local_tf)

        train.add_component(
            el.name,
            Solid(mesh, glass_mat, vac, surface=surfs, color=colors),
            transform=world_tf,
            nominal_mask=int(SURFACE_TRANSMIT),
            category="lens",
        )
        added.append(el.name)

        # Track rim z-span for spacer & barrel construction
        r_arr = np.array([el.aperture_radius_mm], dtype=np.float64)
        sag1, _ = _conic_sag_and_slope(r_arr, el.r1_mm, 0.0)
        sag2, _ = _conic_sag_and_slope(r_arr, el.r2_mm, 0.0)
        rim_intervals.append(
            (z_cursor + float(sag1[0]), z_cursor + el.center_thickness_mm + float(sag2[0]))
        )

        z_cursor += el.center_thickness_mm
        if idx < len(cfg.elements) - 1:
            z_cursor += el.air_gap_after_mm

    r_bar_in = 0.5 * cfg.barrel_inner_diameter
    r_bar_out = 0.5 * cfg.barrel_outer_diameter
    r_clear = max(el.aperture_radius_mm for el in cfg.elements)

    # Internal blackened spacer rings between consecutive lens elements
    if cfg.include_spacers:
        for idx in range(len(cfg.elements) - 1):
            z_sp_lo = rim_intervals[idx][1] + 0.15
            z_sp_hi = rim_intervals[idx + 1][0] - 0.15
            if z_sp_hi > z_sp_lo + 0.2:
                sp_mesh = hollow_cylinder_mesh(
                    r_clear + 0.05,
                    r_bar_in - 0.05,
                    z_sp_lo,
                    z_sp_hi,
                    n_phi=72,
                )
                sp_name = f"corrector_spacer_{idx}"
                train.add_component(
                    sp_name,
                    Solid(
                        sp_mesh,
                        metal,
                        vac,
                        surface=barrel_surf,
                        color=_make_color(0xCC, 0x1F2937),
                    ),
                    transform=base_tf,
                    category="focuser",
                )
                added.append(sp_name)

    # 2" outer barrel + front retaining baffle lip + rear M48 shoulder flange
    if cfg.include_barrel:
        z_bar_min = min(0.0, rim_intervals[0][0]) - cfg.front_recess_mm
        z_bar_max = cfg.shoulder_z_mm
        bar_mesh = hollow_cylinder_mesh(
            r_bar_in,
            r_bar_out,
            z_bar_min,
            z_bar_max,
            n_phi=72,
        )
        train.add_component(
            "corrector_barrel",
            Solid(
                bar_mesh,
                metal,
                vac,
                surface=barrel_surf,
                color=_make_color(0xCC, 0x334155),
            ),
            transform=base_tf,
            category="focuser",
        )
        added.append("corrector_barrel")

        # Front retaining ring sealing the small radial gap between L1 rim and barrel ID
        front_lip_mesh = hollow_cylinder_mesh(
            r_clear + 0.05,
            r_bar_in - 0.05,
            z_bar_min,
            min(0.0, rim_intervals[0][0]) - 0.15,
            n_phi=72,
        )
        train.add_component(
            "corrector_front_lip",
            Solid(
                front_lip_mesh,
                metal,
                vac,
                surface=barrel_surf,
                color=_make_color(0xCC, 0x1E293B),
            ),
            transform=base_tf,
            category="focuser",
        )
        added.append("corrector_front_lip")

        # Rear M48 shoulder stop flange
        rear_flange_mesh = hollow_cylinder_mesh(
            r_clear + 0.05,
            r_bar_out + 2.5,
            z_bar_max - 1.5,
            z_bar_max,
            n_phi=72,
        )
        train.add_component(
            "corrector_m48_flange",
            Solid(
                rear_flange_mesh,
                metal,
                vac,
                surface=barrel_surf,
                color=_make_color(0xBB, 0x475569),
            ),
            transform=base_tf,
            category="focuser",
        )
        added.append("corrector_m48_flange")

    return added
