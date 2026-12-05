"""ZWO 7x2" Electronic Filter Wheel (EFW) + Antlia LRGB Dark & 4.5 nm EDGE SHO filters.

Includes the adjustable flocked M48 spacer tube (17.5 mm nominal) between the
coma corrector's M48 shoulder and the EFW front port:
  - Adjustable M48 spacer: 17.5 mm optical length, 46 mm clear bore, velvet-flocked interior.
  - ZWO 7x2" EFW: 20.0 mm optical path thickness, M54 ports (50 mm clear bore),
    2" M48x0.75 mounted filter cell (45.0 mm clear aperture, 2.0 mm fused-silica substrate).
  - Antlia 7-filter set (plus "open" empty slot):
      * LRGB Dark series (OD4.5 blocking, >=96-97.5% peak T):
          L (390-710 nm), R (595-705 nm), G (495-605 nm), B (410-505 nm)
      * 4.5 nm EDGE narrowband (OD5 blocking, ~90% peak T, f/3+ capable):
          SII (671.6 nm), Ha (656.3 nm), OIII (500.7 nm)

Local coordinate convention (before mounting on the OTA focuser):
  - Optical axis along ``+z`` (beam enters from ``-z``).
  - Spacer front (coma-corrector M48 shoulder) sits at ``z = 0.0``.
  - EFW front face sits at ``z = spacer_length_mm`` (default 17.5 mm).
  - EFW rear face (camera Ogma Z'Tilter flange) sits at
    ``z = spacer_length_mm + efw_thickness_mm`` (default 37.5 mm).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from chroma.event import SURFACE_TRANSMIT
from chroma.geometry import Solid

from telescope_sim.geometry.meshes import (
    cylinder_mesh,
    hollow_cylinder_mesh,
    optical_flat_mesh,
)
from telescope_sim.geometry.train import OpticalTrain
from telescope_sim.geometry.transforms import RigidTransform
from telescope_sim.optics.materials import (
    DEFAULT_WAVELENGTHS,
    GLASS_CATALOG,
    make_glass,
    opaque_metal,
    sellmeier_n,
)
from telescope_sim.optics.surfaces import (
    bandpass_transmission_curve,
    bare_glass_edge,
    black_anodized_aluminum,
    blackened_glass_edge,
    broadband_ar_coating,
    ideal_absorber,
    ideal_ar_coating,
    interference_filter_surface,
    matte_black_paint,
    velvet_flocking,
)


@dataclass(frozen=True)
class FilterSpec:
    """Optical specification for a single dielectric interference filter."""

    name: str
    label: str
    is_narrowband: bool
    low_nm: Optional[float] = None
    high_nm: Optional[float] = None
    center_nm: Optional[float] = None
    fwhm_nm: Optional[float] = None
    peak_transmission: float = 0.97
    od_blocking: float = 4.5
    edge_width_nm: float = 2.0
    supergaussian_order: int = 4
    n_eff: float = 2.05
    coating_absorption: float = 0.015
    substrate_glass: str = "fused_silica"
    thickness_mm: float = 2.0
    clear_aperture_mm: float = 45.0
    color_rgb_hex: int = 0xC084FC

    def transmission(
        self, wavelengths_nm: np.ndarray, aoi_deg: float = 0.0
    ) -> np.ndarray:
        """Evaluate filter transmission curve at ``aoi_deg``."""
        return bandpass_transmission_curve(
            wavelengths_nm,
            low_nm=self.low_nm,
            high_nm=self.high_nm,
            center_nm=self.center_nm,
            fwhm_nm=self.fwhm_nm,
            peak_transmission=self.peak_transmission,
            od_blocking=self.od_blocking,
            edge_width_nm=self.edge_width_nm,
            supergaussian_order=self.supergaussian_order,
            aoi_deg=aoi_deg,
            n_eff=self.n_eff,
        )

    @property
    def focus_shift_mm(self) -> float:
        """Paraxial glass focus shift ``t * (1 - 1/n)`` at characteristic wavelength."""
        spec = GLASS_CATALOG[self.substrate_glass.lower()]
        lam = self.center_nm if self.center_nm is not None else 550.0
        n_val = float(sellmeier_n(np.array([lam]), spec.B, spec.C)[0])
        return self.thickness_mm * (1.0 - 1.0 / n_val)


# Antlia LRGB Dark series + Antlia 4.5 nm EDGE SHO (2" mounted, 2.0 mm quartz, 45 mm CA)
ANTLIA_FILTER_SET: Dict[str, FilterSpec] = {
    "L": FilterSpec(
        name="L",
        label="Antlia Dark L (390-710 nm)",
        is_narrowband=False,
        low_nm=390.0,
        high_nm=710.0,
        peak_transmission=0.975,
        od_blocking=4.5,
        edge_width_nm=2.0,
        color_rgb_hex=0xE2E8F0,
    ),
    "R": FilterSpec(
        name="R",
        label="Antlia Dark R (595-705 nm)",
        is_narrowband=False,
        low_nm=595.0,
        high_nm=705.0,
        peak_transmission=0.975,
        od_blocking=4.5,
        edge_width_nm=2.0,
        color_rgb_hex=0xEF4444,
    ),
    "G": FilterSpec(
        name="G",
        label="Antlia Dark G (495-605 nm)",
        is_narrowband=False,
        low_nm=495.0,
        high_nm=605.0,
        peak_transmission=0.975,
        od_blocking=4.5,
        edge_width_nm=2.0,
        color_rgb_hex=0x22C55E,
    ),
    "B": FilterSpec(
        name="B",
        label="Antlia Dark B (410-505 nm)",
        is_narrowband=False,
        low_nm=410.0,
        high_nm=505.0,
        peak_transmission=0.960,
        od_blocking=4.5,
        edge_width_nm=2.0,
        color_rgb_hex=0x3B82F6,
    ),
    "SII": FilterSpec(
        name="SII",
        label="Antlia 4.5nm EDGE SII (671.6 nm)",
        is_narrowband=True,
        center_nm=671.6,
        fwhm_nm=4.5,
        peak_transmission=0.90,
        od_blocking=5.0,
        supergaussian_order=4,
        color_rgb_hex=0xDC2626,
    ),
    "Ha": FilterSpec(
        name="Ha",
        label="Antlia 4.5nm EDGE Ha (656.3 nm)",
        is_narrowband=True,
        center_nm=656.3,
        fwhm_nm=4.5,
        peak_transmission=0.90,
        od_blocking=5.0,
        supergaussian_order=4,
        color_rgb_hex=0xF43F5E,
    ),
    "OIII": FilterSpec(
        name="OIII",
        label="Antlia 4.5nm EDGE OIII (500.7 nm)",
        is_narrowband=True,
        center_nm=500.7,
        fwhm_nm=4.5,
        peak_transmission=0.90,
        od_blocking=5.0,
        supergaussian_order=4,
        color_rgb_hex=0x06B6D4,
    ),
}

# Canonical case-insensitive lookup aliases
_FILTER_ALIASES: Dict[str, str] = {
    "l": "L",
    "lum": "L",
    "luminance": "L",
    "r": "R",
    "red": "R",
    "g": "G",
    "green": "G",
    "b": "B",
    "blue": "B",
    "s": "SII",
    "s2": "SII",
    "sii": "SII",
    "h": "Ha",
    "ha": "Ha",
    "halpha": "Ha",
    "h_alpha": "Ha",
    "o": "OIII",
    "o3": "OIII",
    "oiii": "OIII",
    "open": "open",
    "none": "open",
    "empty": "open",
}


def resolve_filter_name(name: str) -> str:
    """Normalize a filter slot name to ``L/R/G/B/SII/Ha/OIII/open``."""
    key = name.strip().lower().replace("-", "").replace(" ", "")
    if key not in _FILTER_ALIASES:
        valid = ", ".join(list(ANTLIA_FILTER_SET.keys()) + ["open"])
        raise ValueError(f"Unknown filter slot {name!r}; expected one of: {valid}")
    return _FILTER_ALIASES[key]


def recommended_wavelengths_for_filter(filter_name: str) -> np.ndarray:
    """Return a wavelength table fine enough to resolve the selected filter.

    Uses a 0.5 nm grid across 350..750 nm for 4.5 nm EDGE narrowband filters
    (9 samples across FWHM) and ``DEFAULT_WAVELENGTHS`` (1 nm, 300..1000 nm)
    for broadband LRGB Dark or open slots.
    """
    canon = resolve_filter_name(filter_name)
    if canon != "open" and ANTLIA_FILTER_SET[canon].is_narrowband:
        return np.arange(350.0, 750.5, 0.5, dtype=np.float32)
    return DEFAULT_WAVELENGTHS.copy()


@dataclass
class EFWConfig:
    """Parameterized ZWO 7x2\" EFW + adjustable flocked M48 spacer configuration (mm)."""

    # --- Active filter slot ---
    active_filter: str = "L"              # "L", "R", "G", "B", "SII", "Ha", "OIII", or "open"
    filter_rear_ar: str = "broadband"     # "broadband", "ideal", or "uncoated"
    filter_edge: str = "blackened"        # "blackened", "bare", or "ideal_absorber"

    # --- ZWO 7x2" EFW housing geometry ---
    efw_thickness_mm: float = 20.0        # optical path consumption (ZWO 7x2" EFW)
    port_bore_diameter_mm: float = 50.0   # M54 clear port opening
    filter_clear_aperture_mm: float = 45.0  # 2" mounted Antlia M48x0.75 cell CA
    filter_cell_height_mm: float = 5.0    # 2" mounted filter cell height
    filter_center_offset_mm: float = 10.0 # filter center z inside the 20 mm EFW
    include_housing: bool = True
    include_wheel_body: bool = True       # external off-axis wheel housing lobe
    efw_interior: str = "anodized"        # "anodized", "matte_black", "flocking", "ideal_absorber"

    # --- Adjustable M48 spacer tube (coma corrector M48 shoulder -> EFW front) ---
    include_spacer: bool = True
    spacer_length_mm: float = 17.5        # adjustable M48 tube set to 17.5 mm
    spacer_inner_diameter_mm: float = 46.0  # M48 clear bore
    spacer_outer_diameter_mm: float = 54.0
    spacer_interior: str = "flocking"     # flocked on the inside!

    @property
    def canonical_filter(self) -> str:
        return resolve_filter_name(self.active_filter)

    @property
    def active_filter_spec(self) -> Optional[FilterSpec]:
        canon = self.canonical_filter
        return None if canon == "open" else ANTLIA_FILTER_SET[canon]

    @property
    def total_length_mm(self) -> float:
        """Total optical-axis length from spacer front (M48 shoulder) to EFW rear."""
        return (self.spacer_length_mm if self.include_spacer else 0.0) + self.efw_thickness_mm

    @property
    def filter_focus_shift_mm(self) -> float:
        """Paraxial focus shift ``t * (1 - 1/n)`` from the active filter substrate."""
        spec = self.active_filter_spec
        return 0.0 if spec is None else spec.focus_shift_mm


def _make_color(alpha_hex: int, rgb_hex: int) -> int:
    return ((int(alpha_hex) & 0xFF) << 24) | (int(rgb_hex) & 0xFFFFFF)


def _select_mech_surface(kind: str, wavelengths: np.ndarray, prefix: str):
    if kind == "flocking":
        return velvet_flocking(wavelengths, name=f"{prefix}_flocking")
    if kind == "anodized":
        return black_anodized_aluminum(wavelengths, name=f"{prefix}_anodized")
    if kind == "matte_black":
        return matte_black_paint(wavelengths, name=f"{prefix}_matte")
    if kind == "ideal_absorber":
        return ideal_absorber(wavelengths, name=f"{prefix}_ideal")
    raise ValueError(f"Unknown interior surface {kind!r}")


def _select_filter_rear_ar(cfg: EFWConfig, wavelengths: np.ndarray):
    if cfg.filter_rear_ar == "broadband":
        return broadband_ar_coating(wavelengths, name="efw_filter_rear_bbar")
    if cfg.filter_rear_ar == "ideal":
        return ideal_ar_coating(wavelengths, name="efw_filter_rear_ideal_ar")
    if cfg.filter_rear_ar == "uncoated":
        return None
    raise ValueError(f"Unknown filter_rear_ar: {cfg.filter_rear_ar!r}")


def _select_filter_edge(cfg: EFWConfig, wavelengths: np.ndarray):
    if cfg.filter_edge == "blackened":
        return blackened_glass_edge(wavelengths, name="efw_filter_black_edge")
    if cfg.filter_edge == "bare":
        return bare_glass_edge(wavelengths, name="efw_filter_bare_edge")
    if cfg.filter_edge == "ideal_absorber":
        return ideal_absorber(wavelengths, name="efw_filter_ideal_edge")
    raise ValueError(f"Unknown filter_edge: {cfg.filter_edge!r}")


def add_efw_to_train(
    train: OpticalTrain,
    config: Optional[EFWConfig] = None,
    mount_transform: Optional[RigidTransform] = None,
    ambient_material=None,
) -> List[str]:
    """Build and add the flocked M48 spacer + ZWO 7x2\" EFW + active Antlia filter.

    Args:
        train: Target ``OpticalTrain``.
        config: ``EFWConfig`` (defaults to 17.5 mm flocked M48 spacer + ZWO 7x2\" EFW
            with Antlia Dark ``L`` active).
        mount_transform: Rigid transform mapping local ``+z`` (spacer front at
            ``z = 0``) into world coordinates.
        ambient_material: Exterior medium (defaults to ``train.ambient_material``).

    Returns:
        List of registered component names added to ``train``.
    """
    cfg = EFWConfig() if config is None else config
    wls = train.wavelengths
    vac = train.ambient_material if ambient_material is None else ambient_material
    metal = opaque_metal("efw_metal", wls)
    spacer_surf = _select_mech_surface(cfg.spacer_interior, wls, "m48_spacer")
    efw_surf = _select_mech_surface(cfg.efw_interior, wls, "efw")

    base_tf = RigidTransform.identity() if mount_transform is None else mount_transform
    added: List[str] = []

    z_efw_start = 0.0

    # --- 1. Adjustable M48 spacer tube (flocked on the inside) ---
    if cfg.include_spacer and cfg.spacer_length_mm > 0.0:
        r_sp_in = 0.5 * cfg.spacer_inner_diameter_mm
        r_sp_out = 0.5 * cfg.spacer_outer_diameter_mm
        sp_mesh = hollow_cylinder_mesh(
            r_sp_in, r_sp_out, 0.0, cfg.spacer_length_mm, n_phi=72
        )
        train.add_component(
            "m48_spacer_tube",
            Solid(
                sp_mesh,
                metal,
                vac,
                surface=spacer_surf,
                color=_make_color(0x22, 0x1E293B),
            ),
            transform=base_tf,
            category="focuser",
        )
        added.append("m48_spacer_tube")
        z_efw_start = cfg.spacer_length_mm

    z_efw_end = z_efw_start + cfg.efw_thickness_mm
    z_filt_center = z_efw_start + cfg.filter_center_offset_mm
    r_port = 0.5 * cfg.port_bore_diameter_mm
    r_ca = 0.5 * cfg.filter_clear_aperture_mm

    # --- 2. ZWO 7x2" EFW housing, M54 throat & 2" M48 filter cell ---
    if cfg.include_housing:
        # Coaxial optical throat (M54 clear bore -> outer boss)
        r_boss_out = 34.0
        throat_mesh = hollow_cylinder_mesh(
            r_port, r_boss_out, z_efw_start, z_efw_end, n_phi=72
        )
        train.add_component(
            "efw_housing_throat",
            Solid(
                throat_mesh,
                metal,
                vac,
                surface=efw_surf,
                color=_make_color(0x22, 0x334155),
            ),
            transform=base_tf,
            category="efw",
        )
        added.append("efw_housing_throat")

        # 2" M48x0.75 mounted filter cell ring (45 mm clear aperture)
        z_cell_lo = z_filt_center - 0.5 * cfg.filter_cell_height_mm
        z_cell_hi = z_filt_center + 0.5 * cfg.filter_cell_height_mm
        cell_mesh = hollow_cylinder_mesh(
            r_ca + 0.05, r_port - 0.05, z_cell_lo, z_cell_hi, n_phi=72
        )
        train.add_component(
            "efw_filter_cell",
            Solid(
                cell_mesh,
                metal,
                vac,
                surface=efw_surf,
                color=_make_color(0x11, 0x1F2937),
            ),
            transform=base_tf,
            category="efw",
        )
        added.append("efw_filter_cell")

        # External off-axis 7x2" wheel housing lobe (strictly outside optical bore)
        if cfg.include_wheel_body:
            lobe_r = 65.0
            lobe_mesh = cylinder_mesh(lobe_r, z_efw_start, z_efw_end, n_phi=72)
            lobe_tf = base_tf.compose(
                RigidTransform.from_parts(translation=[0.0, -(r_boss_out + lobe_r - 1.0), 0.0])
            )
            train.add_component(
                "efw_wheel_body",
                Solid(
                    lobe_mesh,
                    metal,
                    vac,
                    surface=efw_surf,
                    color=_make_color(0x11, 0x262D38),
                ),
                transform=lobe_tf,
                category="efw",
            )
            added.append("efw_wheel_body")

    # --- 3. Active Antlia filter optical substrate (omitted when slot == "open") ---
    spec = cfg.active_filter_spec
    if spec is not None:
        z_f_lo = z_filt_center - 0.5 * spec.thickness_mm
        z_f_hi = z_filt_center + 0.5 * spec.thickness_mm
        f_mesh, f_tags = optical_flat_mesh(r_ca, z_f_lo, z_f_hi, n_phi=96)

        front_surf = interference_filter_surface(
            name=f"antlia_{spec.name}_coating",
            wavelengths=wls,
            low_nm=spec.low_nm,
            high_nm=spec.high_nm,
            center_nm=spec.center_nm,
            fwhm_nm=spec.fwhm_nm,
            peak_transmission=spec.peak_transmission,
            od_blocking=spec.od_blocking,
            edge_width_nm=spec.edge_width_nm,
            supergaussian_order=spec.supergaussian_order,
            n_eff=spec.n_eff,
            coating_absorption=spec.coating_absorption,
        )
        rear_surf = _select_filter_rear_ar(cfg, wls)
        edge_surf = _select_filter_edge(cfg, wls)

        f_surfs = np.empty(len(f_tags), dtype=object)
        f_surfs[f_tags == "front"] = front_surf
        f_surfs[f_tags == "back"] = rear_surf
        f_surfs[f_tags == "rim"] = edge_surf

        f_colors = np.where(
            (f_tags == "front") | (f_tags == "back"),
            np.uint32(_make_color(0x55, spec.color_rgb_hex)),
            np.uint32(_make_color(0x00, 0x1E293B)),
        )

        f_mat = make_glass(
            spec.substrate_glass,
            wavelengths=wls,
            name=f"efw_filter_{spec.name}_{spec.substrate_glass}",
        )
        comp_name = f"efw_filter_{spec.name}"
        train.add_component(
            comp_name,
            Solid(f_mesh, f_mat, vac, surface=f_surfs, color=f_colors),
            transform=base_tf,
            nominal_mask=int(SURFACE_TRANSMIT),
            category="filter",
        )
        added.append(comp_name)

    return added
