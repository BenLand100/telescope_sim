"""Surface coating and mechanical finish library for Chroma."""

from typing import Optional

import numpy as np
from chroma.geometry import DichroicProps, Surface

from telescope_sim.optics.materials import DEFAULT_WAVELENGTHS


def _resolve_wls(wavelengths: Optional[np.ndarray]) -> np.ndarray:
    if wavelengths is None:
        return DEFAULT_WAVELENGTHS
    return np.asarray(wavelengths, dtype=np.float32)


def raq_mirror_coating(
    wavelengths: Optional[np.ndarray] = None,
    peak_reflectivity: float = 0.94,
    diffuse_scatter: float = 0.002,
    name: str = "raq_mirror",
) -> Surface:
    """Sky-Watcher RAQ (enhanced Al + SiO2 overcoat) ~94% mirror coating.

    Models realistic spectral roll-off below 380 nm and around the 820 nm
    aluminum interband absorption dip, plus small micro-roughness diffuse scatter.
    """
    wls = _resolve_wls(wavelengths)
    w = wls.astype(np.float64)

    # Smooth spectral shape peaking at peak_reflectivity across 420-680 nm
    uv_roll = 1.0 - 0.14 * np.exp(-((np.maximum(w, 250.0) - 300.0) / 55.0) ** 2)
    al_dip = 1.0 - 0.09 * np.exp(-((w - 825.0) / 65.0) ** 2)
    r_spec = np.clip(peak_reflectivity * uv_roll * al_dip, 0.0, 1.0 - diffuse_scatter)
    r_diff = np.full_like(r_spec, diffuse_scatter)
    absorb = np.clip(1.0 - r_spec - r_diff, 0.0, 1.0)

    surf = Surface(name)
    surf.set("reflect_specular", r_spec.astype(np.float32), wavelengths=wls)
    surf.set("reflect_diffuse", r_diff.astype(np.float32), wavelengths=wls)
    surf.set("absorb", absorb.astype(np.float32), wavelengths=wls)
    surf.set("detect", 0.0, wavelengths=wls)
    return surf


def ideal_mirror(
    wavelengths: Optional[np.ndarray] = None,
    name: str = "ideal_mirror",
) -> Surface:
    """Lossless 100% specular reflector for geometric verification."""
    wls = _resolve_wls(wavelengths)
    surf = Surface(name)
    surf.set("reflect_specular", 1.0, wavelengths=wls)
    surf.set("reflect_diffuse", 0.0, wavelengths=wls)
    surf.set("absorb", 0.0, wavelengths=wls)
    surf.set("detect", 0.0, wavelengths=wls)
    return surf


def broadband_ar_coating(
    wavelengths: Optional[np.ndarray] = None,
    r_min: float = 0.003,
    r_edge: float = 0.015,
    name: str = "bbar_coating",
) -> Surface:
    """Transmissive broadband anti-reflection coating (Chroma SURFACE_DICHROIC).

    Uses ``model=3, transmissive=1`` so Chroma applies pure Snell refraction
    without double-counting uncoated Fresnel reflection.
    """
    wls = _resolve_wls(wavelengths)
    w = wls.astype(np.float64)

    # Low reflection in 420-680 nm, rising outside the passband
    band_dist = np.maximum(0.0, np.maximum(420.0 - w, w - 680.0))
    r0 = r_min + (r_edge - r_min) * (1.0 - np.exp(-((band_dist / 90.0) ** 2)))

    angles_deg = np.array([0.0, 15.0, 30.0, 45.0, 60.0], dtype=np.float64)
    angles_rad = np.deg2rad(angles_deg).astype(np.float32)

    reflect_tables = []
    transmit_tables = []
    for deg in angles_deg:
        # Modest increase in AR reflection at steep AOI
        aoi_boost = 0.04 * (deg / 60.0) ** 3
        r = np.clip(r0 + aoi_boost, 0.0, 1.0)
        t = np.clip(1.0 - r, 0.0, 1.0)
        reflect_tables.append(np.column_stack([wls, r]).astype(np.float32))
        transmit_tables.append(np.column_stack([wls, t]).astype(np.float32))

    surf = Surface(name, model=3)
    surf.transmissive = 1
    surf.dichroic_props = DichroicProps(angles_rad, reflect_tables, transmit_tables)
    return surf


def ideal_ar_coating(
    wavelengths: Optional[np.ndarray] = None,
    name: str = "ideal_ar",
) -> Surface:
    """Lossless 100% transmissive AR coating (R=0, T=1) with Snell refraction."""
    wls = _resolve_wls(wavelengths)
    r_tbl = [np.column_stack([wls, np.zeros_like(wls)]).astype(np.float32)]
    t_tbl = [np.column_stack([wls, np.ones_like(wls)]).astype(np.float32)]
    surf = Surface(name, model=3)
    surf.transmissive = 1
    surf.dichroic_props = DichroicProps([0.0], r_tbl, t_tbl)
    return surf


def _make_opaque_mechanical(
    name: str,
    diffuse: float,
    specular: float,
    wavelengths: Optional[np.ndarray] = None,
) -> Surface:
    wls = _resolve_wls(wavelengths)
    absorb = max(0.0, 1.0 - diffuse - specular)
    surf = Surface(name)
    surf.set("reflect_diffuse", diffuse, wavelengths=wls)
    surf.set("reflect_specular", specular, wavelengths=wls)
    surf.set("absorb", absorb, wavelengths=wls)
    surf.set("detect", 0.0, wavelengths=wls)
    return surf


def matte_black_paint(
    wavelengths: Optional[np.ndarray] = None,
    diffuse: float = 0.04,
    specular: float = 0.015,
    name: str = "matte_black_paint",
) -> Surface:
    """Factory matte-black OTA tube paint with realistic residual sheen."""
    return _make_opaque_mechanical(name, diffuse, specular, wavelengths)


def velvet_flocking(
    wavelengths: Optional[np.ndarray] = None,
    diffuse: float = 0.004,
    specular: float = 0.0005,
    name: str = "velvet_flocking",
) -> Surface:
    """Black velvet / Protostar flocking for ultra-low stray-light OTA walls."""
    return _make_opaque_mechanical(name, diffuse, specular, wavelengths)


def black_anodized_aluminum(
    wavelengths: Optional[np.ndarray] = None,
    diffuse: float = 0.03,
    specular: float = 0.03,
    name: str = "black_anodized_aluminum",
) -> Surface:
    """Machined black anodized aluminum (focuser drawtube, spider, adapters)."""
    return _make_opaque_mechanical(name, diffuse, specular, wavelengths)


def bare_glass_edge(
    wavelengths: Optional[np.ndarray] = None,
    diffuse: float = 0.08,
    specular: float = 0.04,
    name: str = "bare_glass_edge",
) -> Surface:
    """Unblackened ground/beveled mirror or lens edge."""
    return _make_opaque_mechanical(name, diffuse, specular, wavelengths)


def blackened_glass_edge(
    wavelengths: Optional[np.ndarray] = None,
    diffuse: float = 0.015,
    specular: float = 0.005,
    name: str = "blackened_glass_edge",
) -> Surface:
    """Blackened mirror or lens edge."""
    return _make_opaque_mechanical(name, diffuse, specular, wavelengths)


def ideal_absorber(
    wavelengths: Optional[np.ndarray] = None,
    name: str = "ideal_absorber",
) -> Surface:
    """100% absorbing mechanical surface (zero stray light)."""
    return _make_opaque_mechanical(name, 0.0, 0.0, wavelengths)


def ideal_detector(
    wavelengths: Optional[np.ndarray] = None,
    name: str = "ideal_detector",
) -> Surface:
    """100% efficient focal-plane detector surface."""
    wls = _resolve_wls(wavelengths)
    surf = Surface(name)
    surf.set("detect", 1.0, wavelengths=wls)
    surf.set("absorb", 0.0, wavelengths=wls)
    surf.set("reflect_specular", 0.0, wavelengths=wls)
    surf.set("reflect_diffuse", 0.0, wavelengths=wls)
    return surf


def silicon_sensor(
    wavelengths: Optional[np.ndarray] = None,
    peak_qe: float = 0.91,
    specular_reflectivity: float = 0.08,
    diffuse_reflectivity: float = 0.01,
    name: str = "silicon_sensor",
) -> Surface:
    """Mono CMOS silicon sensor (Sony IMX571-like QE + realistic reflection)."""
    wls = _resolve_wls(wavelengths)
    w = wls.astype(np.float64)

    # Approximate back-illuminated mono CMOS QE curve peaking ~530 nm
    qe_blue = np.exp(-0.5 * ((np.minimum(w, 520.0) - 520.0) / 115.0) ** 2)
    qe_red = np.exp(-0.5 * ((np.maximum(w, 560.0) - 560.0) / 195.0) ** 2)
    qe = peak_qe * qe_blue * qe_red
    max_det = max(0.0, 1.0 - specular_reflectivity - diffuse_reflectivity)
    det = np.clip(qe, 0.0, max_det)
    absorb = np.clip(1.0 - det - specular_reflectivity - diffuse_reflectivity, 0.0, 1.0)

    surf = Surface(name)
    surf.set("detect", det.astype(np.float32), wavelengths=wls)
    surf.set("reflect_specular", specular_reflectivity, wavelengths=wls)
    surf.set("reflect_diffuse", diffuse_reflectivity, wavelengths=wls)
    surf.set("absorb", absorb.astype(np.float32), wavelengths=wls)
    return surf
