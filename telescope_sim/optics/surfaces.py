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


def bandpass_transmission_curve(
    wavelengths_nm: np.ndarray,
    low_nm: Optional[float] = None,
    high_nm: Optional[float] = None,
    center_nm: Optional[float] = None,
    fwhm_nm: Optional[float] = None,
    peak_transmission: float = 0.97,
    od_blocking: float = 4.5,
    edge_width_nm: float = 1.8,
    supergaussian_order: int = 4,
    aoi_deg: float = 0.0,
    n_eff: float = 2.05,
) -> np.ndarray:
    """Evaluate a dielectric interference filter transmission curve at ``aoi_deg``.

    Specify either ``(low_nm, high_nm)`` for a broadband flat-top bandpass filter
    or ``(center_nm, fwhm_nm)`` for a narrowband multi-cavity interference filter.
    Models angle-of-incidence blue-shift via
    ``lambda_eff(theta) = lambda_0 * sqrt(1 - sin^2(theta) / n_eff^2)``.
    """
    w = np.asarray(wavelengths_nm, dtype=np.float64)
    sin_t = np.sin(np.deg2rad(float(aoi_deg)))
    shift_factor = np.sqrt(max(1e-4, 1.0 - (sin_t / float(n_eff)) ** 2))
    # Blue-shift: a photon of wavelength w behaves like w / shift_factor at 0 deg
    w_eval = w / shift_factor

    if center_nm is not None and fwhm_nm is not None:
        order = max(1, int(supergaussian_order))
        half_w = 0.5 * float(fwhm_nm)
        sigma = half_w / (np.log(2.0) ** (1.0 / (2.0 * order)))
        u = np.abs(w_eval - float(center_nm)) / sigma
        shape = np.exp(-np.minimum(u ** (2 * order), 700.0))
    elif low_nm is not None and high_nm is not None:
        ew = max(0.1, float(edge_width_nm))
        s_lo = 1.0 / (1.0 + np.exp(np.clip(-(w_eval - float(low_nm)) / ew, -60.0, 60.0)))
        s_hi = 1.0 / (1.0 + np.exp(np.clip((w_eval - float(high_nm)) / ew, -60.0, 60.0)))
        shape = s_lo * s_hi
    else:
        raise ValueError("Specify either (low_nm, high_nm) or (center_nm, fwhm_nm)")

    t_floor = 10.0 ** (-float(od_blocking))
    t = t_floor + (float(peak_transmission) - t_floor) * shape
    return np.clip(t, 0.0, 1.0)


def interference_filter_surface(
    name: str,
    wavelengths: Optional[np.ndarray] = None,
    low_nm: Optional[float] = None,
    high_nm: Optional[float] = None,
    center_nm: Optional[float] = None,
    fwhm_nm: Optional[float] = None,
    peak_transmission: float = 0.97,
    od_blocking: float = 4.5,
    edge_width_nm: float = 1.8,
    supergaussian_order: int = 4,
    n_eff: float = 2.05,
    coating_absorption: float = 0.015,
    angles_deg: Optional[np.ndarray] = None,
) -> Surface:
    """Dielectric interference filter surface (``SURFACE_DICHROIC``, ``transmissive=1``).

    Transmits in-band with pure Snell refraction and reflects out-of-band light
    (``R = 1 - T - A``) across tabulated AOI angles so filter halos, ghosts, and
    f/4 cone blue-shift are physically modeled.
    """
    wls = _resolve_wls(wavelengths)
    if angles_deg is None:
        angles_deg = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 20.0, 35.0, 50.0], dtype=np.float64)
    else:
        angles_deg = np.asarray(angles_deg, dtype=np.float64)
    angles_rad = np.deg2rad(angles_deg).astype(np.float32)

    reflect_tables = []
    transmit_tables = []
    loss_frac = float(np.clip(coating_absorption, 0.0, 0.5))
    for deg in angles_deg:
        t = bandpass_transmission_curve(
            wls,
            low_nm=low_nm,
            high_nm=high_nm,
            center_nm=center_nm,
            fwhm_nm=fwhm_nm,
            peak_transmission=peak_transmission,
            od_blocking=od_blocking,
            edge_width_nm=edge_width_nm,
            supergaussian_order=supergaussian_order,
            aoi_deg=float(deg),
            n_eff=n_eff,
        )
        r = np.clip((1.0 - t) * (1.0 - loss_frac), 0.0, 1.0 - t)
        reflect_tables.append(np.column_stack([wls, r]).astype(np.float32))
        transmit_tables.append(np.column_stack([wls, t]).astype(np.float32))

    surf = Surface(name, model=3)
    surf.transmissive = 1
    surf.dichroic_props = DichroicProps(angles_rad, reflect_tables, transmit_tables)
    return surf
