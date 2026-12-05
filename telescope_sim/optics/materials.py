"""Optical material catalog with Sellmeier dispersion curves for Chroma."""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from chroma.geometry import Material

# 1 nm grid across UV-Vis-NIR (300..1000 nm)
DEFAULT_WAVELENGTHS = np.arange(300.0, 1001.0, 1.0, dtype=np.float32)


@dataclass(frozen=True)
class SellmeierGlass:
    """Published 3-term Sellmeier dispersion coefficients (wavelength in um)."""

    name: str
    B: Tuple[float, float, float]
    C: Tuple[float, float, float]
    absorption_length_mm: float = 1e5
    scattering_length_mm: float = 1e6
    density_g_cm3: float = 2.5


# Standard Schott / Ohara / Corning Sellmeier coefficients (lambda in micrometers)
GLASS_CATALOG: Dict[str, SellmeierGlass] = {
    "borosilicate": SellmeierGlass(
        # Schott Borofloat 33 / Pyrex-class mirror substrate (nd ~ 1.4714)
        name="borosilicate",
        B=(0.96984, 0.16565, 0.89748),
        C=(0.00690, 0.02430, 98.96161),
        absorption_length_mm=5e3,
        density_g_cm3=2.23,
    ),
    "fused_silica": SellmeierGlass(
        # Corning 7980 / Heraeus Suprasil (nd ~ 1.4585)
        name="fused_silica",
        B=(0.6961663, 0.4079426, 0.8974794),
        C=(0.0684043**2, 0.1162414**2, 9.896161**2),
        absorption_length_mm=1e6,
        density_g_cm3=2.20,
    ),
    "n_bk7": SellmeierGlass(
        # Schott N-BK7 (nd ~ 1.5168)
        name="n_bk7",
        B=(1.03961212, 0.231792344, 1.01046945),
        C=(0.00600069867, 0.0200179144, 103.560653),
        absorption_length_mm=2e4,
        density_g_cm3=2.51,
    ),
    "fpl51": SellmeierGlass(
        # Ohara S-FPL51 ED fluorophosphate glass (nd = 1.49700, vd = 81.54)
        name="fpl51",
        B=(1.01854, 0.20165, 0.87570),
        C=(0.00496618, 0.01498703, 129.06954),
        absorption_length_mm=2e4,
        density_g_cm3=3.62,
    ),
    "n_sf2": SellmeierGlass(
        # Schott N-SF2 dense flint (nd ~ 1.6477)
        name="n_sf2",
        B=(1.47343127, 0.163681849, 1.36920899),
        C=(0.0109019098, 0.0585683687, 127.404933),
        absorption_length_mm=1e4,
        density_g_cm3=3.86,
    ),
    "n_sf5": SellmeierGlass(
        # Schott N-SF5 (nd ~ 1.6727)
        name="n_sf5",
        B=(1.52481889, 0.187085527, 1.42729015),
        C=(0.011254756, 0.0588995392, 129.141675),
        absorption_length_mm=1e4,
        density_g_cm3=4.07,
    ),
    "n_lak9": SellmeierGlass(
        # Schott N-LAK9 lanthanum crown (nd ~ 1.6910)
        name="n_lak9",
        B=(1.46231905, 0.344399589, 1.15508372),
        C=(0.00724270156, 0.0243353131, 85.4686868),
        absorption_length_mm=1.5e4,
        density_g_cm3=3.51,
    ),
    "n_sk16": SellmeierGlass(
        # Schott N-SK16 barium crown (nd ~ 1.6204)
        name="n_sk16",
        B=(1.34317774, 0.241144399, 0.994317969),
        C=(0.00704687339, 0.0229005, 92.7508526),
        absorption_length_mm=2e4,
        density_g_cm3=3.58,
    ),
}


def _resolve_wls(wavelengths: Optional[np.ndarray]) -> np.ndarray:
    if wavelengths is None:
        return DEFAULT_WAVELENGTHS
    return np.asarray(wavelengths, dtype=np.float32)


def sellmeier_n(
    wavelengths_nm: np.ndarray,
    B: Tuple[float, float, float],
    C: Tuple[float, float, float],
) -> np.ndarray:
    """Evaluate 3-term Sellmeier refractive index at wavelengths in nm."""
    lam_um = np.asarray(wavelengths_nm, dtype=np.float64) * 1e-3
    lam2 = lam_um * lam_um
    n2 = (
        1.0
        + B[0] * lam2 / (lam2 - C[0])
        + B[1] * lam2 / (lam2 - C[1])
        + B[2] * lam2 / (lam2 - C[2])
    )
    return np.sqrt(np.maximum(n2, 1.0)).astype(np.float32)


def make_glass(
    key: str,
    wavelengths: Optional[np.ndarray] = None,
    name: Optional[str] = None,
) -> Material:
    """Create a dispersive Chroma Material from ``GLASS_CATALOG``."""
    spec = GLASS_CATALOG[key.lower()]
    wls = _resolve_wls(wavelengths)
    n = sellmeier_n(wls, spec.B, spec.C)
    mat = Material(name or spec.name)
    mat.set("refractive_index", n, wavelengths=wls)
    mat.set("absorption_length", spec.absorption_length_mm, wavelengths=wls)
    mat.set("scattering_length", spec.scattering_length_mm, wavelengths=wls)
    mat.density = spec.density_g_cm3
    return mat


def vacuum_lossless(wavelengths: Optional[np.ndarray] = None) -> Material:
    """Lossless n=1.0 medium (avoids Chroma's default 1e6 mm vacuum absorption)."""
    wls = _resolve_wls(wavelengths)
    mat = Material("vacuum_lossless")
    mat.set("refractive_index", 1.0, wavelengths=wls)
    mat.set("absorption_length", 1e12, wavelengths=wls)
    mat.set("scattering_length", 1e12, wavelengths=wls)
    return mat


def air(wavelengths: Optional[np.ndarray] = None) -> Material:
    """Standard dry air (15 C, 1013.25 hPa) using Edlen/Ciddor dispersion."""
    wls = _resolve_wls(wavelengths)
    inv_lam2 = 1.0 / (np.asarray(wls, dtype=np.float64) * 1e-3) ** 2
    n_minus_1 = 1e-8 * (
        8342.54 + 2406147.0 / (130.0 - inv_lam2) + 15998.0 / (38.9 - inv_lam2)
    )
    n = (1.0 + n_minus_1).astype(np.float32)
    mat = Material("air")
    mat.set("refractive_index", n, wavelengths=wls)
    mat.set("absorption_length", 1e12, wavelengths=wls)
    mat.set("scattering_length", 1e12, wavelengths=wls)
    return mat


def opaque_metal(
    name: str = "opaque_metal",
    wavelengths: Optional[np.ndarray] = None,
) -> Material:
    """Opaque bulk material for mechanical enclosures, tubes, and baffles."""
    wls = _resolve_wls(wavelengths)
    mat = Material(name)
    mat.set("refractive_index", 1.5, wavelengths=wls)
    mat.set("absorption_length", 1e-3, wavelengths=wls)
    mat.set("scattering_length", 1e9, wavelengths=wls)
    return mat


def borosilicate(wavelengths: Optional[np.ndarray] = None) -> Material:
    return make_glass("borosilicate", wavelengths=wavelengths)


def fused_silica(wavelengths: Optional[np.ndarray] = None) -> Material:
    return make_glass("fused_silica", wavelengths=wavelengths)


def n_bk7(wavelengths: Optional[np.ndarray] = None) -> Material:
    return make_glass("n_bk7", wavelengths=wavelengths)


def fpl51(wavelengths: Optional[np.ndarray] = None) -> Material:
    return make_glass("fpl51", wavelengths=wavelengths)


def n_sf2(wavelengths: Optional[np.ndarray] = None) -> Material:
    return make_glass("n_sf2", wavelengths=wavelengths)


def n_sf5(wavelengths: Optional[np.ndarray] = None) -> Material:
    return make_glass("n_sf5", wavelengths=wavelengths)


def n_lak9(wavelengths: Optional[np.ndarray] = None) -> Material:
    return make_glass("n_lak9", wavelengths=wavelengths)


def n_sk16(wavelengths: Optional[np.ndarray] = None) -> Material:
    return make_glass("n_sk16", wavelengths=wavelengths)
