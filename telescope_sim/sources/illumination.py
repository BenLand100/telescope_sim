"""GPU-side illumination drivers for star fields, flat fields, and stray light."""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import numpy as np
from chroma.event import SURFACE_DETECT
from chroma.gpu.photon import GPUPhotons
from chroma.gpu.sources import collimated_star_field, flat_field_aperture
from chroma.sim import Simulation

from telescope_sim.instruments.quattro200p import Quattro200PConfig


@dataclass
class FocalPlaneHits:
    """Detected focal-plane photons in local ``(u, v) = (z - z_sec, y)`` mm coordinates."""

    u_mm: np.ndarray
    v_mm: np.ndarray
    wavelengths_nm: np.ndarray
    weights: np.ndarray
    times_ns: np.ndarray
    dirs: np.ndarray
    flags: np.ndarray
    n_emitted: int
    n_detected: int
    attribution: Optional[object] = None
    photon_indices: Optional[np.ndarray] = None
    photon_id_offset: int = 0

    @property
    def transmission(self) -> float:
        return self.n_detected / self.n_emitted if self.n_emitted > 0 else 0.0

    def subset(self, mask: np.ndarray) -> "FocalPlaneHits":
        """Return a new ``FocalPlaneHits`` filtered by boolean/index ``mask``."""
        m = np.asarray(mask)
        sub_u = self.u_mm[m]
        return FocalPlaneHits(
            u_mm=sub_u,
            v_mm=self.v_mm[m],
            wavelengths_nm=self.wavelengths_nm[m],
            weights=self.weights[m],
            times_ns=self.times_ns[m],
            dirs=self.dirs[m],
            flags=self.flags[m],
            n_emitted=self.n_emitted,
            n_detected=len(sub_u),
            attribution=None if self.attribution is None else self.attribution[m],
            photon_indices=None if self.photon_indices is None else self.photon_indices[m],
            photon_id_offset=self.photon_id_offset,
        )


def field_angles_to_directions(field_angles_deg: Sequence[Tuple[float, float]]) -> np.ndarray:
    """Convert ``(theta_x_deg, theta_y_deg)`` field angles to OTA propagation unit vectors.

    Incoming light travels toward ``-z``; ``theta_x_deg`` tilts along ``+x``
    (mapping to focal-plane ``u = z - z_sec``) and ``theta_y_deg`` tilts along
    ``+y`` (mapping to focal-plane ``v = y``).
    """
    ang = np.deg2rad(np.asarray(field_angles_deg, dtype=np.float64)).reshape(-1, 2)
    dx = np.tan(ang[:, 0])
    dy = np.tan(ang[:, 1])
    dz = -np.ones_like(dx)
    dirs = np.column_stack([dx, dy, dz])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return dirs.astype(np.float32)


def blackbody_spectrum(
    temp_k: float,
    wavelengths_nm: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(wavelengths_nm, photon_flux_weights)`` for a Planck blackbody."""
    if wavelengths_nm is None:
        wavelengths_nm = np.arange(380.0, 751.0, 2.0, dtype=np.float64)
    w_nm = np.asarray(wavelengths_nm, dtype=np.float64)
    lam_m = w_nm * 1e-9
    # hc / k_B = 1.438776877e-2 m*K; photon flux ~ 1 / (lam^4 * (exp(hc/lam kT) - 1))
    x = np.clip(1.438776877e-2 / (lam_m * float(temp_k)), 1e-6, 700.0)
    flux = 1.0 / (lam_m**4 * np.expm1(x))
    flux /= np.max(flux)
    return w_nm.astype(np.float32), flux.astype(np.float32)


def _default_pupil_radius(cfg: Quattro200PConfig, overscan_mm: float = 0.0) -> float:
    return 0.5 * cfg.primary_clear_diameter + overscan_mm


def single_star(
    nphotons: int,
    cfg: Quattro200PConfig,
    theta_x_deg: float = 0.0,
    theta_y_deg: float = 0.0,
    wavelength: Union[float, Tuple[float, float]] = 550.0,
    spectrum: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    radius: Optional[float] = None,
    seed: Optional[int] = None,
    offset: int = 0,
) -> GPUPhotons:
    """Generate a single collimated star illuminating the OTA entrance pupil."""
    dirs = field_angles_to_directions([(theta_x_deg, theta_y_deg)])
    r = _default_pupil_radius(cfg) if radius is None else float(radius)
    # Shift entrance disk center so off-axis beam still fills the primary mirror cleanly
    dz = cfg.entrance_pupil_z
    ox = -dz * float(dirs[0, 0] / (-dirs[0, 2]))
    oy = -dz * float(dirs[0, 1] / (-dirs[0, 2]))
    # Keep disk centered at (0, 0, z_pup) with slight overscan if off-axis so tube entrance clips naturally
    if abs(theta_x_deg) > 1e-6 or abs(theta_y_deg) > 1e-6:
        r_emit = r + abs(dz * np.hypot(dirs[0, 0], dirs[0, 1]) / abs(dirs[0, 2]))
        origin = (0.0, 0.0, cfg.entrance_pupil_z)
    else:
        r_emit = r
        origin = (0.0, 0.0, cfg.entrance_pupil_z)
    return collimated_star_field(
        nphotons,
        origin=origin,
        axis=(0.0, 0.0, -1.0),
        radius=r_emit,
        directions=dirs,
        wavelength=wavelength,
        spectrum=spectrum,
        seed=seed,
        offset=offset,
    )


def star_field(
    nphotons: int,
    cfg: Quattro200PConfig,
    field_angles_deg: Sequence[Tuple[float, float]],
    fluxes: Optional[Sequence[float]] = None,
    star_wavelengths: Optional[Sequence[float]] = None,
    wavelength: Union[float, Tuple[float, float]] = 550.0,
    spectrum: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    radius: Optional[float] = None,
    seed: Optional[int] = None,
    offset: int = 0,
) -> GPUPhotons:
    """Generate a multi-star collimated field illuminating the OTA entrance aperture."""
    dirs = field_angles_to_directions(field_angles_deg)
    if radius is None:
        max_tan = float(np.max(np.hypot(dirs[:, 0], dirs[:, 1]) / np.abs(dirs[:, 2])))
        r_emit = 0.5 * cfg.tube_inner_diameter + cfg.entrance_pupil_z * max_tan * 0.15
        r_emit = max(r_emit, 0.5 * cfg.tube_inner_diameter)
    else:
        r_emit = float(radius)

    return collimated_star_field(
        nphotons,
        origin=(0.0, 0.0, cfg.entrance_pupil_z),
        axis=(0.0, 0.0, -1.0),
        radius=r_emit,
        directions=dirs,
        fluxes=fluxes,
        star_wavelengths=star_wavelengths,
        wavelength=wavelength,
        spectrum=spectrum,
        seed=seed,
        offset=offset,
    )


def radial_star_fan(
    nphotons: int,
    cfg: Quattro200PConfig,
    max_angle_deg: float = 0.9,
    n_stars: int = 5,
    azimuth_deg: float = 0.0,
    wavelength: Union[float, Tuple[float, float]] = 550.0,
    spectrum: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    seed: Optional[int] = None,
) -> Tuple[GPUPhotons, np.ndarray]:
    """Generate a radial fan of stars from on-axis out to ``max_angle_deg``."""
    angles = np.linspace(0.0, max_angle_deg, n_stars)
    az = np.deg2rad(azimuth_deg)
    field_angles = np.column_stack([angles * np.cos(az), angles * np.sin(az)])
    photons = star_field(
        nphotons,
        cfg,
        field_angles,
        wavelength=wavelength,
        spectrum=spectrum,
        seed=seed,
    )
    return photons, field_angles


def synthetic_star_catalog(
    n_stars: int = 45,
    fov_u_deg: float = 1.55,
    fov_v_deg: float = 1.02,
    mag_range: Tuple[float, float] = (7.0, 12.0),
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a synthetic random star field across an APS-C FOV.

    Returns ``(field_angles_deg, fluxes, wavelengths_nm)``.
    """
    rng = np.random.default_rng(seed)
    tx = rng.uniform(-0.5 * fov_u_deg, 0.5 * fov_u_deg, size=n_stars)
    ty = rng.uniform(-0.5 * fov_v_deg, 0.5 * fov_v_deg, size=n_stars)
    # Power-law magnitude distribution (more faint stars than bright ones)
    u = rng.uniform(0.0, 1.0, size=n_stars)
    mags = mag_range[0] + (mag_range[1] - mag_range[0]) * (u**0.45)
    fluxes = 10.0 ** (-0.4 * (mags - mag_range[0]))
    # Representative effective wavelengths (blue B/A stars to red K/M stars)
    wls = rng.uniform(440.0, 680.0, size=n_stars).astype(np.float32)
    return np.column_stack([tx, ty]), fluxes, wls


def flat_field(
    nphotons: int,
    cfg: Quattro200PConfig,
    max_half_angle_deg: float = 2.0,
    min_half_angle_deg: float = 0.0,
    lambertian: bool = True,
    wavelength: Union[float, Tuple[float, float]] = 550.0,
    spectrum: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    radius: Optional[float] = None,
    seed: Optional[int] = None,
    offset: int = 0,
) -> GPUPhotons:
    """Generate a diffuse flat-field or wide-angle annular stray-light source."""
    r_emit = 0.5 * cfg.tube_inner_diameter if radius is None else float(radius)
    return flat_field_aperture(
        nphotons,
        origin=(0.0, 0.0, cfg.entrance_pupil_z),
        axis=(0.0, 0.0, -1.0),
        radius=r_emit,
        half_angle=float(np.deg2rad(max_half_angle_deg)),
        min_half_angle=float(np.deg2rad(min_half_angle_deg)),
        lambertian=lambertian,
        wavelength=wavelength,
        spectrum=spectrum,
        seed=seed,
        offset=offset,
    )


def capture_focal_plane(
    sim: Simulation,
    photons: GPUPhotons,
    cfg: Quattro200PConfig,
    record_attribution: bool = False,
    solid_nominal_masks: Optional[np.ndarray] = None,
    max_steps: int = 100,
    use_weights: bool = False,
) -> FocalPlaneHits:
    """Propagate photons through ``sim`` and extract detected focal-plane hits."""
    n_emitted = len(photons)
    ev = next(
        sim.simulate(
            [photons],
            keep_photons_end=True,
            keep_flat_hits=False,
            run_daq=False,
            max_steps=max_steps,
            use_weights=use_weights,
            record_attribution=record_attribution,
            solid_nominal_masks=solid_nominal_masks,
        )
    )
    end = ev.photons_end
    det_mask = (end.flags & SURFACE_DETECT) != 0
    det_indices = np.nonzero(det_mask)[0].astype(np.int32)
    pos = end.pos[det_mask].astype(np.float64)
    if (
        abs(cfg.imaging_train_tilt_u_arcmin) > 1e-9
        or abs(cfg.imaging_train_tilt_v_arcmin) > 1e-9
    ):
        from telescope_sim.geometry.transforms import rotation_y, rotation_z

        tilt_u_rad = np.deg2rad(cfg.imaging_train_tilt_u_arcmin / 60.0)
        tilt_v_rad = np.deg2rad(cfg.imaging_train_tilt_v_arcmin / 60.0)
        rot = (rotation_z(tilt_v_rad) @ rotation_y(tilt_u_rad)).astype(np.float64)
        pivot = np.array(
            [
                cfg.drawtube_x_max,
                cfg.imaging_train_shift_v_mm,
                cfg.z_secondary + cfg.imaging_train_shift_u_mm,
            ],
            dtype=np.float64,
        )
        # Inverse rotation maps world hit positions back to the tilted sensor's local pixel frame
        rel = (pos - pivot) @ rot
        u_mm = rel[:, 2]
        v_mm = rel[:, 1]
    else:
        u_mm = pos[:, 2] - (cfg.z_secondary + cfg.imaging_train_shift_u_mm)
        v_mm = pos[:, 1] - cfg.imaging_train_shift_v_mm
    weights = (
        end.weights[det_mask].astype(np.float64)
        if getattr(end, "weights", None) is not None
        else np.ones(len(u_mm), dtype=np.float64)
    )

    attr = None
    raw_attr = getattr(ev, "photons_attribution", None)
    if raw_attr is not None:
        attr = raw_attr[det_mask]

    return FocalPlaneHits(
        u_mm=u_mm,
        v_mm=v_mm,
        wavelengths_nm=end.wavelengths[det_mask].astype(np.float32),
        weights=weights,
        times_ns=end.t[det_mask].astype(np.float32),
        dirs=end.dir[det_mask].astype(np.float32),
        flags=end.flags[det_mask].astype(np.uint32),
        n_emitted=n_emitted,
        n_detected=int(len(det_indices)),
        attribution=attr,
        photon_indices=det_indices,
        photon_id_offset=int(getattr(ev, "photon_id_offset", 0)),
    )
