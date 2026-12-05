"""Wave-optics diffraction PSF via Chroma 3D pupil mask & wavefront OPD + 2D FFT."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, zoom
from scipy.signal import fftconvolve
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr

from chroma.event import Photons, SURFACE_DETECT
from chroma.sim import Simulation

from telescope_sim.analysis.imaging import FocalPlaneImage
from telescope_sim.geometry.train import OpticalTrain
from telescope_sim.instruments.quattro200p import Quattro200PConfig
from telescope_sim.sources.illumination import field_angles_to_directions


@dataclass
class DiffractionPSF:
    """Wave-optics diffraction PSF and underlying Chroma pupil / wavefront."""

    psf: np.ndarray                 # 2D normalized PSF (sum = 1.0)
    psf_pixel_um: float             # focal-plane pixel size of PSF grid (um)
    pupil_mask: np.ndarray          # 2D binary transmitted aperture A(x, y)
    opd_waves: np.ndarray           # 2D wavefront error W(x, y) in waves (NaN outside pupil)
    pupil_extent_mm: Tuple[float, float, float, float]
    wavelength_nm: float
    theta_x_deg: float
    theta_y_deg: float
    strehl_approx: float


def _reconstruct_wavefront_from_slopes(
    mask: np.ndarray,
    dw_dx: np.ndarray,
    dw_dy: np.ndarray,
    dx_mm: float,
) -> np.ndarray:
    """Solve ``grad W = (dw_dx, dw_dy)`` on the masked pupil via sparse least squares."""
    ny, nx = mask.shape
    idx_map = -np.ones((ny, nx), dtype=np.int32)
    valid_pts = np.argwhere(mask)
    n_vars = len(valid_pts)
    if n_vars < 4:
        return np.full((ny, nx), np.nan, dtype=np.float64)

    for k, (iy, ix) in enumerate(valid_pts):
        idx_map[iy, ix] = k

    # Count equations: horizontal pairs + vertical pairs + 1 piston constraint
    rows_a = []
    cols_a = []
    vals_a = []
    rhs = []
    eq = 0

    for iy, ix in valid_pts:
        k0 = idx_map[iy, ix]
        if ix + 1 < nx and idx_map[iy, ix + 1] >= 0:
            k1 = idx_map[iy, ix + 1]
            rows_a.extend([eq, eq])
            cols_a.extend([k0, k1])
            vals_a.extend([-1.0, 1.0])
            rhs.append(0.5 * (dw_dx[iy, ix] + dw_dx[iy, ix + 1]) * dx_mm)
            eq += 1
        if iy + 1 < ny and idx_map[iy + 1, ix] >= 0:
            k1 = idx_map[iy + 1, ix]
            rows_a.extend([eq, eq])
            cols_a.extend([k0, k1])
            vals_a.extend([-1.0, 1.0])
            rhs.append(0.5 * (dw_dy[iy, ix] + dw_dy[iy + 1, ix]) * dx_mm)
            eq += 1

    # Piston gauge: W[0] = 0
    rows_a.append(eq)
    cols_a.append(0)
    vals_a.append(1.0)
    rhs.append(0.0)
    eq += 1

    from scipy.sparse import csr_matrix

    A = csr_matrix((vals_a, (rows_a, cols_a)), shape=(eq, n_vars), dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)
    sol = lsqr(A, b, atol=1e-10, btol=1e-10)[0]

    # Remove mean piston across pupil
    sol -= np.mean(sol)
    opd_mm = np.full((ny, nx), np.nan, dtype=np.float64)
    for k, (iy, ix) in enumerate(valid_pts):
        opd_mm[iy, ix] = sol[k]
    return opd_mm


def compute_diffraction_psf(
    train: OpticalTrain,
    cfg: Quattro200PConfig,
    theta_x_deg: float = 0.0,
    theta_y_deg: float = 0.0,
    wavelength_nm: float = 550.0,
    n_pupil: int = 128,
    pad_factor: int = 8,
    crop_half_um: float = 80.0,
    seed: int = 42,
) -> DiffractionPSF:
    """Compute the wave-optics diffraction PSF using Chroma's 3D model.

    Traces a deterministic ``n_pupil x n_pupil`` grid through the Chroma 3D
    telescope to obtain the exact transmitted pupil mask ``A(x, y)`` (including
    secondary, 4-vane spider, mirror clips, drawtube protrusion, and vignetting)
    and wavefront OPD ``W(x, y)`` from transverse ray aberrations, then evaluates
    ``|FFT2(A * exp(i * 2*pi * W / lambda))|^2``.
    """
    train.build(update_bvh_cache=False)
    r_max = 0.5 * cfg.primary_clear_diameter * 1.02
    coords = np.linspace(-r_max, r_max, n_pupil, dtype=np.float64)
    dx_mm = float(coords[1] - coords[0])
    xx, yy = np.meshgrid(coords, coords)

    star_dir = field_angles_to_directions([(theta_x_deg, theta_y_deg)])[0].astype(np.float64)
    # Place ray launch points so rays aiming at (xx, yy, 0) start at z = entrance_pupil_z
    z_launch = cfg.entrance_pupil_z
    t_back = -z_launch / star_dir[2]  # > 0 since star_dir[2] < 0
    px = xx - t_back * star_dir[0]
    py = yy - t_back * star_dir[1]
    pz = np.full_like(xx, z_launch)

    n_rays = n_pupil * n_pupil
    pos = np.column_stack([px.ravel(), py.ravel(), pz.ravel()]).astype(np.float32)
    dirs = np.tile(star_dir.astype(np.float32), (n_rays, 1))
    # Arbitrary valid polarization perpendicular to star_dir
    pol0 = np.cross(star_dir, np.array([0.0, 1.0, 0.0]))
    if np.linalg.norm(pol0) < 1e-6:
        pol0 = np.cross(star_dir, np.array([1.0, 0.0, 0.0]))
    pol0 /= np.linalg.norm(pol0)
    pols = np.tile(pol0.astype(np.float32), (n_rays, 1))
    wls = np.full(n_rays, float(wavelength_nm), dtype=np.float32)

    # Use ideal specular mirrors & ideal absorber for deterministic pupil transmission
    with Simulation(train.detector, seed=seed, wavelengths=train.wavelengths) as sim:
        ev = next(
            sim.simulate(
                [Photons(pos, dirs, pols, wls)],
                keep_photons_end=True,
                keep_flat_hits=False,
                run_daq=False,
            )
        )

    end = ev.photons_end
    det_mask = ((end.flags & SURFACE_DETECT) != 0).reshape(n_pupil, n_pupil)
    # Exclude hits outside primary clear radius
    inside_ap = (xx * xx + yy * yy) <= (0.5 * cfg.primary_clear_diameter) ** 2
    mask = det_mask & inside_ap

    end_u = (end.pos[:, 2] - cfg.z_secondary).reshape(n_pupil, n_pupil).astype(np.float64)
    end_v = end.pos[:, 1].reshape(n_pupil, n_pupil).astype(np.float64)

    if np.any(mask):
        u0 = float(np.mean(end_u[mask]))
        v0 = float(np.mean(end_v[mask]))
    else:
        u0, v0 = 0.0, 0.0

    # Transverse ray aberration -> wavefront gradient: dW/dx = -du/f, dW/dy = -dv/f
    dw_dx = np.where(mask, -(end_u - u0) / cfg.focal_length, 0.0)
    dw_dy = np.where(mask, -(end_v - v0) / cfg.focal_length, 0.0)
    opd_mm = _reconstruct_wavefront_from_slopes(mask, dw_dx, dw_dy, dx_mm)

    lam_mm = float(wavelength_nm) * 1e-6
    opd_waves = opd_mm / lam_mm

    # Complex pupil function & zero-padded 2D FFT
    n_pad = int(n_pupil * pad_factor)
    pupil_field = np.zeros((n_pad, n_pad), dtype=np.complex128)
    phase = np.where(mask & np.isfinite(opd_waves), 2.0 * np.pi * np.nan_to_num(opd_waves), 0.0)
    pupil_field[:n_pupil, :n_pupil] = mask.astype(np.float64) * np.exp(1j * phase)

    psf_full = np.abs(np.fft.fftshift(np.fft.fft2(pupil_field))) ** 2
    psf_full /= max(float(np.sum(psf_full)), 1e-30)

    # Ideal diffraction-limited PSF peak for approximate Strehl ratio
    ideal_field = np.zeros((n_pad, n_pad), dtype=np.complex128)
    ideal_field[:n_pupil, :n_pupil] = mask.astype(np.float64)
    psf_ideal = np.abs(np.fft.fftshift(np.fft.fft2(ideal_field))) ** 2
    psf_ideal /= max(float(np.sum(psf_ideal)), 1e-30)
    strehl = float(np.max(psf_full) / max(float(np.max(psf_ideal)), 1e-30))

    # Focal-plane pixel scale: dx_psf = lambda * f / (n_pad * dx_mm)
    psf_px_mm = lam_mm * cfg.focal_length / (n_pad * dx_mm)
    psf_px_um = psf_px_mm * 1e3

    # Crop central ROI
    half_px = min(n_pad // 2 - 1, max(16, int(round(crop_half_um / psf_px_um))))
    c = n_pad // 2
    psf_crop = psf_full[c - half_px : c + half_px + 1, c - half_px : c + half_px + 1]
    psf_crop = psf_crop / max(float(np.sum(psf_crop)), 1e-30)

    return DiffractionPSF(
        psf=psf_crop.astype(np.float32),
        psf_pixel_um=float(psf_px_um),
        pupil_mask=mask,
        opd_waves=opd_waves,
        pupil_extent_mm=(-r_max, r_max, -r_max, r_max),
        wavelength_nm=float(wavelength_nm),
        theta_x_deg=float(theta_x_deg),
        theta_y_deg=float(theta_y_deg),
        strehl_approx=strehl,
    )


def convolve_with_seeing(
    psf_res: DiffractionPSF,
    cfg: Quattro200PConfig,
    seeing_fwhm_arcsec: float = 2.0,
) -> np.ndarray:
    """Convolve the diffraction PSF with Gaussian atmospheric seeing."""
    if seeing_fwhm_arcsec <= 0.0:
        return psf_res.psf.copy()
    plate_scale_um_per_arcsec = (cfg.focal_length * 1e3) * (np.pi / (180.0 * 3600.0))
    sigma_um = (seeing_fwhm_arcsec / 2.354820045) * plate_scale_um_per_arcsec
    sigma_px = sigma_um / psf_res.psf_pixel_um
    out = gaussian_filter(psf_res.psf.astype(np.float64), sigma=sigma_px, mode="constant")
    out /= max(float(np.sum(out)), 1e-30)
    return out.astype(np.float32)


def plot_diffraction_psf(
    psf_res: DiffractionPSF,
    path: Union[str, Path],
    seeing_psf: Optional[np.ndarray] = None,
    title: str = "Wave-Optics Diffraction PSF (Chroma 3D Pupil + OPD)",
    dpi: int = 160,
) -> Path:
    """Plot transmitted 3D pupil mask, wavefront OPD, and log-stretched diffraction PSF."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ncols = 4 if seeing_psf is not None else 3
    fig, axes = plt.subplots(1, ncols, figsize=(4.3 * ncols, 4.2))

    # 1. Transmitted pupil mask
    axes[0].imshow(
        psf_res.pupil_mask.astype(np.float32),
        origin="lower",
        extent=psf_res.pupil_extent_mm,
        cmap="gray",
        aspect="equal",
    )
    axes[0].set_title("Transmitted 3D Pupil A(x, y)")
    axes[0].set_xlabel("x (mm)")
    axes[0].set_ylabel("y (mm)")

    # 2. Wavefront OPD
    opd_disp = np.where(psf_res.pupil_mask, psf_res.opd_waves, np.nan)
    vmax_w = max(0.25, float(np.nanpercentile(np.abs(opd_disp), 98))) if np.any(np.isfinite(opd_disp)) else 1.0
    im_opd = axes[1].imshow(
        opd_disp,
        origin="lower",
        extent=psf_res.pupil_extent_mm,
        cmap="RdBu_r",
        vmin=-vmax_w,
        vmax=vmax_w,
        aspect="equal",
    )
    axes[1].set_title(f"Wavefront OPD (waves @ {psf_res.wavelength_nm:.0f} nm)")
    axes[1].set_xlabel("x (mm)")
    fig.colorbar(im_opd, ax=axes[1], fraction=0.046, pad=0.04)

    # 3. Log-stretched diffraction PSF (shows Airy rings + spider spikes + clip flares)
    half_um = 0.5 * psf_res.psf.shape[0] * psf_res.psf_pixel_um
    psf_ext = (-half_um, half_um, -half_um, half_um)
    psf_norm = psf_res.psf / max(float(np.max(psf_res.psf)), 1e-30)
    log_psf = np.log10(np.clip(psf_norm, 1e-5, 1.0))
    im_psf = axes[2].imshow(
        log_psf,
        origin="lower",
        extent=psf_ext,
        cmap="inferno",
        vmin=-5.0,
        vmax=0.0,
        aspect="equal",
    )
    axes[2].set_title(f"Diffraction PSF (Strehl ≈ {psf_res.strehl_approx:.2f})")
    axes[2].set_xlabel("Δu (µm)")
    axes[2].set_ylabel("Δv (µm)")
    fig.colorbar(im_psf, ax=axes[2], fraction=0.046, pad=0.04, label="log10(I / I_max)")

    if seeing_psf is not None:
        s_norm = seeing_psf / max(float(np.max(seeing_psf)), 1e-30)
        log_s = np.log10(np.clip(s_norm, 1e-5, 1.0))
        im_s = axes[3].imshow(
            log_s,
            origin="lower",
            extent=psf_ext,
            cmap="inferno",
            vmin=-5.0,
            vmax=0.0,
            aspect="equal",
        )
        axes[3].set_title("PSF + Atmospheric Seeing")
        axes[3].set_xlabel("Δu (µm)")
        fig.colorbar(im_s, ax=axes[3], fraction=0.046, pad=0.04, label="log10(I / I_max)")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def compute_broadband_diffraction_psf(
    train: OpticalTrain,
    cfg: Quattro200PConfig,
    wavelengths_nm: Tuple[float, ...] = (460.0, 510.0, 550.0, 600.0, 650.0),
    n_pupil: int = 1025,
    n_fft: int = 2048,
    seeing_fwhm_arcsec: float = 1.4,
    pixel_size_um: float = 15.0,
    half_width_mm: float = 1.6,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """Compute a wide-field broadband diffraction PSF (with long spider spikes & clip flares).

    Traces the exact 3D Chroma pupil mask at ``n_pupil x n_pupil`` resolution so
    the FFT Nyquist FOV spans several millimeters across the focal plane, sums
    multiple wavelengths for smooth polychromatic spider spikes, applies
    atmospheric seeing, and resamples onto ``pixel_size_um``.

    Returns:
        ``(kernel_2d, pixel_size_um)`` normalized to sum to 1.0.
    """
    train.build(update_bvh_cache=False)
    r_max = 0.5 * cfg.primary_clear_diameter * 1.02
    coords = np.linspace(-r_max, r_max, n_pupil, dtype=np.float64)
    dx_mm = float(coords[1] - coords[0])
    xx, yy = np.meshgrid(coords, coords)

    n_rays = n_pupil * n_pupil
    pos = np.column_stack(
        [xx.ravel(), yy.ravel(), np.full(n_rays, cfg.entrance_pupil_z)]
    ).astype(np.float32)
    dirs = np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float32), (n_rays, 1))
    pols = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (n_rays, 1))
    wls = np.full(n_rays, 550.0, dtype=np.float32)

    with Simulation(train.detector, seed=seed, wavelengths=train.wavelengths) as sim:
        ev = next(
            sim.simulate(
                [Photons(pos, dirs, pols, wls)],
                keep_photons_end=True,
                keep_flat_hits=False,
                run_daq=False,
            )
        )

    det_mask = ((ev.photons_end.flags & SURFACE_DETECT) != 0).reshape(n_pupil, n_pupil)
    inside_ap = (xx * xx + yy * yy) <= (0.5 * cfg.primary_clear_diameter) ** 2
    pupil = (det_mask & inside_ap).astype(np.float64)

    # Single 2D FFT of the real aperture mask gives the scale-invariant diffraction pattern;
    # each wavelength scales its focal-plane pixel size linearly as lambda * f / (n_fft * dx_mm).
    padded = np.zeros((n_fft, n_fft), dtype=np.float64)
    padded[:n_pupil, :n_pupil] = pupil
    psf_base = np.abs(np.fft.fftshift(np.fft.fft2(padded))) ** 2
    psf_base /= max(float(np.sum(psf_base)), 1e-30)

    # Resample & sum across wavelengths onto the target focal-plane pixel grid
    half_px = max(16, int(round((half_width_mm * 1e3) / pixel_size_um)))
    grid_um = (np.arange(-half_px, half_px + 1, dtype=np.float64)) * pixel_size_um
    gu, gv = np.meshgrid(grid_um, grid_um)
    c = 0.5 * n_fft

    accum = np.zeros_like(gu, dtype=np.float64)
    for wl_nm in wavelengths_nm:
        px_wl_um = (float(wl_nm) * 1e-6 * cfg.focal_length / (n_fft * dx_mm)) * 1e3
        # Map target (gu, gv) in um to fractional indices in psf_base
        ix = c + gu / px_wl_um
        iy = c + gv / px_wl_um
        sample = map_coordinates(psf_base, [iy, ix], order=1, mode="constant", cval=0.0)
        s_sum = float(np.sum(sample))
        if s_sum > 0.0:
            accum += sample / s_sum

    accum /= max(float(np.sum(accum)), 1e-30)

    if seeing_fwhm_arcsec > 0.0:
        plate_scale_um_per_arcsec = (cfg.focal_length * 1e3) * (np.pi / (180.0 * 3600.0))
        sigma_um = (seeing_fwhm_arcsec / 2.354820045) * plate_scale_um_per_arcsec
        sigma_px = sigma_um / pixel_size_um
        accum = gaussian_filter(accum, sigma=sigma_px, mode="constant")
        accum /= max(float(np.sum(accum)), 1e-30)

    return accum.astype(np.float32), float(pixel_size_um)


def convolve_focal_plane_with_psf(
    fp_img: FocalPlaneImage,
    psf_kernel: np.ndarray,
) -> FocalPlaneImage:
    """Convolve a binned ``FocalPlaneImage`` with a focal-plane-matched PSF kernel."""
    conv = fftconvolve(fp_img.data.astype(np.float64), psf_kernel.astype(np.float64), mode="same")
    conv = np.maximum(conv, 0.0).astype(np.float32)
    return FocalPlaneImage(
        data=conv,
        u_edges_mm=fp_img.u_edges_mm,
        v_edges_mm=fp_img.v_edges_mm,
        pixel_size_u_um=fp_img.pixel_size_u_um,
        pixel_size_v_um=fp_img.pixel_size_v_um,
        n_hits_in_frame=fp_img.n_hits_in_frame,
    )

