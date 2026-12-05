"""Optical diagnostics: spot diagrams, encircled energy, through-focus, and vignetting."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from chroma.sim import Simulation

from telescope_sim.analysis.imaging import FocalPlaneImage, bin_hits_to_image
from telescope_sim.geometry.train import OpticalTrain
from telescope_sim.instruments.quattro200p import Quattro200PConfig, build_quattro200p
from telescope_sim.sources.illumination import (
    FocalPlaneHits,
    capture_focal_plane,
    flat_field,
    single_star,
)


@dataclass
class SpotMetrics:
    """Spot diagram summary statistics at a single field position."""

    theta_x_deg: float
    theta_y_deg: float
    centroid_u_mm: float
    centroid_v_mm: float
    rms_radius_um: float
    geo_radius_um: float
    ee50_um: float
    ee80_um: float
    ee95_um: float
    n_hits: int
    transmission: float


@dataclass
class ThroughFocusResult:
    """Through-focus sweep results."""

    offsets_mm: np.ndarray
    rms_radii_um: np.ndarray
    ee50_um: np.ndarray
    ee80_um: np.ndarray
    best_offset_mm: float
    best_rms_um: float


@dataclass
class VignettingResult:
    """2D and radial flat-field vignetting results."""

    image: FocalPlaneImage
    rel_map_2d: np.ndarray         # normalized so center = 1.0
    radii_mm: np.ndarray
    radial_profile: np.ndarray     # normalized so r=0 -> 1.0


def analyze_spot(
    hits: FocalPlaneHits,
    theta_x_deg: float = 0.0,
    theta_y_deg: float = 0.0,
) -> SpotMetrics:
    """Compute centroid, RMS/geometric radius, and encircled energy (EE50/80/95)."""
    if hits.n_detected == 0:
        return SpotMetrics(
            theta_x_deg=theta_x_deg,
            theta_y_deg=theta_y_deg,
            centroid_u_mm=np.nan,
            centroid_v_mm=np.nan,
            rms_radius_um=np.nan,
            geo_radius_um=np.nan,
            ee50_um=np.nan,
            ee80_um=np.nan,
            ee95_um=np.nan,
            n_hits=0,
            transmission=0.0,
        )

    cu = float(np.mean(hits.u_mm))
    cv = float(np.mean(hits.v_mm))
    r_um = np.hypot(hits.u_mm - cu, hits.v_mm - cv) * 1e3
    rms_um = float(np.sqrt(np.mean(r_um * r_um)))
    geo_um = float(np.percentile(r_um, 99.5))
    ee50, ee80, ee95 = [float(x) for x in np.percentile(r_um, [50.0, 80.0, 95.0])]

    return SpotMetrics(
        theta_x_deg=float(theta_x_deg),
        theta_y_deg=float(theta_y_deg),
        centroid_u_mm=cu,
        centroid_v_mm=cv,
        rms_radius_um=rms_um,
        geo_radius_um=geo_um,
        ee50_um=ee50,
        ee80_um=ee80,
        ee95_um=ee95,
        n_hits=hits.n_detected,
        transmission=hits.transmission,
    )


def spot_diagram_sweep(
    train: OpticalTrain,
    cfg: Quattro200PConfig,
    field_angles_deg: Sequence[Tuple[float, float]],
    nphotons_per_star: int = 50_000,
    wavelength: Union[float, Tuple[float, float]] = 550.0,
    seed: int = 42,
    direct_only: bool = False,
) -> Tuple[List[SpotMetrics], List[FocalPlaneHits]]:
    """Trace a sequence of field positions in one Simulation context.

    When ``direct_only=True``, uses GPU path attribution to filter out
    multi-bounce ghosts and mechanical/bevel stray light before computing
    spot metrics.
    """
    from telescope_sim.analysis.attribution import classify_hits

    train.build(update_bvh_cache=False)
    masks = train.solid_nominal_masks() if direct_only else None
    metrics_list: List[SpotMetrics] = []
    hits_list: List[FocalPlaneHits] = []

    with Simulation(train.detector, seed=seed, wavelengths=train.wavelengths) as sim:
        for idx, (tx, ty) in enumerate(field_angles_deg):
            p = single_star(
                nphotons_per_star,
                cfg,
                theta_x_deg=tx,
                theta_y_deg=ty,
                wavelength=wavelength,
                seed=seed + idx * 1000,
            )
            hits = capture_focal_plane(
                sim,
                p,
                cfg,
                record_attribution=direct_only,
                solid_nominal_masks=masks,
            )
            if direct_only:
                rep = classify_hits(hits, train)
                hits = hits.subset(rep.direct_mask)
            metrics_list.append(analyze_spot(hits, tx, ty))
            hits_list.append(hits)

    return metrics_list, hits_list


def plot_spot_diagram_grid(
    metrics_list: Sequence[SpotMetrics],
    hits_list: Sequence[FocalPlaneHits],
    path: Union[str, Path],
    box_half_um: Optional[float] = None,
    airy_radius_um: Optional[float] = 2.68,
    title: str = "Spot Diagrams vs. Field Angle (Bare Quattro 200P f/4)",
    dpi: int = 160,
) -> Path:
    """Render a row/grid of spot diagrams with Airy disk reference and metrics."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(metrics_list)
    ncols = min(n, 5)
    nrows = int(np.ceil(n / ncols))

    if box_half_um is None:
        max_geo = max(m.geo_radius_um for m in metrics_list if np.isfinite(m.geo_radius_um))
        box_half_um = max(25.0, 1.25 * max_geo)

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.6 * nrows), squeeze=False)
    for idx in range(nrows * ncols):
        ax = axes[idx // ncols, idx % ncols]
        if idx >= n:
            ax.axis("off")
            continue
        m = metrics_list[idx]
        h = hits_list[idx]
        du = (h.u_mm - m.centroid_u_mm) * 1e3
        dv = (h.v_mm - m.centroid_v_mm) * 1e3
        # Subsample scatter if very dense for fast crisp plotting
        if len(du) > 12_000:
            step = len(du) // 12_000
            du, dv = du[::step], dv[::step]

        ax.scatter(du, dv, s=0.6, alpha=0.35, color="#38bdf8", edgecolors="none")
        if airy_radius_um is not None:
            circ = plt.Circle((0, 0), airy_radius_um, fill=False, color="#fbbf24", lw=1.0, ls="--")
            ax.add_patch(circ)
        ax.set_xlim(-box_half_um, box_half_um)
        ax.set_ylim(-box_half_um, box_half_um)
        ax.set_aspect("equal")
        ax.set_facecolor("#0b1020")
        ax.grid(True, color="#1e293b", lw=0.6)
        ang_r = np.hypot(m.theta_x_deg, m.theta_y_deg)
        r_mm = np.hypot(m.centroid_u_mm, m.centroid_v_mm)
        ax.set_title(f"$\\theta$={ang_r:.2f}° (r={r_mm:.1f} mm)", fontsize=10)
        ax.text(
            0.03, 0.96,
            f"RMS: {m.rms_radius_um:.1f} µm\nEE50: {m.ee50_um:.1f} µm\nEE80: {m.ee80_um:.1f} µm",
            transform=ax.transAxes,
            va="top", ha="left", fontsize=8, color="#e2e8f0",
            bbox=dict(boxstyle="round,pad=0.25", fc="#0f172a", ec="#334155", alpha=0.85),
        )
        ax.set_xlabel("Δu (µm)", fontsize=8)
        ax.set_ylabel("Δv (µm)", fontsize=8)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def through_focus_sweep(
    cfg_base: Quattro200PConfig,
    offsets_mm: Sequence[float],
    nphotons: int = 40_000,
    theta_deg: Tuple[float, float] = (0.0, 0.0),
    wavelength: float = 550.0,
    seed: int = 42,
) -> ThroughFocusResult:
    """Sweep ``focal_plane_offset_mm`` and measure RMS / EE50 / EE80 vs. defocus."""
    offs = np.asarray(offsets_mm, dtype=np.float64)
    rms_arr = np.empty_like(offs)
    ee50_arr = np.empty_like(offs)
    ee80_arr = np.empty_like(offs)

    for i, off in enumerate(offs):
        cfg = replace(cfg_base, focal_plane_offset_mm=float(off))
        train = build_quattro200p(cfg, build_bvh=True)
        with Simulation(train.detector, seed=seed + i, wavelengths=train.wavelengths) as sim:
            p = single_star(
                nphotons,
                cfg,
                theta_x_deg=theta_deg[0],
                theta_y_deg=theta_deg[1],
                wavelength=wavelength,
                seed=seed + i,
            )
            hits = capture_focal_plane(sim, p, cfg)
        m = analyze_spot(hits, theta_deg[0], theta_deg[1])
        rms_arr[i] = m.rms_radius_um
        ee50_arr[i] = m.ee50_um
        ee80_arr[i] = m.ee80_um

    best_i = int(np.nanargmin(rms_arr))
    return ThroughFocusResult(
        offsets_mm=offs,
        rms_radii_um=rms_arr,
        ee50_um=ee50_arr,
        ee80_um=ee80_arr,
        best_offset_mm=float(offs[best_i]),
        best_rms_um=float(rms_arr[best_i]),
    )


def plot_through_focus(
    res: ThroughFocusResult,
    path: Union[str, Path],
    title: str = "Through-Focus Sweep",
    dpi: int = 160,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(res.offsets_mm, res.rms_radii_um, "o-", lw=2, label="RMS radius")
    ax.plot(res.offsets_mm, res.ee50_um, "s--", lw=1.5, label="EE50 radius")
    ax.plot(res.offsets_mm, res.ee80_um, "^:", lw=1.5, label="EE80 radius")
    ax.axvline(res.best_offset_mm, color="#ef4444", ls="--", lw=1.1,
               label=f"Best focus: {res.best_offset_mm:+.3f} mm (RMS {res.best_rms_um:.2f} µm)")
    ax.set_xlabel("Focal Plane Offset Δx (mm)")
    ax.set_ylabel("Spot Radius (µm)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def flat_field_vignetting(
    train: OpticalTrain,
    cfg: Quattro200PConfig,
    nphotons: int = 2_000_000,
    max_half_angle_deg: float = 2.0,
    grid_shape: Tuple[int, int] = (96, 144),
    wavelength: float = 550.0,
    seed: int = 42,
) -> VignettingResult:
    """Measure 2D and azimuthally averaged radial flat-field vignetting."""
    train.build(update_bvh_cache=False)
    with Simulation(train.detector, seed=seed, wavelengths=train.wavelengths) as sim:
        p = flat_field(
            nphotons,
            cfg,
            max_half_angle_deg=max_half_angle_deg,
            lambertian=True,
            wavelength=wavelength,
            seed=seed,
        )
        hits = capture_focal_plane(sim, p, cfg)

    fp_img = bin_hits_to_image(
        hits,
        width_mm=cfg.detector_width_u,
        height_mm=cfg.detector_height_v,
        shape=grid_shape,
    )

    # Pixel centers
    u_c = 0.5 * (fp_img.u_edges_mm[:-1] + fp_img.u_edges_mm[1:])
    v_c = 0.5 * (fp_img.v_edges_mm[:-1] + fp_img.v_edges_mm[1:])
    uu, vv = np.meshgrid(u_c, v_c)
    rr = np.hypot(uu, vv)

    # Normalize to central 2.5 mm radius mean
    center_mask = rr <= 2.5
    center_val = float(np.mean(fp_img.data[center_mask])) if np.any(center_mask) else float(np.max(fp_img.data))
    rel_2d = fp_img.data / max(center_val, 1e-12)

    r_max = float(np.hypot(0.5 * cfg.detector_width_u, 0.5 * cfg.detector_height_v))
    r_edges = np.linspace(0.0, r_max, 28)
    r_mids = 0.5 * (r_edges[:-1] + r_edges[1:])
    prof = np.empty(len(r_mids), dtype=np.float64)
    for k in range(len(r_mids)):
        m = (rr >= r_edges[k]) & (rr < r_edges[k + 1])
        prof[k] = float(np.mean(rel_2d[m])) if np.any(m) else np.nan

    return VignettingResult(
        image=fp_img,
        rel_map_2d=rel_2d.astype(np.float32),
        radii_mm=r_mids,
        radial_profile=prof,
    )


def plot_vignetting(
    res: VignettingResult,
    path: Union[str, Path],
    title: str = "Flat-Field Relative Illumination & Vignetting",
    dpi: int = 160,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    im = ax1.imshow(
        100.0 * res.rel_map_2d,
        origin="lower",
        extent=res.image.extent_mm,
        cmap="viridis",
        vmin=max(0.0, float(np.nanpercentile(100.0 * res.rel_map_2d, 1))),
        vmax=105.0,
        aspect="equal",
    )
    ax1.set_xlabel("Focal Plane u (mm)")
    ax1.set_ylabel("Focal Plane v (mm)")
    ax1.set_title("2D Relative Illumination (%)")
    fig.colorbar(im, ax=ax1, label="Illumination (%)")

    valid = np.isfinite(res.radial_profile)
    ax2.plot(res.radii_mm[valid], 100.0 * res.radial_profile[valid], "o-", lw=2, color="#2563eb")
    ax2.axhline(100.0, color="gray", ls=":", lw=1)
    ax2.set_xlabel("Off-Axis Distance r (mm)")
    ax2.set_ylabel("Relative Illumination (%)")
    ax2.set_title("Azimuthally Averaged Vignetting Profile")
    ax2.set_ylim(0.0, 108.0)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path
