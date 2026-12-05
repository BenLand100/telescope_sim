#!/usr/bin/env python
"""Generate all figures and quantitative metrics for the telescope_sim README.

Produces 7 publication-quality figures in ``docs/images/`` covering:
  0) Geometry design & visualization (full Quattro 200P imaging train cutaway + ray fans)
  1) Vignetting & geometric optics (2D APS-C flat field, bare vs. full-train radial falloff, through-focus)
  2) Coma corrector spot diagrams (bare f/4 Newtonian vs. 4-element GPU coma corrector, RGB polychromatic)
  3) Wave-optics PSF & Airy diffraction (3D Chroma pupil, Airy rings + spider/clip spikes, seeing, off-axis coma)
  4) Simulated APS-C starfield with bright stars & broadband 3D diffraction spikes (+ zoomed bright-star ROI)
  5) Stray-light attribution & mitigation (3D origin map + replayed ray tracks; lens hood/flocking & BBAR/edge mitigation)
"""

from pathlib import Path
from timeit import default_timer as timer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
from chroma.sim import Simulation

from telescope_sim.analysis import (
    bin_hits_to_image,
    classify_hits,
    compute_broadband_diffraction_psf,
    compute_diffraction_psf,
    convolve_focal_plane_with_psf,
    convolve_with_seeing,
    flat_field_vignetting,
    plot_ota_cutaway,
    plot_stray_light_origins_3d,
    replay_focal_plane_roi,
    spot_diagram_sweep,
    stretch_image,
    through_focus_sweep,
    trace_fan_rays,
)
from telescope_sim.analysis.imaging import bin_attribution_to_sensor
from telescope_sim.instruments import (
    ComaCorrectorConfig,
    Quattro200PConfig,
    build_quattro200p,
)
from telescope_sim.sources import (
    capture_focal_plane,
    flat_field,
    single_star,
    star_field,
    synthetic_star_catalog,
)

OUT_DIR = Path("docs/images")

BG_FIG = "#0f172a"
BG_AX = "#0b1120"
FG_TEXT = "#f8fafc"
FG_SUB = "#cbd5e1"
GRID_COL = "#1e293b"
SPINE_COL = "#334155"


def style_dark_ax(ax):
    ax.set_facecolor(BG_AX)
    ax.tick_params(colors=FG_SUB, labelsize=8.5)
    ax.xaxis.label.set_color(FG_TEXT)
    ax.yaxis.label.set_color(FG_TEXT)
    ax.title.set_color(FG_TEXT)
    for sp in ax.spines.values():
        sp.set_color(SPINE_COL)


def gen_00_geometry(out_dir: Path):
    print("\n=== [0] Geometry Design & Visualization ===")
    cfg = Quattro200PConfig.with_imaging_train(active_filter="L", include_lens_hood=True)
    train = build_quattro200p(cfg, build_bvh=True)
    print(train.summary())

    rays = trace_fan_rays(
        train, cfg, field_angles_deg=((0.0, 0.0), (0.65, 0.0)), n_rays_per_angle=11
    )
    out_path = plot_ota_cutaway(
        train,
        cfg,
        out_dir / "00_geometry_cutaway.png",
        ray_groups=rays,
        title="Quattro 200P Full Imaging Train: 12\" Hood + 8\" f/4 OTA + 4-El CC + ZWO 7×2\" EFW + ASI2600MM",
        dpi=160,
    )
    print(f"  Saved {out_path}")
    return cfg, train


def gen_01_vignetting_and_geometric(out_dir: Path, cfg_full: Quattro200PConfig, train_full):
    print("\n=== [1] Vignetting & Geometric Optics ===")
    # Bare OTA for radial comparison
    cfg_bare = Quattro200PConfig(
        focuser_travel_mm=15.0,
        mirror_coating="raq",
        tube_interior="matte_black",
        include_lens_hood=True,
    )
    train_bare = build_quattro200p(cfg_bare, build_bvh=True)

    vig_bare = flat_field_vignetting(
        train_bare, cfg_bare, nphotons=30_000_000, max_half_angle_deg=1.35, grid_shape=(32, 48), seed=101
    )
    vig_full = flat_field_vignetting(
        train_full, cfg_full, nphotons=40_000_000, max_half_angle_deg=1.35, grid_shape=(32, 48), seed=102
    )

    # Through-focus sweep on bare f/4 parabolic primary (ideal absorber for crisp geometric focus)
    cfg_tf = Quattro200PConfig(
        focuser_travel_mm=15.0,
        mirror_coating="ideal",
        tube_interior="ideal_absorber",
    )
    tf_offsets = np.linspace(-0.25, 0.25, 11)
    tf_res = through_focus_sweep(cfg_tf, tf_offsets, nphotons=25_000, theta_deg=(0.0, 0.0), seed=55)

    bare_corner = float(np.nanmean(vig_bare.radial_profile[-2:])) * 100.0
    full_corner = float(np.nanmean(vig_full.radial_profile[-2:])) * 100.0
    print(f"  Bare OTA APS-C corner illumination:   {bare_corner:.1f}%")
    print(f"  Full train APS-C corner illumination: {full_corner:.1f}%")
    print(f"  On-axis best focus: offset={tf_res.best_offset_mm:+.3f} mm, RMS={tf_res.best_rms_um:.2f} um")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), gridspec_kw={"width_ratios": [1.25, 1.05, 1.0]})
    fig.patch.set_facecolor(BG_FIG)
    for ax in axes:
        style_dark_ax(ax)

    # Panel 1: 2D Relative Illumination (Full Imaging Train)
    im = axes[0].imshow(
        vig_full.rel_map_2d * 100.0,
        origin="lower",
        extent=vig_full.image.extent_mm,
        cmap="viridis",
        vmin=45.0,
        vmax=102.0,
        aspect="equal",
    )
    # Smooth contours slightly so Monte Carlo shot noise doesn't jitter iso-illumination rings
    from scipy.ndimage import gaussian_filter
    u_c = 0.5 * (vig_full.image.u_edges_mm[:-1] + vig_full.image.u_edges_mm[1:])
    v_c = 0.5 * (vig_full.image.v_edges_mm[:-1] + vig_full.image.v_edges_mm[1:])
    smooth_pct = gaussian_filter(vig_full.rel_map_2d * 100.0, sigma=1.6)
    cs = axes[0].contour(
        u_c, v_c, smooth_pct, levels=[75, 85, 95], colors="white", linewidths=1.1, alpha=0.9
    )
    axes[0].clabel(cs, fmt="%d%%", fontsize=7.5, colors="white")
    cb = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    cb.set_label("Relative Illumination (%)", color=FG_TEXT, fontsize=8.5)
    cb.ax.tick_params(colors=FG_SUB, labelsize=8)
    axes[0].set_xlabel("Sensor u (mm)")
    axes[0].set_ylabel("Sensor v (mm)")
    axes[0].set_title("2D APS-C Flat Field (Full Imaging Train)")

    # Panel 2: Radial Illumination Comparison
    axes[1].plot(
        vig_bare.radii_mm,
        vig_bare.radial_profile * 100.0,
        "o-",
        color="#38bdf8",
        lw=2.0,
        ms=3.5,
        label=f"Bare 200P OTA (corner {bare_corner:.0f}%)",
    )
    axes[1].plot(
        vig_full.radii_mm,
        vig_full.radial_profile * 100.0,
        "s-",
        color="#f59e0b",
        lw=2.0,
        ms=3.5,
        label=f"Full Train: CC + 2\" EFW (corner {full_corner:.0f}%)",
    )
    axes[1].axvline(14.15, color="#f43f5e", ls="--", lw=1.1, alpha=0.8, label="APS-C corner (14.15 mm)")
    axes[1].set_xlim(0.0, 14.8)
    axes[1].set_ylim(50.0, 105.0)
    axes[1].set_xlabel("Field Radius r (mm)")
    axes[1].set_ylabel("Relative Illumination (%)")
    axes[1].set_title("Radial Vignetting Profile (APS-C)")
    axes[1].grid(True, color=GRID_COL, lw=0.7)
    axes[1].legend(loc="lower left", fontsize=8.0, facecolor="#1e293b", edgecolor=SPINE_COL, labelcolor=FG_TEXT)

    # Panel 3: Through-Focus Sweep
    axes[2].plot(tf_res.offsets_mm, tf_res.rms_radii_um, "o-", color="#38bdf8", lw=2.0, ms=4, label="RMS radius")
    axes[2].plot(tf_res.offsets_mm, tf_res.ee50_um, "s--", color="#22c55e", lw=1.5, ms=3.5, label="EE50 radius")
    axes[2].plot(tf_res.offsets_mm, tf_res.ee80_um, "^:", color="#facc15", lw=1.5, ms=3.5, label="EE80 radius")
    axes[2].axvline(
        tf_res.best_offset_mm,
        color="#f43f5e",
        ls="--",
        lw=1.1,
        label=f"Best focus: {tf_res.best_offset_mm:+.3f} mm\n(RMS = {tf_res.best_rms_um:.2f} µm)",
    )
    axes[2].set_xlabel("Focal Plane Offset Δx (mm)")
    axes[2].set_ylabel("Spot Radius (µm)")
    axes[2].set_title("On-Axis Through-Focus Curve (f/4)")
    axes[2].grid(True, color=GRID_COL, lw=0.7)
    axes[2].legend(loc="upper center", fontsize=7.8, facecolor="#1e293b", edgecolor=SPINE_COL, labelcolor=FG_TEXT)

    fig.suptitle(
        "Vignetting & Geometric Optics — Sky-Watcher Quattro 200P (200 mm f/4, 800 mm FL)",
        color=FG_TEXT,
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    out_path = out_dir / "01_vignetting_geometric_optics.png"
    fig.savefig(out_path, dpi=160, facecolor=BG_FIG)
    plt.close(fig)
    print(f"  Saved {out_path}")


def gen_02_coma_corrector_spots(out_dir: Path):
    print("\n=== [2] Coma Corrector Spot Diagrams (Polychromatic RGB) ===")
    angles = [(0.0, 0.0), (0.25, 0.0), (0.50, 0.0), (0.75, 0.0), (0.95, 0.0)]
    wls = [(486.1, "#38bdf8", "486 nm (F)"), (550.0, "#4ade80", "550 nm (V)"), (656.3, "#f87171", "656 nm (C)")]

    cfg_bare = Quattro200PConfig(
        focuser_travel_mm=15.0,
        mirror_coating="ideal",
        tube_interior="ideal_absorber",
        detector_width_u=32.0,
        detector_height_v=32.0,
    )
    train_bare = build_quattro200p(cfg_bare, build_bvh=True)

    cfg_cc = Quattro200PConfig.with_coma_corrector(
        ComaCorrectorConfig(ar_coating="ideal", lens_edges="ideal_absorber", barrel_interior="ideal_absorber"),
        mirror_coating="ideal",
        tube_interior="ideal_absorber",
        detector_width_u=32.0,
        detector_height_v=32.0,
    )
    train_cc = build_quattro200p(cfg_cc, build_bvh=True)

    # Trace 550nm for headline metrics + 3-wavelength spots for RGB visualization
    m_bare, _ = spot_diagram_sweep(train_bare, cfg_bare, angles, nphotons_per_star=30_000, wavelength=550.0, seed=42, direct_only=True)
    m_cc, _ = spot_diagram_sweep(train_cc, cfg_cc, angles, nphotons_per_star=30_000, wavelength=550.0, seed=42, direct_only=True)

    bare_rgb = []
    cc_rgb = []
    for wl, _, _ in wls:
        _, hb = spot_diagram_sweep(train_bare, cfg_bare, angles, nphotons_per_star=12_000, wavelength=wl, seed=43, direct_only=True)
        _, hc = spot_diagram_sweep(train_cc, cfg_cc, angles, nphotons_per_star=12_000, wavelength=wl, seed=44, direct_only=True)
        bare_rgb.append(hb)
        cc_rgb.append(hc)

    for mb, mc in zip(m_bare, m_cc):
        ratio = mb.rms_radius_um / max(mc.rms_radius_um, 1e-3)
        print(
            f"  theta={mb.theta_x_deg:4.2f} deg (r={abs(mc.centroid_u_mm):5.2f} mm): "
            f"Bare RMS={mb.rms_radius_um:5.2f} um -> CC RMS={mc.rms_radius_um:4.2f} um ({ratio:4.1f}x better)"
        )

    # Airy disk first dark ring radius at 550 nm, f/4: 1.22 * lambda * F = 2.68 um
    airy_r_um = 1.22 * 0.550 * 4.0
    box_half = 85.0  # shared +/- 85 um box so bare vs corrected contrast is unmistakable!

    fig, axes = plt.subplots(2, len(angles), figsize=(15.5, 6.4), sharex=True, sharey=True)
    fig.patch.set_facecolor(BG_FIG)

    rows = [
        ("Bare f/4 Parabolic Newtonian", m_bare, bare_rgb),
        ("4-Element GPU Coma Corrector", m_cc, cc_rgb),
    ]
    for row_idx, (row_label, metrics_row, rgb_hits) in enumerate(rows):
        for col_idx, m in enumerate(metrics_row):
            ax = axes[row_idx, col_idx]
            style_dark_ax(ax)
            cu, cv = m.centroid_u_mm, m.centroid_v_mm

            for (wl, col, wl_lbl), hits_list in zip(wls, rgb_hits):
                h = hits_list[col_idx]
                du = (h.u_mm - cu) * 1e3
                dv = (h.v_mm - cv) * 1e3
                step = max(1, len(du) // 1800)
                ax.scatter(du[::step], dv[::step], s=2.2, alpha=0.55, color=col, edgecolors="none", label=wl_lbl if (row_idx == 0 and col_idx == 0) else None)

            # Airy disk & IMX571 3.76 um pixel reference
            ax.add_patch(Circle((0, 0), airy_r_um, fill=False, ec="#facc15", lw=1.0, ls="-", zorder=5))
            ax.add_patch(Rectangle((-1.88, -1.88), 3.76, 3.76, fill=False, ec="#e2e8f0", lw=0.8, ls="--", zorder=5))

            ax.set_xlim(-box_half, box_half)
            ax.set_ylim(-box_half, box_half)
            ax.set_aspect("equal")
            ax.grid(True, color=GRID_COL, lw=0.6)

            if row_idx == 0:
                ax.set_title(f"θ = {m.theta_x_deg:.2f}° (r = {abs(m.centroid_u_mm):.1f} mm)", fontsize=9.5, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(f"{row_label}\nΔv (µm)", fontsize=9.0, fontweight="bold")
            if row_idx == 1:
                ax.set_xlabel("Δu (µm)", fontsize=8.5)

            badge_col = "#fb7185" if (row_idx == 0 and m.rms_radius_um > 12.0) else "#4ade80"
            ax.text(
                0.04, 0.94,
                f"RMS: {m.rms_radius_um:.2f} µm\nEE80: {m.ee80_um:.1f} µm",
                transform=ax.transAxes,
                va="top", ha="left",
                fontsize=7.8,
                color=badge_col,
                bbox=dict(boxstyle="round,pad=0.25", fc="#0f172a", ec=SPINE_COL, alpha=0.85),
            )

    # Shared legend at top
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#38bdf8", ms=5, lw=0, label="486 nm (F)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#4ade80", ms=5, lw=0, label="550 nm (V)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#f87171", ms=5, lw=0, label="656 nm (C)"),
        plt.Line2D([0], [0], color="#facc15", lw=1.2, label=f"Airy disk (r = {airy_r_um:.2f} µm)"),
        plt.Line2D([0], [0], color="#e2e8f0", lw=1.0, ls="--", label="IMX571 pixel (3.76 µm)"),
    ]
    fig.legend(
        handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.945),
        fontsize=8.5, facecolor="#1e293b", edgecolor=SPINE_COL, labelcolor=FG_TEXT
    )
    fig.suptitle(
        "Polychromatic Spot Diagrams Across APS-C (±85 µm Shared Scale): Bare f/4 vs. 4-Element GPU Coma Corrector",
        color=FG_TEXT, fontsize=12.5, fontweight="bold", y=0.988,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out_path = out_dir / "02_coma_corrector_spots.png"
    fig.savefig(out_path, dpi=160, facecolor=BG_FIG)
    plt.close(fig)
    print(f"  Saved {out_path}")


def gen_03_wave_optics_psf(out_dir: Path):
    print("\n=== [3] Wave-Optics PSF & Airy Diffraction ===")
    cfg_psf = Quattro200PConfig(
        focuser_travel_mm=15.0,
        mirror_coating="ideal",
        tube_interior="ideal_absorber",
        include_spider=True,
        include_mirror_clips=True,
    )
    train_psf = build_quattro200p(cfg_psf, build_bvh=True)

    psf_on = compute_diffraction_psf(
        train_psf, cfg_psf, theta_x_deg=0.0, theta_y_deg=0.0,
        wavelength_nm=550.0, n_pupil=257, pad_factor=4, crop_half_um=55.0,
    )
    seeing_on = convolve_with_seeing(psf_on, cfg_psf, seeing_fwhm_arcsec=1.5)

    psf_off = compute_diffraction_psf(
        train_psf, cfg_psf, theta_x_deg=0.45, theta_y_deg=0.0,
        wavelength_nm=550.0, n_pupil=257, pad_factor=4, crop_half_um=80.0,
    )
    print(f"  On-axis Strehl ~ {psf_on.strehl_approx:.3f}, pixel={psf_on.psf_pixel_um:.3f} um")
    print(f"  Off-axis (0.45 deg) Strehl ~ {psf_off.strehl_approx:.3f}")

    fig, axes = plt.subplots(1, 4, figsize=(16.0, 4.3))
    fig.patch.set_facecolor(BG_FIG)
    for ax in axes:
        style_dark_ax(ax)

    # Panel 1: 3D Chroma Exit Pupil Mask
    axes[0].imshow(psf_on.pupil_mask.astype(np.float32), origin="lower", extent=psf_on.pupil_extent_mm, cmap="bone", interpolation="nearest")
    axes[0].set_title("3D Chroma Pupil Mask A(x,y)")
    axes[0].set_xlabel("x (mm)")
    axes[0].set_ylabel("y (mm)")

    # Panel 2: On-axis Diffraction PSF (log10)
    hw_on = 0.5 * psf_on.psf.shape[0] * psf_on.psf_pixel_um
    on_ext = [-hw_on, hw_on, -hw_on, hw_on]
    log_on = np.log10(np.clip(psf_on.psf / np.max(psf_on.psf), 1e-6, 1.0))
    im1 = axes[1].imshow(log_on, origin="lower", extent=on_ext, cmap="inferno", vmin=-5.5, vmax=0.0)
    axes[1].set_title(f"On-Axis Diffraction PSF\n(550 nm, Strehl ≈ {psf_on.strehl_approx:.2f})")
    axes[1].set_xlabel("Δu (µm)")
    axes[1].set_ylabel("Δv (µm)")
    cb1 = fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cb1.set_label("log10(I / I_max)", color=FG_TEXT, fontsize=8)
    cb1.ax.tick_params(colors=FG_SUB, labelsize=7.5)

    # Panel 3: On-axis + 1.5" Seeing
    log_see = np.log10(np.clip(seeing_on / np.max(seeing_on), 1e-5, 1.0))
    im2 = axes[2].imshow(log_see, origin="lower", extent=on_ext, cmap="inferno", vmin=-4.5, vmax=0.0)
    axes[2].set_title("On-Axis + 1.5\" Seeing\n(Spider Spikes Preserved)")
    axes[2].set_xlabel("Δu (µm)")
    axes[2].set_ylabel("Δv (µm)")
    cb2 = fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    cb2.set_label("log10(I / I_max)", color=FG_TEXT, fontsize=8)
    cb2.ax.tick_params(colors=FG_SUB, labelsize=7.5)

    # Panel 4: Off-axis (0.45 deg) Wave-Optics Coma PSF
    hw_off = 0.5 * psf_off.psf.shape[0] * psf_off.psf_pixel_um
    off_ext = [-hw_off, hw_off, -hw_off, hw_off]
    log_off = np.log10(np.clip(psf_off.psf / np.max(psf_off.psf), 1e-5, 1.0))
    im3 = axes[3].imshow(log_off, origin="lower", extent=off_ext, cmap="inferno", vmin=-4.5, vmax=0.0)
    axes[3].set_title(f"Off-Axis (0.45°) Coma PSF\n(Bare f/4, Strehl ≈ {psf_off.strehl_approx:.2f})")
    axes[3].set_xlabel("Δu (µm)")
    axes[3].set_ylabel("Δv (µm)")
    cb3 = fig.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)
    cb3.set_label("log10(I / I_max)", color=FG_TEXT, fontsize=8)
    cb3.ax.tick_params(colors=FG_SUB, labelsize=7.5)

    fig.suptitle(
        "Wave-Optics Diffraction PSF via 3D Chroma Pupil & OPD Wavefront FFT (Airy Rings, 4-Vane Spider & Mirror Clips)",
        color=FG_TEXT, fontsize=12.0, fontweight="bold", y=0.99,
    )
    fig.tight_layout()
    out_path = out_dir / "03_wave_optics_psf.png"
    fig.savefig(out_path, dpi=160, facecolor=BG_FIG)
    plt.close(fig)
    print(f"  Saved {out_path}")
    return cfg_psf, train_psf


def gen_04_starfield(out_dir: Path, cfg_psf: Quattro200PConfig, train_psf):
    print("\n=== [4] Simulated APS-C Starfield with Bright Star & Diffraction Spikes ===")
    # Use coma-corrected Quattro 200P so stars are sharp across the entire APS-C frame!
    cfg_sf = Quattro200PConfig.with_coma_corrector(
        ComaCorrectorConfig(ar_coating="broadband", lens_edges="blackened", barrel_interior="anodized"),
        mirror_coating="raq",
        tube_interior="flocking",
        include_lens_hood=True,
    )
    train_sf = build_quattro200p(cfg_sf, build_bvh=True)

    cat_angles, cat_fluxes, cat_wls = synthetic_star_catalog(n_stars=75, seed=2026)
    bright_angles = np.array([[-0.18, 0.08], [0.40, -0.18], [-0.52, -0.24]], dtype=np.float64)
    bright_fluxes = np.array([130.0, 32.0, 16.0], dtype=np.float64)
    bright_wls = np.array([530.0, 480.0, 610.0], dtype=np.float32)

    all_angles = np.vstack([bright_angles, cat_angles])
    all_fluxes = np.concatenate([bright_fluxes, cat_fluxes])
    all_wls = np.concatenate([bright_wls, cat_wls])

    with Simulation(train_sf.detector, seed=88, wavelengths=train_sf.wavelengths) as sim:
        photons_sf = star_field(
            5_000_000, cfg_sf, all_angles, fluxes=all_fluxes, star_wavelengths=all_wls, seed=88
        )
        hits_sf = capture_focal_plane(sim, photons_sf, cfg_sf)

    img_sf = bin_hits_to_image(
        hits_sf, width_mm=cfg_sf.detector_width_u, height_mm=cfg_sf.detector_height_v, shape=(800, 1200)
    )
    psf_kernel, _ = compute_broadband_diffraction_psf(
        train_psf,
        cfg_psf,
        wavelengths_nm=(450.0, 500.0, 550.0, 600.0, 650.0),
        n_pupil=1025,
        n_fft=2048,
        seeing_fwhm_arcsec=1.2,
        pixel_size_um=img_sf.pixel_size_u_um,
        half_width_mm=2.4,
    )
    img_sf_diff = convolve_focal_plane_with_psf(img_sf, psf_kernel)

    # Zoomed 5x5 mm ROI around the brightest star
    u_star = cfg_sf.focal_length * np.tan(np.deg2rad(bright_angles[0, 0]))
    v_star = cfg_sf.focal_length * np.tan(np.deg2rad(bright_angles[0, 1]))
    img_zoom = bin_hits_to_image(
        hits_sf, width_mm=5.0, height_mm=5.0, pixel_size_um=8.0, center_uv_mm=(u_star, v_star)
    )
    psf_zoom, _ = compute_broadband_diffraction_psf(
        train_psf,
        cfg_psf,
        wavelengths_nm=(450.0, 500.0, 550.0, 600.0, 650.0),
        n_pupil=1025,
        n_fft=2048,
        seeing_fwhm_arcsec=0.95,
        pixel_size_um=img_zoom.pixel_size_u_um,
        half_width_mm=2.2,
    )
    img_zoom_diff = convolve_focal_plane_with_psf(img_zoom, psf_zoom)

    print(f"  Starfield detected {hits_sf.n_detected:,} / {hits_sf.n_emitted:,} photons")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.patch.set_facecolor(BG_FIG)
    for ax in (ax1, ax2):
        style_dark_ax(ax)

    vmax_sf = float(np.max(img_sf_diff.data)) * 0.00035
    ax1.imshow(
        stretch_image(img_sf_diff.data, mode="asinh", vmin=0.0, vmax=vmax_sf, asinh_a=0.0008),
        origin="lower",
        extent=img_sf_diff.extent_mm,
        cmap="inferno",
        aspect="equal",
    )
    # Mark zoom ROI box on full field
    ax1.add_patch(
        Rectangle((u_star - 2.5, v_star - 2.5), 5.0, 5.0, fill=False, ec="#38bdf8", lw=1.1, ls="--")
    )
    ax1.set_xlabel("Sensor u (mm)")
    ax1.set_ylabel("Sensor v (mm)")
    ax1.set_title("Full APS-C Field (23.5 × 15.7 mm, Coma-Corrected)")

    vmax_zoom = float(np.max(img_zoom_diff.data)) * 0.00022
    ax2.imshow(
        stretch_image(img_zoom_diff.data, mode="asinh", vmin=0.0, vmax=vmax_zoom, asinh_a=0.0006),
        origin="lower",
        extent=img_zoom_diff.extent_mm,
        cmap="inferno",
        aspect="equal",
    )
    ax2.set_xlabel("Sensor u (mm)")
    ax2.set_ylabel("Sensor v (mm)")
    ax2.set_title("Bright Star 5×5 mm ROI (8 µm/px) — Spider Spikes & Clip Flares")

    fig.suptitle(
        "Simulated APS-C Starfield — Quattro 200P f/4 + 4-Element Corrector (Broadband 3D Wave-Optics Spikes)",
        color=FG_TEXT, fontsize=12.2, fontweight="bold", y=0.985,
    )
    fig.tight_layout()
    out_path = out_dir / "04_starfield_diffraction_spikes.png"
    fig.savefig(out_path, dpi=160, facecolor=BG_FIG)
    plt.close(fig)
    print(f"  Saved {out_path}")


def gen_05_stray_light_and_mitigation(out_dir: Path):
    print("\n=== [5] Stray-Light Attribution & Mitigation (Property Changes) ===")

    # --- Part A: 3D Origin Mapping & Ray-Track Replay on Unmitigated Baseline ---
    # Baseline: No lens hood, no knife-edge baffles, matte_black OTA tube, uncoated corrector lenses, bare edges
    cfg_base = Quattro200PConfig.with_imaging_train(
        active_filter="L",
        include_lens_hood=False,
        include_baffles=False,
        tube_interior="matte_black",
        corrector=ComaCorrectorConfig(
            ar_coating="uncoated",
            lens_edges="bare",
            barrel_interior="anodized",
        ),
    )
    train_base = build_quattro200p(cfg_base, build_bvh=True)
    masks_base = train_base.solid_nominal_masks()

    # Mitigated: 12" velvet-flocked lens hood, 6 knife-edge baffles, velvet-flocked OTA interior, BBAR coatings, blackened lens edges
    cfg_mit = Quattro200PConfig.with_imaging_train(
        active_filter="L",
        include_lens_hood=True,
        include_baffles=True,
        tube_interior="flocking",
        corrector=ComaCorrectorConfig(
            ar_coating="broadband",
            lens_edges="blackened",
            barrel_interior="anodized",
        ),
    )
    train_mit = build_quattro200p(cfg_mit, build_bvh=True)
    masks_mit = train_mit.solid_nominal_masks()

    # 1. Off-axis wide-angle stray light (3-35 deg annular sky) — Baseline vs. Mitigated
    with Simulation(train_base.detector, seed=5001, wavelengths=train_base.wavelengths) as sim_b:
        ph_wide_b = flat_field(
            3_000_000, cfg_base, min_half_angle_deg=3.0, max_half_angle_deg=35.0,
            wavelength=550.0, seed=5001,
        )
        hits_wide_b = capture_focal_plane(
            sim_b, ph_wide_b, cfg_base,
            record_attribution=True, solid_nominal_masks=masks_base, max_steps=45, use_weights=True,
        )
        rep_wide_b = classify_hits(hits_wide_b, train_base, use_weights=True)
        print("\n[Baseline 3-35 deg off-axis stray]")
        print(rep_wide_b.summary())

        stray_tracks = replay_focal_plane_roi(
            sim_b, ph_wide_b, rep_wide_b,
            kind="mechanical_stray", max_tracks=22, max_steps=45, use_weights=True, seed=9,
        )
        p_3d = plot_stray_light_origins_3d(
            rep_wide_b,
            train_base,
            cfg_base,
            out_dir / "05a_stray_light_origins_3d.png",
            replay_tracks=stray_tracks,
            title="Baseline (No Hood, No Baffles, Matte-Black Tube) — 3°–35° Stray-Light 3D Origins & Replayed Tracks",
            dpi=160,
        )
        print(f"  Saved {p_3d}")

        # Bright star optical ghosts on Baseline (uncoated lenses + bare edges)
        ph_star_b = single_star(1_500_000, cfg_base, theta_x_deg=0.30, theta_y_deg=0.0, wavelength=550.0, seed=5002)
        hits_star_b = capture_focal_plane(
            sim_b, ph_star_b, cfg_base,
            record_attribution=True, solid_nominal_masks=masks_base, max_steps=45, use_weights=True,
        )
        rep_star_b = classify_hits(hits_star_b, train_base, use_weights=True)
        print("\n[Baseline Bright Star (Uncoated CC + Bare Edges)]")
        print(rep_star_b.summary())

    with Simulation(train_mit.detector, seed=5001, wavelengths=train_mit.wavelengths) as sim_m:
        ph_wide_m = flat_field(
            3_000_000, cfg_mit, min_half_angle_deg=3.0, max_half_angle_deg=35.0,
            wavelength=550.0, seed=5001,
        )
        hits_wide_m = capture_focal_plane(
            sim_m, ph_wide_m, cfg_mit,
            record_attribution=True, solid_nominal_masks=masks_mit, max_steps=45, use_weights=True,
        )
        rep_wide_m = classify_hits(hits_wide_m, train_mit, use_weights=True)
        print("\n[Mitigated 3-35 deg off-axis stray (12\" Hood + 6 Baffles + Flocked OTA)]")
        print(rep_wide_m.summary())

        # Bright star optical ghosts on Mitigated (BBAR coatings + blackened edges)
        ph_star_m = single_star(1_500_000, cfg_mit, theta_x_deg=0.30, theta_y_deg=0.0, wavelength=550.0, seed=5002)
        hits_star_m = capture_focal_plane(
            sim_m, ph_star_m, cfg_mit,
            record_attribution=True, solid_nominal_masks=masks_mit, max_steps=45, use_weights=True,
        )
        rep_star_m = classify_hits(hits_star_m, train_mit, use_weights=True)
        print("\n[Mitigated Bright Star (BBAR CC + Blackened Edges)]")
        print(rep_star_m.summary())

    # --- Part B: Before / After Mitigation Figure (2x2 + shared log scales) ---
    maps_wide_b = bin_attribution_to_sensor(rep_wide_b, camera=cfg_base.camera, binning=48, use_weights=True)
    maps_wide_m = bin_attribution_to_sensor(rep_wide_m, camera=cfg_mit.camera, binning=48, use_weights=True)
    maps_star_b = bin_attribution_to_sensor(rep_star_b, camera=cfg_base.camera, binning=32, use_weights=True)
    maps_star_m = bin_attribution_to_sensor(rep_star_m, camera=cfg_mit.camera, binning=32, use_weights=True)

    stray_reduction = rep_wide_b.total_flux / max(rep_wide_m.total_flux, 1e-12)
    ghost_reduction = rep_star_b.ghost_fraction / max(rep_star_m.ghost_fraction, 1e-12)
    print(f"\n  >>> Off-axis 3-35 deg stray flux reduction: {stray_reduction:.1f}x "
          f"({rep_wide_b.total_flux:.2f} -> {rep_wide_m.total_flux:.2f})")
    print(f"  >>> Bright-star optical ghost reduction:    {ghost_reduction:.1f}x "
          f"({100*rep_star_b.ghost_fraction:.3f}% -> {100*rep_star_m.ghost_fraction:.4f}%)")

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    fig.patch.set_facecolor(BG_FIG)
    for ax in axes.ravel():
        style_dark_ax(ax)

    # Row 0: Off-Axis 3-35 deg Stray Light (Shared Log Scale)
    vmax_w = max(float(np.max(maps_wide_b["total"].data)), float(np.max(maps_wide_m["total"].data)), 1e-6)
    axes[0, 0].imshow(
        stretch_image(maps_wide_b["total"].data, mode="log", vmin=0.0, vmax=vmax_w, log_a=200.0),
        origin="lower", extent=maps_wide_b["total"].extent_mm, cmap="inferno",
    )
    axes[0, 0].set_title(
        f"Baseline: No Hood, No Baffles, Matte-Black OTA\n3°–35° Stray Flux = {rep_wide_b.total_flux:.2f} ({hits_wide_b.n_detected:,} hits)",
        fontsize=10.0, fontweight="bold",
    )
    axes[0, 0].set_ylabel("Off-Axis Sky (3°–35°)\nSensor v (mm)", fontsize=9.5, fontweight="bold")
    axes[0, 0].set_xlabel("Sensor u (mm)")

    axes[0, 1].imshow(
        stretch_image(maps_wide_m["total"].data, mode="log", vmin=0.0, vmax=vmax_w, log_a=200.0),
        origin="lower", extent=maps_wide_m["total"].extent_mm, cmap="inferno",
    )
    axes[0, 1].set_title(
        f"Mitigated: 12\" Hood + 6 Baffles + Velvet Flocking\n3°–35° Stray Flux = {rep_wide_m.total_flux:.2f} ({stray_reduction:.1f}× Lower!)",
        fontsize=10.0, fontweight="bold", color="#4ade80",
    )
    axes[0, 1].set_xlabel("Sensor u (mm)")
    axes[0, 1].set_ylabel("Sensor v (mm)")

    # Row 1: Bright-Star Optical Ghost Halo (Shared Log Scale)
    vmax_g = max(float(np.max(maps_star_b["ghost"].data)), float(np.max(maps_star_m["ghost"].data)), 1e-6)
    axes[1, 0].imshow(
        stretch_image(maps_star_b["ghost"].data, mode="log", vmin=0.0, vmax=vmax_g, log_a=800.0),
        origin="lower", extent=maps_star_b["ghost"].extent_mm, cmap="magma",
    )
    axes[1, 0].set_title(
        f"Baseline: Uncoated Corrector + Bare Lens Edges\nOptical Ghost Flux = {100.0 * rep_star_b.ghost_fraction:.2f}% of Star",
        fontsize=10.0, fontweight="bold",
    )
    axes[1, 0].set_ylabel("Bright-Star Optical Ghosts\nSensor v (mm)", fontsize=9.5, fontweight="bold")
    axes[1, 0].set_xlabel("Sensor u (mm)")

    axes[1, 1].imshow(
        stretch_image(maps_star_m["ghost"].data, mode="log", vmin=0.0, vmax=vmax_g, log_a=800.0),
        origin="lower", extent=maps_star_m["ghost"].extent_mm, cmap="magma",
    )
    axes[1, 1].set_title(
        f"Mitigated: BBAR Coatings + Blackened Lens Edges\nOptical Ghost Flux = {100.0 * rep_star_m.ghost_fraction:.3f}% ({ghost_reduction:.0f}× Lower!)",
        fontsize=10.0, fontweight="bold", color="#4ade80",
    )
    axes[1, 1].set_xlabel("Sensor u (mm)")
    axes[1, 1].set_ylabel("Sensor v (mm)")

    fig.suptitle(
        "Stray-Light & Optical Ghost Mitigation by Changing Optical/Mechanical Properties (Shared Log Scales)",
        color=FG_TEXT, fontsize=12.5, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = out_dir / "05b_stray_light_mitigation.png"
    fig.savefig(out_path, dpi=160, facecolor=BG_FIG)
    plt.close(fig)
    print(f"  Saved {out_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate README showcase figures.")
    parser.add_argument(
        "--only",
        nargs="+",
        type=int,
        default=None,
        help="Optional subset of section numbers (0..5) to regenerate.",
    )
    args = parser.parse_args()
    selected = set(args.only) if args.only else {0, 1, 2, 3, 4, 5}

    t0 = timer()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg_full = train_full = None
    if 0 in selected or 1 in selected:
        if 0 in selected:
            cfg_full, train_full = gen_00_geometry(OUT_DIR)
        else:
            cfg_full = Quattro200PConfig.with_imaging_train(active_filter="L", include_lens_hood=True)
            train_full = build_quattro200p(cfg_full, build_bvh=True)
    if 1 in selected:
        gen_01_vignetting_and_geometric(OUT_DIR, cfg_full, train_full)
    if 2 in selected:
        gen_02_coma_corrector_spots(OUT_DIR)
    cfg_psf = train_psf = None
    if 3 in selected or 4 in selected:
        if 3 in selected:
            cfg_psf, train_psf = gen_03_wave_optics_psf(OUT_DIR)
        else:
            cfg_psf = Quattro200PConfig(
                focuser_travel_mm=15.0,
                mirror_coating="ideal",
                tube_interior="ideal_absorber",
                include_spider=True,
                include_mirror_clips=True,
            )
            train_psf = build_quattro200p(cfg_psf, build_bvh=True)
    if 4 in selected:
        gen_04_starfield(OUT_DIR, cfg_psf, train_psf)
    if 5 in selected:
        gen_05_stray_light_and_mitigation(OUT_DIR)
    print(f"\nREADME assets generated in {timer() - t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
