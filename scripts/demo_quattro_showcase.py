#!/usr/bin/env python
"""End-to-end Phase 1-3 showcase for the Sky-Watcher Quattro 200P (8\" f/4) OTA.

Generates all outputs under ``outputs/quattro200p_showcase/``:
  1. Technical engineering cutaway + Chroma-traced ray overlay (PNG)
  2. Self-contained interactive Three.js 3D web viewer (HTML)
  3. Spot diagram grid across the APS-C field showing f/4 Newtonian coma (PNG)
  4. Through-focus sweep locating best focus (PNG)
  5. Wave-optics diffraction PSF with 3D pupil (secondary + 4-vane spider + clips + Airy rings) (PNG)
  6. Flat-field 2D & radial vignetting map (PNG + FITS)
  7. Simulated APS-C star-field image with asinh stretch (PNG + FITS)
"""

from pathlib import Path
from timeit import default_timer as timer

import numpy as np
from chroma.sim import Simulation

from telescope_sim.analysis import (
    bin_hits_to_image,
    compute_broadband_diffraction_psf,
    compute_diffraction_psf,
    convolve_focal_plane_with_psf,
    convolve_with_seeing,
    export_web_viewer_html,
    flat_field_vignetting,
    plot_diffraction_psf,
    plot_ota_cutaway,
    plot_spot_diagram_grid,
    plot_through_focus,
    plot_vignetting,
    save_fits,
    save_png,
    spot_diagram_sweep,
    through_focus_sweep,
    trace_fan_rays,
)
from telescope_sim.instruments.quattro200p import Quattro200PConfig, build_quattro200p
from telescope_sim.sources import (
    capture_focal_plane,
    star_field,
    synthetic_star_catalog,
)


def main():
    t0 = timer()
    out_dir = Path("outputs/quattro200p_showcase")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = Quattro200PConfig(
        focuser_travel_mm=15.0,
        mirror_coating="raq",
        tube_interior="matte_black",
        include_spider=True,
        include_mirror_clips=True,
        include_baffles=True,
        include_focuser=True,
    )
    train = build_quattro200p(cfg, build_bvh=True)
    print(train.summary())

    # 1 & 2. Engineering cutaway PNG + Interactive Web 3D HTML
    print("\n[1/6] Tracing ray fan & generating cutaway PNG + interactive 3D HTML...")
    ray_groups = trace_fan_rays(
        train, cfg, field_angles_deg=[(0.0, 0.0), (0.65, 0.0)], n_rays_per_angle=11
    )
    p_cut = plot_ota_cutaway(train, cfg, out_dir / "quattro200p_cutaway.png", ray_groups=ray_groups)
    p_html = export_web_viewer_html(train, out_dir / "quattro200p_3d_viewer.html", ray_groups=ray_groups)
    print(f"  Saved {p_cut} and {p_html}")

    # 3. Spot diagram grid across the APS-C field (0.0 -> 0.9 deg)
    print("\n[2/6] Running spot-diagram coma sweep across field...")
    # Use ideal absorber for clean geometric spot analysis
    cfg_spot = Quattro200PConfig(
        focuser_travel_mm=15.0,
        mirror_coating="ideal",
        tube_interior="ideal_absorber",
        detector_width_u=32.0,
        detector_height_v=32.0,
    )
    train_spot = build_quattro200p(cfg_spot, build_bvh=True)
    angles = [(0.0, 0.0), (0.25, 0.0), (0.50, 0.0), (0.75, 0.0), (0.95, 0.0)]
    metrics, hits_list = spot_diagram_sweep(train_spot, cfg_spot, angles, nphotons_per_star=50_000, seed=42)
    for m in metrics:
        print(
            f"  theta={m.theta_x_deg:4.2f} deg: u={m.centroid_u_mm:+6.2f} mm, "
            f"RMS={m.rms_radius_um:6.2f} um, EE50={m.ee50_um:5.2f} um, EE80={m.ee80_um:6.2f} um"
        )
    p_spot = plot_spot_diagram_grid(metrics, hits_list, out_dir / "spot_diagrams_coma.png")
    print(f"  Saved {p_spot}")

    # 4. Through-focus sweep
    print("\n[3/6] Running through-focus sweep...")
    tf_offsets = np.linspace(-0.30, 0.30, 13)
    tf_res = through_focus_sweep(cfg_spot, tf_offsets, nphotons=30_000, theta_deg=(0.0, 0.0), seed=55)
    print(f"  Best focus: offset={tf_res.best_offset_mm:+.3f} mm (RMS={tf_res.best_rms_um:.2f} um)")
    p_tf = plot_through_focus(tf_res, out_dir / "through_focus.png")
    print(f"  Saved {p_tf}")

    # 5. Wave-optics diffraction PSF (on-axis & off-axis)
    print("\n[4/6] Computing wave-optics diffraction PSF (3D Chroma pupil + OPD + 2D FFT)...")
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
    p_psf_on = plot_diffraction_psf(
        psf_on,
        out_dir / "diffraction_psf_on_axis.png",
        seeing_psf=seeing_on,
        title="Quattro 200P On-Axis Wave-Optics PSF (Airy Rings, 4-Vane Spider & Clips)",
    )
    print(f"  On-axis PSF Strehl ~ {psf_on.strehl_approx:.3f}, pixel={psf_on.psf_pixel_um:.3f} um -> {p_psf_on}")

    psf_off = compute_diffraction_psf(
        train_psf, cfg_psf, theta_x_deg=0.45, theta_y_deg=0.0,
        wavelength_nm=550.0, n_pupil=257, pad_factor=4, crop_half_um=90.0,
    )
    p_psf_off = plot_diffraction_psf(
        psf_off,
        out_dir / "diffraction_psf_off_axis.png",
        title="Quattro 200P Off-Axis (0.45°) Wave-Optics Coma PSF",
    )
    print(f"  Off-axis (0.45 deg) PSF Strehl ~ {psf_off.strehl_approx:.3f} -> {p_psf_off}")

    # 6. Flat-field vignetting map (4M photons over 1.35 deg cone covering APS-C)
    print("\n[5/6] Simulating flat-field vignetting (4,000,000 photons)...")
    vig = flat_field_vignetting(
        train, cfg, nphotons=4_000_000, max_half_angle_deg=1.35, grid_shape=(32, 48), seed=77
    )
    p_vig = plot_vignetting(vig, out_dir / "flat_field_vignetting.png")
    save_fits(vig.image, out_dir / "flat_field_vignetting.fits", metadata={"INSTRUME": "Quattro200P", "FOCLEN": cfg.focal_length})
    edge_illum = float(np.nanmean(vig.radial_profile[-3:])) * 100.0
    print(f"  APS-C corner illumination ~ {edge_illum:.1f}% of center -> {p_vig}")

    # 7. Simulated APS-C Star-Field Image with bright star + broadband 3D diffraction spikes!
    print("\n[6/6] Simulating APS-C star field with bright star & wave-optics diffraction spikes...")
    cat_angles, cat_fluxes, cat_wls = synthetic_star_catalog(n_stars=65, seed=2026)
    # Add 3 bright showcase stars (dominant mag ~2 star + two mag ~4-5 companions)
    bright_angles = np.array([[-0.18, 0.08], [0.38, -0.18], [-0.48, -0.26]], dtype=np.float64)
    bright_fluxes = np.array([120.0, 28.0, 14.0], dtype=np.float64)
    bright_wls = np.array([530.0, 480.0, 610.0], dtype=np.float32)

    all_angles = np.vstack([bright_angles, cat_angles])
    all_fluxes = np.concatenate([bright_fluxes, cat_fluxes])
    all_wls = np.concatenate([bright_wls, cat_wls])

    with Simulation(train.detector, seed=88, wavelengths=train.wavelengths) as sim:
        photons_sf = star_field(
            4_000_000, cfg, all_angles, fluxes=all_fluxes, star_wavelengths=all_wls, seed=88
        )
        hits_sf = capture_focal_plane(sim, photons_sf, cfg)

    img_sf = bin_hits_to_image(
        hits_sf, width_mm=cfg.detector_width_u, height_mm=cfg.detector_height_v, shape=(800, 1200)
    )
    psf_kernel, _ = compute_broadband_diffraction_psf(
        train_psf,
        cfg_psf,
        wavelengths_nm=(450.0, 500.0, 550.0, 600.0, 650.0),
        n_pupil=1025,
        n_fft=2048,
        seeing_fwhm_arcsec=1.3,
        pixel_size_um=img_sf.pixel_size_u_um,
        half_width_mm=2.4,
    )
    img_sf_diff = convolve_focal_plane_with_psf(img_sf, psf_kernel)

    # Clip bright-star core (deep-sky sensor saturation) so 1e-4..1e-6 spider spikes pop
    vmax_sf = float(np.max(img_sf_diff.data)) * 0.0012
    p_sf_png = save_png(
        img_sf_diff,
        out_dir / "synthetic_star_field_apsc.png",
        stretch="asinh",
        vmax=vmax_sf,
        asinh_a=0.0015,
        cmap="inferno",
        title="Simulated APS-C Star Field — Quattro 200P f/4 (3D Diffraction Spikes)",
    )
    p_sf_fits = save_fits(
        img_sf_diff,
        out_dir / "synthetic_star_field_apsc.fits",
        metadata={"INSTRUME": "Quattro200P", "FOCLEN": cfg.focal_length},
    )

    # Zoomed 5 x 5 mm ROI centered on the brightest star showing spikes, clip flares & coma neighbors
    u_star = cfg.focal_length * np.tan(np.deg2rad(bright_angles[0, 0]))
    v_star = cfg.focal_length * np.tan(np.deg2rad(bright_angles[0, 1]))
    img_zoom = bin_hits_to_image(
        hits_sf, width_mm=5.0, height_mm=5.0, pixel_size_um=8.0, center_uv_mm=(u_star, v_star)
    )
    psf_zoom, _ = compute_broadband_diffraction_psf(
        train_psf,
        cfg_psf,
        wavelengths_nm=(450.0, 500.0, 550.0, 600.0, 650.0),
        n_pupil=1025,
        n_fft=2048,
        seeing_fwhm_arcsec=1.0,
        pixel_size_um=img_zoom.pixel_size_u_um,
        half_width_mm=2.2,
    )
    img_zoom_diff = convolve_focal_plane_with_psf(img_zoom, psf_zoom)
    vmax_zoom = float(np.max(img_zoom_diff.data)) * 0.0005
    p_zoom_png = save_png(
        img_zoom_diff,
        out_dir / "bright_star_diffraction_spikes.png",
        stretch="asinh",
        vmax=vmax_zoom,
        asinh_a=0.001,
        cmap="inferno",
        title="Bright Star ROI (5×5 mm, 8 µm/px) — Spider Spikes & Mirror Clip Flares",
    )
    print(f"  Detected {hits_sf.n_detected:,} / {hits_sf.n_emitted:,} photons -> {p_sf_png}, {p_zoom_png}, {p_sf_fits}")
    print(f"\nShowcase complete in {timer() - t0:.1f} s!")


if __name__ == "__main__":
    main()
