"""Verification tests for Phase 3 (sources, imaging, diagnostics, diffraction PSF, web export)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits
from chroma.sim import Simulation

from telescope_sim.analysis import (
    analyze_spot,
    bin_hits_to_image,
    compute_diffraction_psf,
    convolve_with_seeing,
    export_web_viewer_html,
    flat_field_vignetting,
    plot_ota_cutaway,
    save_fits,
    save_png,
    stretch_image,
    through_focus_sweep,
    trace_fan_rays,
)
from telescope_sim.instruments.quattro200p import Quattro200PConfig, build_quattro200p
from telescope_sim.sources import (
    blackbody_spectrum,
    capture_focal_plane,
    radial_star_fan,
    single_star,
    synthetic_star_catalog,
)


class TestPhase3ImagingAndDiagnostics(unittest.TestCase):
    def test_blackbody_and_synthetic_catalog(self):
        wls, flux = blackbody_spectrum(5800.0)
        self.assertEqual(len(wls), len(flux))
        self.assertAlmostEqual(float(np.max(flux)), 1.0, places=5)
        angles, fluxes, swls = synthetic_star_catalog(n_stars=20, seed=1)
        self.assertEqual(angles.shape, (20, 2))
        self.assertEqual(len(fluxes), 20)
        self.assertEqual(len(swls), 20)

    def test_imaging_stretches_and_fits_png_export(self):
        cfg = Quattro200PConfig(mirror_coating="ideal", tube_interior="ideal_absorber")
        train = build_quattro200p(cfg, build_bvh=True)
        with Simulation(train.detector, seed=11, wavelengths=train.wavelengths) as sim:
            p, _ = radial_star_fan(40_000, cfg, max_angle_deg=0.5, n_stars=3, seed=11)
            hits = capture_focal_plane(sim, p, cfg)

        self.assertGreater(hits.n_detected, 10_000)
        fp_img = bin_hits_to_image(hits, width_mm=cfg.detector_width_u, height_mm=cfg.detector_height_v, shape=(64, 96))
        self.assertEqual(fp_img.data.shape, (64, 96))
        self.assertGreater(fp_img.n_hits_in_frame, 10_000)

        for mode in ("linear", "sqrt", "log", "asinh"):
            s = stretch_image(fp_img.data, mode=mode)
            self.assertGreaterEqual(float(np.min(s)), 0.0)
            self.assertLessEqual(float(np.max(s)), 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            p_png = save_png(fp_img, Path(tmp) / "test.png", stretch="asinh")
            p_fits = save_fits(fp_img, Path(tmp) / "test.fits", metadata={"TEST": 1})
            self.assertTrue(p_png.exists() and p_png.stat().st_size > 1000)
            self.assertTrue(p_fits.exists())
            with fits.open(p_fits) as hdul:
                self.assertEqual(hdul[0].data.shape, (64, 96))
                self.assertEqual(hdul[0].header["TEST"], 1)

    def test_through_focus_finds_nominal_focus(self):
        cfg = Quattro200PConfig(
            mirror_coating="ideal",
            tube_interior="ideal_absorber",
            include_spider=False,
            include_mirror_clips=False,
        )
        res = through_focus_sweep(cfg, [-0.2, -0.1, 0.0, 0.1, 0.2], nphotons=15_000, seed=22)
        self.assertAlmostEqual(res.best_offset_mm, 0.0, delta=0.05)
        self.assertLess(res.best_rms_um, 1.0)
        self.assertGreater(res.rms_radii_um[0], 10.0)
        self.assertGreater(res.rms_radii_um[-1], 10.0)

    def test_diffraction_psf_on_axis_strehl_and_seeing(self):
        cfg = Quattro200PConfig(mirror_coating="ideal", tube_interior="ideal_absorber")
        train = build_quattro200p(cfg, build_bvh=True)
        psf = compute_diffraction_psf(
            train, cfg, theta_x_deg=0.0, theta_y_deg=0.0,
            wavelength_nm=550.0, n_pupil=65, pad_factor=4, crop_half_um=30.0,
        )
        self.assertGreater(psf.strehl_approx, 0.95)
        self.assertAlmostEqual(float(np.sum(psf.psf)), 1.0, places=4)
        seeing = convolve_with_seeing(psf, cfg, seeing_fwhm_arcsec=2.0)
        self.assertLess(float(np.max(seeing)), float(np.max(psf.psf)))

    def test_vignetting_and_visualizers(self):
        cfg = Quattro200PConfig(mirror_coating="ideal", tube_interior="ideal_absorber")
        train = build_quattro200p(cfg, build_bvh=True)
        vig = flat_field_vignetting(
            train, cfg, nphotons=250_000, max_half_angle_deg=1.3, grid_shape=(16, 24), seed=33
        )
        self.assertEqual(vig.rel_map_2d.shape, (16, 24))
        self.assertGreater(float(np.nanmean(vig.radial_profile[:3])), 0.9)

        rays = trace_fan_rays(train, cfg, field_angles_deg=[(0.0, 0.0)], n_rays_per_angle=7)
        self.assertEqual(len(rays), 1)
        self.assertGreater(len(rays[0][1]), 0)

        with tempfile.TemporaryDirectory() as tmp:
            p_cut = plot_ota_cutaway(train, cfg, Path(tmp) / "cut.png", ray_groups=rays)
            p_html = export_web_viewer_html(train, Path(tmp) / "view.html", ray_groups=rays)
            self.assertTrue(p_cut.exists() and p_cut.stat().st_size > 5000)
            self.assertTrue(p_html.exists() and "OrbitControls" in p_html.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
