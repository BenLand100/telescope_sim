"""Phase 6 & 7 verification tests: 12\" flocked lens hood, ZWO ASI2600MM + Ogma Z'Tilter,
and ZWO 7x2\" EFW with Antlia LRGB Dark & 4.5 nm EDGE SHO filters.
"""

import unittest

import numpy as np
from chroma.sim import Simulation

from telescope_sim.analysis.attribution import classify_hits, infer_expected_direct_bounces
from telescope_sim.analysis.diagnostics import spot_diagram_sweep
from telescope_sim.analysis.imaging import (
    bin_attribution_to_sensor,
    bin_hits_to_roi,
    bin_hits_to_sensor,
)
from telescope_sim.instruments.camera import ASI2600MMConfig
from telescope_sim.instruments.coma_corrector import ComaCorrectorConfig
from telescope_sim.instruments.filter_wheel import (
    ANTLIA_FILTER_SET,
    EFWConfig,
    recommended_wavelengths_for_filter,
    resolve_filter_name,
)
from telescope_sim.instruments.quattro200p import Quattro200PConfig, build_quattro200p
from telescope_sim.sources.illumination import capture_focal_plane, flat_field, single_star


class TestLensHood(unittest.TestCase):
    """Verify the default-on 12\" flocked lens hood geometry and stray-light suppression."""

    def test_lens_hood_default_on_geometry(self):
        cfg = Quattro200PConfig()
        self.assertTrue(cfg.include_lens_hood)
        self.assertAlmostEqual(cfg.lens_hood_length_mm, 304.8, places=3)
        self.assertAlmostEqual(cfg.tube_outer_diameter, 238.0, places=3)
        self.assertGreater(cfg.entrance_pupil_z, cfg.lens_hood_z_max)

        train = build_quattro200p(cfg, build_bvh=False)
        names = [c.name for c in train.components]
        self.assertIn("lens_hood", names)
        hood_tris = train.world_triangles("lens_hood")
        radii = np.hypot(hood_tris[:, :, 0], hood_tris[:, :, 1])
        # Inner radius == OTA outer radius (119.0 mm)
        self.assertAlmostEqual(float(np.min(radii)), 0.5 * cfg.tube_outer_diameter, places=2)
        self.assertAlmostEqual(
            float(np.max(hood_tris[:, :, 2]) - np.min(hood_tris[:, :, 2])),
            304.8,
            places=2,
        )

    def test_lens_hood_reduces_wide_angle_stray_light(self):
        """12\" flocked hood eliminates direct sky leak and strongly suppresses 15-45 deg stray light."""
        cfg_on = Quattro200PConfig(include_lens_hood=True)
        cfg_off = Quattro200PConfig(include_lens_hood=False)

        train_on = build_quattro200p(cfg_on, build_bvh=True)
        train_off = build_quattro200p(cfg_off, build_bvh=True)

        with Simulation(train_on.detector, seed=601, wavelengths=train_on.wavelengths) as sim_on:
            ph_on = flat_field(
                300_000, cfg_on, min_half_angle_deg=15.0, max_half_angle_deg=45.0,
                wavelength=550.0, seed=601,
            )
            hits_on = capture_focal_plane(sim_on, ph_on, cfg_on, use_weights=True)

        with Simulation(train_off.detector, seed=601, wavelengths=train_off.wavelengths) as sim_off:
            ph_off = flat_field(
                300_000, cfg_off, min_half_angle_deg=15.0, max_half_angle_deg=45.0,
                wavelength=550.0, seed=601,
            )
            hits_off = capture_focal_plane(sim_off, ph_off, cfg_off, use_weights=True)

        flux_on = float(np.sum(hits_on.weights))
        flux_off = float(np.sum(hits_off.weights))
        self.assertGreater(flux_off, 1.0, "Expected direct sky leak / stray light without lens hood")
        self.assertLess(
            flux_on,
            flux_off * 0.1,
            f"Expected 12\" flocked hood to cut 15-45 deg stray light by >10x "
            f"(hood={flux_on:.3f} vs no_hood={flux_off:.3f})",
        )


class TestPhase6CameraASI2600MM(unittest.TestCase):
    """Phase 6: ZWO ASI2600MM Pro + Ogma Z'Tilter geometry, QE, sensor binning, and ghosts."""

    def test_camera_assembly_and_backfocus_budget(self):
        cfg = Quattro200PConfig.with_imaging_train(active_filter="L")
        self.assertAlmostEqual(cfg.camera.flange_focal_distance_mm, 17.5, places=3)
        self.assertAlmostEqual(cfg.filter_wheel.spacer_length_mm, 17.5, places=3)
        self.assertAlmostEqual(cfg.filter_wheel.efw_thickness_mm, 20.0, places=3)
        # Mechanical stack from M48 shoulder to sensor == 55.0 mm
        mech_bf = cfg.detector_x - cfg.corrector_shoulder_x
        self.assertAlmostEqual(mech_bf, 55.0, places=3)

        train = build_quattro200p(cfg, build_bvh=False)
        names = [c.name for c in train.components]
        for expected in (
            "lens_hood",
            "m48_spacer_tube",
            "efw_front_plate",
            "efw_rear_plate",
            "efw_outer_rim",
            "efw_carousel",
            "efw_filter_L",
            "efw_parked_filter_Ha",
            "camera_ogma_tilter",
            "camera_window",
            "camera_sensor_chamber",
            "camera_body",
            "focal_plane",
        ):
            self.assertIn(expected, names)

        # 2 mirrors + 2*(4 lenses + 1 filter + 1 window) + 1 detector = 15 nominal bounces
        self.assertEqual(infer_expected_direct_bounces(train), 15)

    def test_native_sensor_binning_and_star_roi(self):
        cfg = Quattro200PConfig.with_imaging_train(
            active_filter="open",
            camera=ASI2600MMConfig(sensor_surface="silicon"),
        )
        train = build_quattro200p(cfg, build_bvh=True)
        with Simulation(train.detector, seed=602, wavelengths=train.wavelengths) as sim:
            ph = single_star(40_000, cfg, theta_x_deg=0.0, theta_y_deg=0.0, wavelength=550.0, seed=602)
            hits = capture_focal_plane(
                sim, ph, cfg,
                record_attribution=True,
                solid_nominal_masks=train.solid_nominal_masks(),
            )

        # Native 6248 x 4176 IMX571 pixel grid
        img_native = bin_hits_to_sensor(hits, camera=cfg.camera, binning=1)
        self.assertEqual(img_native.data.shape, (4176, 6248))
        self.assertAlmostEqual(img_native.pixel_size_u_um, 3.76, delta=0.02)
        self.assertGreater(img_native.n_hits_in_frame, 15_000)

        # Fast-iteration 16x binned sensor map + attribution decomposition
        report = classify_hits(hits, train)
        binned_maps = bin_attribution_to_sensor(report, camera=cfg.camera, binning=16)
        self.assertEqual(binned_maps["total"].data.shape, (4176 // 16, 6248 // 16))
        self.assertAlmostEqual(
            float(np.sum(binned_maps["direct"].data + binned_maps["indirect"].data)),
            float(np.sum(binned_maps["total"].data)),
            delta=1.0,
        )

        # Full-res 3.76 um cropped ROI around the on-axis star
        roi = bin_hits_to_roi(hits, center_uv_mm=(0.0, 0.0), roi_pixels=64, pixel_size_um=3.76)
        self.assertEqual(roi.data.shape, (64, 64))
        self.assertAlmostEqual(roi.pixel_size_u_um, 3.76, places=2)
        self.assertGreater(roi.n_hits_in_frame, 10_000)

    def test_silicon_sensor_window_ghost_with_weights(self):
        """Silicon sensor specular reflection + AR window produces resolvable optical ghosts."""
        cfg = Quattro200PConfig.with_imaging_train(
            active_filter="L",
            camera=ASI2600MMConfig(
                sensor_surface="silicon",
                sensor_specular_reflectivity=0.08,
                window_ar_coating="broadband",
            ),
        )
        train = build_quattro200p(cfg, build_bvh=True)
        with Simulation(train.detector, seed=603, wavelengths=train.wavelengths) as sim:
            ph = single_star(250_000, cfg, theta_x_deg=0.0, theta_y_deg=0.0, wavelength=550.0, seed=603)
            hits = capture_focal_plane(
                sim, ph, cfg,
                record_attribution=True,
                solid_nominal_masks=train.solid_nominal_masks(),
                use_weights=True,
            )

        report = classify_hits(hits, train, use_weights=True)
        self.assertGreater(report.direct_flux, 100_000.0)
        self.assertGreater(report.ghost_flux, 0.0)
        # Optical ghosts from lenses, filter, window, or sensor should be much fainter than direct
        self.assertLess(report.ghost_fraction, 0.05)
        # Ghost-pair attribution resolves filter/window/lens pairs directly in weighted mode
        pair_labels = {gp.label for gp in report.ghost_pairs}
        self.assertIn("camera_window -> efw_filter_L", pair_labels)
        self.assertIn("efw_filter_L -> efw_filter_L", pair_labels)

        # In unweighted Monte Carlo, silicon's 8% specular reflectivity also reflects off
        # focal_plane and returns from efw_filter_L / camera_window.
        with Simulation(train.detector, seed=6031, wavelengths=train.wavelengths) as sim2:
            ph2 = single_star(250_000, cfg, theta_x_deg=0.0, theta_y_deg=0.0, wavelength=550.0, seed=6031)
            hits2 = capture_focal_plane(
                sim2, ph2, cfg,
                record_attribution=True,
                solid_nominal_masks=train.solid_nominal_masks(),
                use_weights=False,
            )
        report2 = classify_hits(hits2, train, use_weights=False)
        pair_labels2 = {gp.label for gp in report2.ghost_pairs}
        self.assertIn("focal_plane -> efw_filter_L", pair_labels2)

    def test_ogma_tilter_asymmetric_corner_defocus(self):
        """Non-zero Ogma Z'Tilter tilt creates asymmetric focus between +u and -u corners."""
        cfg = Quattro200PConfig.with_imaging_train(
            active_filter="open",
            camera=ASI2600MMConfig(
                sensor_surface="ideal",
                window_ar_coating="ideal",
                tilt_u_arcmin=45.0,
            ),
            corrector=ComaCorrectorConfig(ar_coating="ideal"),
        )
        train = build_quattro200p(cfg, build_bvh=True)
        res, _ = spot_diagram_sweep(
            train, cfg,
            field_angles_deg=[(-0.8, 0.0), (0.0, 0.0), (0.8, 0.0)],
            nphotons_per_star=15_000,
            wavelength=550.0,
            seed=604,
            direct_only=True,
        )
        # With 45 arcmin tilt around center, +/-0.8 deg corners (u ~ +/-11.2 mm) defocus by ~0.15 mm,
        # significantly larger RMS than the on-axis pivot!
        rms_minus, rms_center, rms_plus = [r.rms_radius_um for r in res]
        self.assertGreater(rms_minus, rms_center * 2.0)
        self.assertGreater(rms_plus, rms_center * 2.0)


class TestPhase7EFWAndAntliaFilters(unittest.TestCase):
    """Phase 7: ZWO 7x2\" EFW + Antlia LRGB Dark & 4.5 nm EDGE SHO filters."""

    def test_all_antlia_slots_and_aliases(self):
        for slot in ("L", "R", "G", "B", "SII", "Ha", "OIII", "open"):
            self.assertEqual(resolve_filter_name(slot), slot)
        self.assertEqual(resolve_filter_name("h-alpha"), "Ha")
        self.assertEqual(resolve_filter_name("o3"), "OIII")
        self.assertEqual(resolve_filter_name("s2"), "SII")
        self.assertEqual(len(ANTLIA_FILTER_SET), 7)

    def test_broadband_dark_r_and_b_spectral_selection(self):
        """Antlia Dark R passes 650 nm and blocks 450 nm; Dark B does the opposite."""
        for filt, wl_pass, wl_block in (("R", 650.0, 450.0), ("B", 460.0, 650.0)):
            cfg = Quattro200PConfig.with_imaging_train(
                active_filter=filt,
                camera=ASI2600MMConfig(sensor_surface="ideal", window_ar_coating="ideal"),
                corrector=ComaCorrectorConfig(ar_coating="ideal"),
                mirror_coating="ideal",
            )
            train = build_quattro200p(cfg, build_bvh=True)
            with Simulation(train.detector, seed=701, wavelengths=train.wavelengths) as sim:
                h_pass = capture_focal_plane(
                    sim, single_star(20_000, cfg, wavelength=wl_pass, seed=701), cfg
                )
                h_block = capture_focal_plane(
                    sim, single_star(20_000, cfg, wavelength=wl_block, seed=702), cfg
                )
            self.assertGreater(h_pass.transmission, 0.70, f"{filt} should pass {wl_pass} nm")
            self.assertLess(h_block.transmission, 1e-3, f"{filt} should block {wl_block} nm")

    def test_narrowband_4p5nm_edge_ha_and_oiii_bandpass(self):
        """Antlia 4.5 nm EDGE Ha (656.3 nm) & OIII (500.7 nm) transmit on-line and reject 15 nm away."""
        for filt, wl_on, wl_off in (("Ha", 656.3, 640.0), ("OIII", 500.7, 520.0), ("SII", 671.6, 656.3)):
            wls = recommended_wavelengths_for_filter(filt)
            cfg = Quattro200PConfig.with_imaging_train(
                active_filter=filt,
                camera=ASI2600MMConfig(sensor_surface="ideal", window_ar_coating="ideal"),
                corrector=ComaCorrectorConfig(ar_coating="ideal"),
                mirror_coating="ideal",
            )
            train = build_quattro200p(cfg, wavelengths=wls, build_bvh=True)
            with Simulation(train.detector, seed=703, wavelengths=train.wavelengths) as sim:
                h_on = capture_focal_plane(
                    sim, single_star(25_000, cfg, wavelength=wl_on, seed=703), cfg
                )
                h_off = capture_focal_plane(
                    sim, single_star(25_000, cfg, wavelength=wl_off, seed=704), cfg
                )
            self.assertGreater(
                h_on.transmission, 0.65,
                f"4.5 nm EDGE {filt} should transmit {wl_on} nm cleanly (got {h_on.transmission:.3f})",
            )
            self.assertLess(
                h_off.transmission, 5e-4,
                f"4.5 nm EDGE {filt} should strongly block {wl_off} nm (got {h_off.transmission:.4e})",
            )

    def test_glass_focus_shift_and_auto_focus_sharpness(self):
        """Full imaging train with 2 mm filter + 2 mm window achieves sharp focus with auto_focus=True."""
        cfg = Quattro200PConfig.with_imaging_train(
            active_filter="L",
            auto_focus=True,
            camera=ASI2600MMConfig(sensor_surface="ideal", window_ar_coating="ideal"),
            corrector=ComaCorrectorConfig(ar_coating="ideal"),
        )
        # 2 mm fused silica filter (~0.63 mm) + 2 mm fused silica window (~0.63 mm) ~ 1.26 mm
        self.assertAlmostEqual(cfg.total_glass_focus_shift_mm, 1.258, delta=0.05)

        train = build_quattro200p(cfg, build_bvh=True)
        spots, _ = spot_diagram_sweep(
            train, cfg,
            field_angles_deg=[(0.0, 0.0), (0.75, 0.50)],
            nphotons_per_star=20_000,
            wavelength=550.0,
            seed=705,
            direct_only=True,
        )
        # Sharp corrected spots through 4-element CC + 2 mm Antlia filter + 2 mm ASI2600MM window
        self.assertLess(spots[0].rms_radius_um, 8.0)
        self.assertLess(spots[1].rms_radius_um, 15.0)

    def test_f4_cone_aoi_blue_shift_on_4p5nm_edge_ha(self):
        """In the f/4 beam, AOI blue-shift causes the blue wing (654.2 nm) to transmit more than the red wing (658.4 nm)."""
        wls = recommended_wavelengths_for_filter("Ha")
        cfg = Quattro200PConfig.with_imaging_train(
            active_filter="Ha",
            camera=ASI2600MMConfig(sensor_surface="ideal", window_ar_coating="ideal"),
            corrector=ComaCorrectorConfig(ar_coating="ideal"),
            mirror_coating="ideal",
        )
        train = build_quattro200p(cfg, wavelengths=wls, build_bvh=True)
        with Simulation(train.detector, seed=706, wavelengths=train.wavelengths) as sim:
            # Symmetric offsets +/-2.2 nm around 656.3 nm: 654.1 nm (blue wing) vs 658.5 nm (red wing)
            h_blue = capture_focal_plane(
                sim, single_star(30_000, cfg, wavelength=654.1, seed=706), cfg
            )
            h_red = capture_focal_plane(
                sim, single_star(30_000, cfg, wavelength=658.5, seed=707), cfg
            )
        self.assertGreater(
            h_blue.transmission,
            h_red.transmission * 1.15,
            f"Expected f/4 AOI blue-shift to favor 654.1 nm ({h_blue.transmission:.3f}) "
            f"over 658.5 nm ({h_red.transmission:.3f})",
        )


if __name__ == "__main__":
    unittest.main()
