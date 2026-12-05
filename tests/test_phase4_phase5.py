"""Phase 4 & 5 GPU verification tests: attribution, 3D stray-light mapping, and 4-element coma corrector."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from chroma.sim import Simulation

from telescope_sim.analysis import (
    analyze_spot,
    classify_hits,
    decompose_focal_plane,
    plot_attribution_decomposition,
    plot_stray_light_origins_3d,
    replay_focal_plane_roi,
    spot_diagram_sweep,
)
from telescope_sim.instruments import (
    ComaCorrectorConfig,
    Quattro200PConfig,
    build_quattro200p,
)
from telescope_sim.sources import capture_focal_plane, flat_field, single_star


class TestPhase4Attribution(unittest.TestCase):
    def test_attribution_direct_vs_mechanical_stray_and_replay(self):
        cfg = Quattro200PConfig(
            focuser_travel_mm=10.0,
            mirror_coating="raq",
            tube_interior="matte_black",
            include_baffles=True,
            include_focuser=True,
            include_spider=True,
            include_mirror_clips=True,
        )
        train = build_quattro200p(cfg, build_bvh=True)
        masks = train.solid_nominal_masks()

        with Simulation(train.detector, seed=101, wavelengths=train.wavelengths) as sim:
            photons = flat_field(
                1_000_000,
                cfg,
                max_half_angle_deg=15.0,
                min_half_angle_deg=0.0,
                lambertian=True,
                wavelength=550.0,
                seed=202,
            )
            hits = capture_focal_plane(
                sim,
                photons,
                cfg,
                record_attribution=True,
                solid_nominal_masks=masks,
                max_steps=40,
                use_weights=True,
            )
            report = classify_hits(hits, train, use_weights=True)

            self.assertEqual(report.expected_direct_bounces, 3)
            self.assertGreater(report.direct_flux, 500.0)
            self.assertGreater(report.mechanical_flux, 1.0)
            self.assertGreater(int(np.sum(report.mechanical_mask)), 20)
            self.assertGreater(len(report.by_component), 0)

            # Decomposition consistency: direct + indirect == total
            imgs = decompose_focal_plane(report, shape=(64, 96), top_n_components=3, use_weights=True)
            for key in ("total", "direct", "indirect", "optical_ghost", "mechanical_stray", "contrast_ratio"):
                self.assertIn(key, imgs)
            np.testing.assert_allclose(
                imgs["direct"].data + imgs["indirect"].data,
                imgs["total"].data,
                atol=1e-4,
            )

            # Deterministic 3D track replay of indirect stray-light hits
            tracks = replay_focal_plane_roi(
                sim,
                photons,
                report,
                kind="mechanical_stray",
                max_tracks=10,
                max_steps=40,
                use_weights=True,
                seed=7,
            )
            self.assertGreater(len(tracks), 0)
            for trk in tracks:
                self.assertGreaterEqual(len(trk.pos), 3)
                # Final position must lie on the focal plane at x = detector_x
                self.assertAlmostEqual(float(trk.pos[-1, 0]), cfg.detector_x, places=2)

            # Visualization plots write valid PNG files
            with tempfile.TemporaryDirectory() as tmp:
                p_dec = plot_attribution_decomposition(
                    report, Path(tmp) / "decomp.png", shape=(64, 96)
                )
                p_org = plot_stray_light_origins_3d(
                    report, train, cfg, Path(tmp) / "origins_3d.png", replay_tracks=tracks
                )
                self.assertTrue(p_dec.exists() and p_dec.stat().st_size > 10_000)
                self.assertTrue(p_org.exists() and p_org.stat().st_size > 10_000)

    def test_flocking_reduces_mechanical_stray_light(self):
        stray_counts = {}
        for finish in ("matte_black", "flocking"):
            cfg = Quattro200PConfig(
                focuser_travel_mm=15.0,
                mirror_coating="raq",
                tube_interior=finish,
                include_baffles=True,
                include_focuser=True,
            )
            train = build_quattro200p(cfg, build_bvh=True)
            with Simulation(train.detector, seed=303, wavelengths=train.wavelengths) as sim:
                photons = flat_field(
                    1_500_000,
                    cfg,
                    min_half_angle_deg=4.0,
                    max_half_angle_deg=25.0,
                    lambertian=True,
                    wavelength=550.0,
                    seed=404,
                )
                hits = capture_focal_plane(
                    sim,
                    photons,
                    cfg,
                    record_attribution=True,
                    solid_nominal_masks=train.solid_nominal_masks(),
                    max_steps=40,
                    use_weights=True,
                )
                report = classify_hits(hits, train, use_weights=True)
                # Count tube + baffle stray flux specifically
                tube_baffle_flux = report.by_category.get("tube", 0.0) + report.by_category.get("baffle", 0.0)
                stray_counts[finish] = tube_baffle_flux

        self.assertGreater(stray_counts["matte_black"], 0.1)
        self.assertLess(stray_counts["flocking"], 0.35 * stray_counts["matte_black"])


class TestPhase5ComaCorrector(unittest.TestCase):
    def test_coma_corrector_reduces_off_axis_coma_and_preserves_1x_scale(self):
        angles = [(0.0, 0.0), (0.50, 0.0), (0.95, 0.0)]

        # Bare Newtonian baseline
        cfg_bare = Quattro200PConfig(
            focuser_travel_mm=15.0,
            mirror_coating="ideal",
            tube_interior="ideal_absorber",
            detector_width_u=32.0,
            detector_height_v=32.0,
        )
        train_bare = build_quattro200p(cfg_bare, build_bvh=True)
        m_bare, _ = spot_diagram_sweep(
            train_bare, cfg_bare, angles, nphotons_per_star=30_000, seed=11, direct_only=True
        )

        # With 4-element GPU-style coma corrector
        cc = ComaCorrectorConfig(
            ar_coating="ideal",
            lens_edges="ideal_absorber",
            barrel_interior="ideal_absorber",
        )
        cfg_cc = Quattro200PConfig.with_coma_corrector(
            cc,
            mirror_coating="ideal",
            tube_interior="ideal_absorber",
            detector_width_u=32.0,
            detector_height_v=32.0,
        )
        train_cc = build_quattro200p(cfg_cc, build_bvh=True)
        m_cc, _ = spot_diagram_sweep(
            train_cc, cfg_cc, angles, nphotons_per_star=30_000, seed=11, direct_only=True
        )

        # On-axis diffraction-limited (< 3 um RMS)
        self.assertLess(m_cc[0].rms_radius_um, 3.0)
        # Off-axis 0.50 deg & 0.95 deg (APS-C corner): >5x coma reduction
        self.assertLess(m_cc[1].rms_radius_um, 6.0)
        self.assertLess(m_cc[2].rms_radius_um, 10.0)
        self.assertGreater(m_bare[2].rms_radius_um / m_cc[2].rms_radius_um, 5.0)

        # ~1.0x magnification check at 0.95 deg
        mag = abs(m_cc[2].centroid_u_mm) / (cfg_cc.focal_length * np.tan(np.deg2rad(0.95)))
        self.assertGreater(mag, 0.985)
        self.assertLess(mag, 1.015)

        # Polychromatic check across 450-656 nm at 0.70 deg
        m_poly_list, _ = spot_diagram_sweep(
            train_cc,
            cfg_cc,
            [(0.70, 0.0)],
            nphotons_per_star=40_000,
            wavelength=(450.0, 656.3),
            seed=22,
            direct_only=True,
        )
        self.assertLess(m_poly_list[0].rms_radius_um, 8.0)

    def test_backfocus_and_insertion_adjustability(self):
        # Independent geometry verification
        cc_nom = ComaCorrectorConfig(insertion_offset_mm=0.0, backfocus_offset_mm=0.0)
        cc_ins = ComaCorrectorConfig(insertion_offset_mm=5.0, backfocus_offset_mm=0.0)
        cc_bf = ComaCorrectorConfig(insertion_offset_mm=0.0, backfocus_offset_mm=2.5)

        cfg_nom = Quattro200PConfig(focuser_travel_mm=8.0, coma_corrector=cc_nom)
        cfg_ins = Quattro200PConfig(focuser_travel_mm=8.0, coma_corrector=cc_ins)
        cfg_bf = Quattro200PConfig(focuser_travel_mm=8.0, coma_corrector=cc_bf)

        # Insertion shifts corrector deeper (-x) by 5 mm while preserving 55 mm backfocus
        self.assertAlmostEqual(cfg_nom.corrector_shoulder_x - cfg_ins.corrector_shoulder_x, 5.0, places=5)
        self.assertAlmostEqual(cfg_ins.detector_x - cfg_ins.corrector_shoulder_x, 55.0, places=5)
        # Backfocus offset shifts detector without moving corrector
        self.assertAlmostEqual(cfg_bf.corrector_shoulder_x, cfg_nom.corrector_shoulder_x, places=5)
        self.assertAlmostEqual(cfg_bf.detector_x - cfg_bf.corrector_shoulder_x, 57.5, places=5)

        # Optical sensitivity: +/-2 mm backfocus error degrades spot RMS vs nominal 55 mm
        rms_by_bf = {}
        for bf_off in (-2.0, 0.0, 2.0):
            cc = ComaCorrectorConfig(
                backfocus_offset_mm=bf_off,
                ar_coating="ideal",
                lens_edges="ideal_absorber",
                barrel_interior="ideal_absorber",
            )
            cfg = Quattro200PConfig.with_coma_corrector(
                cc,
                mirror_coating="ideal",
                tube_interior="ideal_absorber",
                detector_width_u=32.0,
                detector_height_v=32.0,
            )
            train = build_quattro200p(cfg, build_bvh=True)
            m_bf, _ = spot_diagram_sweep(
                train, cfg, [(0.70, 0.0)], nphotons_per_star=20_000, seed=33, direct_only=True
            )
            rms_by_bf[bf_off] = m_bf[0].rms_radius_um

        self.assertLess(rms_by_bf[0.0], 0.25 * rms_by_bf[-2.0])
        self.assertLess(rms_by_bf[0.0], 0.25 * rms_by_bf[2.0])

    def test_coma_corrector_optical_ghost_attribution(self):
        # Uncoated lenses (~4% Fresnel per surface) produce clear inter-lens optical ghosts
        cc = ComaCorrectorConfig(
            ar_coating="uncoated",
            barrel_interior="ideal_absorber",
        )
        cfg = Quattro200PConfig.with_coma_corrector(
            cc,
            mirror_coating="ideal",
            tube_interior="ideal_absorber",
        )
        train = build_quattro200p(cfg, build_bvh=True)
        masks = train.solid_nominal_masks()

        with Simulation(train.detector, seed=77, wavelengths=train.wavelengths) as sim:
            photons = single_star(150_000, cfg, theta_x_deg=0.0, theta_y_deg=0.0, wavelength=550.0, seed=78)
            hits = capture_focal_plane(
                sim,
                photons,
                cfg,
                record_attribution=True,
                solid_nominal_masks=masks,
                max_steps=40,
            )
            report = classify_hits(hits, train)

            # 2 mirrors + 4*2 lens surfaces + 1 detector = 11 nominal bounces
            self.assertEqual(report.expected_direct_bounces, 11)
            self.assertGreater(report.direct_flux, 50_000.0)
            self.assertGreater(report.ghost_flux, 100.0)
            self.assertGreater(report.by_category.get("lens", 0.0), 100.0)

            # Replay multi-bounce optical ghost trajectories
            ghost_tracks = replay_focal_plane_roi(
                sim,
                photons,
                report,
                kind="optical_ghost",
                max_tracks=8,
                max_steps=40,
                seed=5,
            )
            self.assertGreater(len(ghost_tracks), 0)
            for trk in ghost_tracks:
                # Direct is 11 bounces -> 12 points; ghost has at least 2 extra bounces -> >=14 points
                self.assertGreaterEqual(len(trk.pos), 14)


if __name__ == "__main__":
    unittest.main()
