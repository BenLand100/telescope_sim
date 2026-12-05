"""Verification tests for Phase 1 (optics/geometry) and Phase 2 (Quattro 200P OTA)."""

import unittest

import numpy as np
from chroma.event import SURFACE_DETECT
from chroma.gpu.sources import collimated_star_field
from chroma.sim import Simulation

from telescope_sim.geometry.meshes import (
    elliptical_mirror_mesh,
    paraboloid_mirror_mesh,
    spherical_lens_mesh,
)
from telescope_sim.instruments.quattro200p import Quattro200PConfig, build_quattro200p
from telescope_sim.optics.materials import (
    air,
    borosilicate,
    fpl51,
    fused_silica,
    n_bk7,
    n_sf2,
)


class TestPhase1OpticsAndMeshes(unittest.TestCase):
    def test_sellmeier_refractive_indices_at_d_line(self):
        # Helium d-line: 587.56 nm
        wls = np.array([486.13, 587.56, 656.27], dtype=np.float32)
        expected_nd = {
            "borosilicate": (borosilicate(wls), 1.4714),
            "fused_silica": (fused_silica(wls), 1.4585),
            "n_bk7": (n_bk7(wls), 1.5168),
            "fpl51": (fpl51(wls), 1.4970),
            "n_sf2": (n_sf2(wls), 1.6477),
            "air": (air(wls), 1.000277),
        }
        for name, (mat, nd_ref) in expected_nd.items():
            nd = float(mat.refractive_index[1, 1])
            self.assertAlmostEqual(nd, nd_ref, delta=1e-3, msg=f"{name} nd mismatch")
            # Normal dispersion: n(F) > n(d) > n(C)
            self.assertGreater(mat.refractive_index[0, 1], mat.refractive_index[2, 1])

    def test_parametric_mesh_builders(self):
        pm, ptags = paraboloid_mirror_mesh(100.0, 800.0, outer_radius=102.5)
        self.assertEqual(len(pm.triangles), len(ptags))
        self.assertIsNotNone(pm.triangle_normals)
        self.assertIn("face", ptags)
        self.assertIn("bevel", ptags)

        em, etags = elliptical_mirror_mesh(70.0)
        self.assertEqual(len(em.triangles), len(etags))
        self.assertIn("face", etags)

        lm, ltags = spherical_lens_mesh(24.0, r1=120.0, r2=-120.0, center_thickness=8.0)
        self.assertEqual(len(lm.triangles), len(ltags))
        self.assertIsNotNone(lm.triangle_normals)
        self.assertIn("front", ltags)
        self.assertIn("back", ltags)
        self.assertIn("rim", ltags)


class TestPhase2Quattro200P(unittest.TestCase):
    def test_on_axis_submicron_focus_and_obstruction(self):
        """Verify 800 mm focus to sub-micron precision and ~12.25% central obstruction."""
        cfg = Quattro200PConfig(
            mirror_coating="ideal",
            tube_interior="ideal_absorber",
            include_spider=False,
            include_mirror_clips=False,
            include_primary_mask=False,
            focuser_travel_mm=25.0,
            detector_width_u=40.0,
            detector_height_v=40.0,
        )
        train = build_quattro200p(cfg, build_bvh=True)
        z_sec = cfg.z_secondary

        n_photons = 100_000
        with Simulation(train.detector, seed=101, wavelengths=train.wavelengths) as sim:
            photons = collimated_star_field(
                n_photons,
                origin=(0.0, 0.0, cfg.entrance_pupil_z),
                axis=(0.0, 0.0, -1.0),
                radius=0.5 * cfg.primary_clear_diameter,
                field_angles=[(0.0, 0.0)],
                wavelength=550.0,
                seed=101,
            )
            ev = next(sim.simulate([photons], keep_photons_end=True, keep_flat_hits=False))

        det_mask = (ev.photons_end.flags & SURFACE_DETECT) != 0
        n_det = int(np.sum(det_mask))
        # Expected transmission: 1 - (70/200)^2 = 1 - 0.1225 = 0.8775
        frac = n_det / n_photons
        expected_frac = 1.0 - (cfg.secondary_minor_axis / cfg.primary_clear_diameter) ** 2
        self.assertAlmostEqual(frac, expected_frac, delta=0.015)

        pos = ev.photons_end.pos[det_mask]
        u = pos[:, 2] - z_sec
        v = pos[:, 1]
        r_mm = np.hypot(u, v)
        rms_um = float(np.sqrt(np.mean(r_mm * r_mm)) * 1e3)
        self.assertLess(rms_um, 1.0, f"Expected sub-micron on-axis RMS focus, got {rms_um:.3f} um")

    def test_off_axis_newtonian_coma_matches_analytic(self):
        """Off-axis coma tangential length matches L_t = 3 * theta * f / (16 * F^2)."""
        cfg = Quattro200PConfig(
            mirror_coating="ideal",
            tube_interior="ideal_absorber",
            include_spider=False,
            include_mirror_clips=False,
            include_primary_mask=False,
            include_baffles=False,
            include_lens_hood=False,
            focuser_travel_mm=30.0,
            detector_width_u=40.0,
            detector_height_v=40.0,
        )
        train = build_quattro200p(cfg, build_bvh=True)
        z_sec = cfg.z_secondary

        theta_deg = 0.75
        theta_rad = np.deg2rad(theta_deg)
        n_photons = 80_000

        star_dir = np.array([np.tan(theta_rad), 0.0, -1.0], dtype=np.float64)
        star_dir /= np.linalg.norm(star_dir)

        with Simulation(train.detector, seed=202, wavelengths=train.wavelengths) as sim:
            photons = collimated_star_field(
                n_photons,
                origin=(0.0, 0.0, cfg.entrance_pupil_z),
                axis=(0.0, 0.0, -1.0),
                radius=0.5 * cfg.primary_clear_diameter,
                directions=[star_dir],
                wavelength=550.0,
                seed=202,
            )
            ev = next(sim.simulate([photons], keep_photons_end=True, keep_flat_hits=False))

        det_mask = (ev.photons_end.flags & SURFACE_DETECT) != 0
        pos = ev.photons_end.pos[det_mask]
        u = pos[:, 2] - z_sec
        v = pos[:, 1]

        # Chief ray / spot position at ~ f * tan(theta)
        expected_u = cfg.focal_length * np.tan(theta_rad)
        self.assertAlmostEqual(float(np.median(np.abs(u))), expected_u, delta=0.15)

        # Tangential coma flare length: 3 * theta * f / (16 * F^2)
        f_num = cfg.f_number
        expected_lt = 3.0 * theta_rad * cfg.focal_length / (16.0 * f_num * f_num)
        measured_lt = float(np.percentile(u, 99.5) - np.percentile(u, 0.5))
        # Allow ~15% tolerance due to Petzval field curvature & mild off-axis vignetting
        self.assertAlmostEqual(measured_lt, expected_lt, delta=0.15 * expected_lt)

        # Sagittal extent is ~1/3 of tangential extent (coma flare is elongated radially)
        measured_ls = float(np.percentile(v, 99.5) - np.percentile(v, 0.5))
        self.assertGreater(measured_lt, 1.3 * measured_ls)

    def test_drawtube_protrusion_affects_vignetting(self):
        """Racking the focuser inward increases drawtube protrusion into the OTA cone."""
        n_photons = 60_000
        counts = {}
        for label, travel in [("racked_in", 0.0), ("racked_out", 30.0)]:
            cfg = Quattro200PConfig(
                mirror_coating="ideal",
                tube_interior="ideal_absorber",
                include_spider=False,
                include_mirror_clips=False,
                focuser_travel_mm=travel,
                detector_width_u=30.0,
                detector_height_v=30.0,
            )
            train = build_quattro200p(cfg, build_bvh=True)
            with Simulation(train.detector, seed=303, wavelengths=train.wavelengths) as sim:
                photons = collimated_star_field(
                    n_photons,
                    origin=(0.0, 0.0, cfg.entrance_pupil_z),
                    axis=(0.0, 0.0, -1.0),
                    radius=0.5 * cfg.primary_clear_diameter,
                    field_angles=[(0.0, 0.0)],
                    wavelength=550.0,
                    seed=303,
                )
                ev = next(sim.simulate([photons], keep_photons_end=True, keep_flat_hits=False))
            counts[label] = int(np.sum((ev.photons_end.flags & SURFACE_DETECT) != 0))

        self.assertLess(
            counts["racked_in"],
            counts["racked_out"],
            f"Expected racked-in drawtube to vignette more ({counts})",
        )


if __name__ == "__main__":
    unittest.main()
