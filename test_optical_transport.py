#!/usr/bin/env python3
"""Simple end-to-end optical transport verification test for Chroma.

Simulates 100,000 collimated 450 nm photons at normal incidence on a dielectric
glass slab (n = 1.5, thickness 100 mm) between two 100%-efficiency detector
channels, checking:
  - Fresnel transmission and reflection fractions (including multiple internal reflections)
  - Direct transmitted and first-surface reflected transit times (mm / ns)
  - Zero NaN/aborted photons and valid flat hits
"""

import numpy as np

from chroma.detector import Detector
from chroma.event import Photons, NAN_ABORT, SURFACE_DETECT
from chroma.geometry import Material, Solid, Surface, vacuum
from chroma.loader import create_geometry_from_obj
from chroma.make import box
from chroma.sim import Simulation

SPEED_OF_LIGHT = 299.792458  # mm/ns


def main():
    n_glass = 1.5
    slab_thickness = 100.0  # mm (z = 150 .. 250)

    ideal_vacuum = Material('ideal_vacuum')
    ideal_vacuum.set('refractive_index', 1.0)
    ideal_vacuum.set('absorption_length', 1e12)
    ideal_vacuum.set('scattering_length', 1e12)

    glass = Material('test_glass')
    glass.set('refractive_index', n_glass)
    glass.set('absorption_length', 1e12)
    glass.set('scattering_length', 1e12)

    perfect_detector = Surface('perfect_detector')
    perfect_detector.set('detect', 1.0)
    perfect_detector.set('absorb', 0.0)
    perfect_detector.set('reflect_diffuse', 0.0)
    perfect_detector.set('reflect_specular', 0.0)

    det = Detector(ideal_vacuum)

    # Glass slab from z = 150 to z = 250 mm
    slab = Solid(box(200.0, 200.0, slab_thickness), glass, ideal_vacuum)
    det.add_solid(slab, displacement=(0.0, 0.0, 200.0))

    # Channel 0: transmission detector with front face at z = 400 mm
    tx_pmt = Solid(box(200.0, 200.0, 10.0), ideal_vacuum, ideal_vacuum, surface=perfect_detector)
    det.add_pmt(tx_pmt, displacement=(0.0, 0.0, 405.0))

    # Channel 1: reflection detector with front face at z = -100 mm
    rx_pmt = Solid(box(200.0, 200.0, 10.0), ideal_vacuum, ideal_vacuum, surface=perfect_detector)
    det.add_pmt(rx_pmt, displacement=(0.0, 0.0, -105.0))

    geo = create_geometry_from_obj(det, update_bvh_cache=False)
    sim = Simulation(geo, seed=42, geant4_processes=0)

    nphotons = 100_000
    pos = np.tile([0.0, 0.0, 0.0], (nphotons, 1)).astype(np.float32)
    direction = np.tile([0.0, 0.0, 1.0], (nphotons, 1)).astype(np.float32)
    phi = np.random.uniform(0.0, 2.0 * np.pi, nphotons).astype(np.float32)
    pol = np.zeros_like(pos)
    pol[:, 0] = np.cos(phi)
    pol[:, 1] = np.sin(phi)
    t = np.zeros(nphotons, dtype=np.float32)
    wavelengths = np.full(nphotons, 450.0, dtype=np.float32)

    photons = Photons(pos=pos, dir=direction, pol=pol, t=t, wavelengths=wavelengths)
    ev = next(sim.simulate([photons], keep_photons_end=True, keep_flat_hits=True, max_steps=50))

    end = ev.photons_end
    aborted = np.count_nonzero((end.flags & NAN_ABORT) != 0)
    detected = np.count_nonzero((end.flags & SURFACE_DETECT) != 0)

    assert aborted == 0, f'Expected 0 aborted photons, got {aborted}'
    assert detected == nphotons, f'Expected all {nphotons} photons detected, got {detected}'

    hits = ev.flat_hits
    tx_hits = hits[hits.channel == 0]
    rx_hits = hits[hits.channel == 1]

    tx_frac = len(tx_hits) / nphotons
    rx_frac = len(rx_hits) / nphotons

    # Analytic Fresnel result at normal incidence with incoherent multiple reflections
    r_single = ((n_glass - 1.0) / (n_glass + 1.0)) ** 2
    expected_tx = (1.0 - r_single) / (1.0 + r_single)
    expected_rx = (2.0 * r_single) / (1.0 + r_single)

    expected_t_tx = (300.0 + n_glass * slab_thickness) / SPEED_OF_LIGHT
    expected_t_rx = 400.0 / SPEED_OF_LIGHT

    measured_t_tx = float(np.min(tx_hits.t))
    measured_t_rx = float(np.min(rx_hits.t))

    print(f'Simulated {nphotons:,} photons at 450 nm through n={n_glass} slab ({slab_thickness} mm)')
    print(f'  Aborted:     {aborted}')
    print(f'  Transmitted: {len(tx_hits):,} ({tx_frac:.5f}, expected {expected_tx:.5f})')
    print(f'  Reflected:   {len(rx_hits):,} ({rx_frac:.5f}, expected {expected_rx:.5f})')
    print(f'  Direct Tx t: {measured_t_tx:.5f} ns (expected {expected_t_tx:.5f} ns)')
    print(f'  First Rx t:  {measured_t_rx:.5f} ns (expected {expected_t_rx:.5f} ns)')

    assert abs(tx_frac - expected_tx) < 0.005, f'Tx fraction mismatch: {tx_frac} vs {expected_tx}'
    assert abs(rx_frac - expected_rx) < 0.005, f'Rx fraction mismatch: {rx_frac} vs {expected_rx}'
    assert abs(measured_t_tx - expected_t_tx) < 1e-3, f'Tx time mismatch: {measured_t_tx} vs {expected_t_tx}'
    assert abs(measured_t_rx - expected_t_rx) < 1e-3, f'Rx time mismatch: {measured_t_rx} vs {expected_t_rx}'

    print('Optical transport physics test PASSED!')


if __name__ == '__main__':
    main()
