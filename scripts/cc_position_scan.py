#!/usr/bin/env python
"""Coma corrector position scan spot diagrams vs. bare f/4 Newtonian reference.

Generates ``outputs/phase4_phase5_showcase/cc_position_scan_vs_bare.png``:
  - 4 rows:
      1. No Coma Corrector (Bare f/4 reference, focused on-axis)
      2. BF = 53 mm (-2 mm, one step in from optimal, refocused on-axis)
      3. BF = 55 mm (OPTIMAL, refocused on-axis)
      4. BF = 57 mm (+2 mm, one step out from optimal, refocused on-axis)
  - 3 columns: Field = 0.00 deg, 0.50 deg, 0.95 deg (APS-C corner)
  - All 12 panels plotted on identical (du, dv) micrometer scales.
"""

from dataclasses import replace
from pathlib import Path
from timeit import default_timer as timer
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from chroma.sim import Simulation

from telescope_sim.analysis import analyze_spot, classify_hits, spot_diagram_sweep
from telescope_sim.analysis.diagnostics import SpotMetrics
from telescope_sim.instruments import (
    ComaCorrectorConfig,
    Quattro200PConfig,
    build_quattro200p,
)
from telescope_sim.sources import FocalPlaneHits, capture_focal_plane, single_star


def _eval_on_axis_rms(cfg: Quattro200PConfig, nphotons: int = 12_000, seed: int = 7) -> float:
    """Evaluate direct-only on-axis RMS spot radius (um) for a given configuration."""
    train = build_quattro200p(cfg, build_bvh=True)
    masks = train.solid_nominal_masks()
    with Simulation(train.detector, seed=seed, wavelengths=train.wavelengths) as sim:
        p = single_star(nphotons, cfg, theta_x_deg=0.0, theta_y_deg=0.0, wavelength=550.0, seed=seed)
        hits = capture_focal_plane(
            sim, p, cfg, record_attribution=True, solid_nominal_masks=masks
        )
    rep = classify_hits(hits, train)
    hits_direct = hits.subset(rep.direct_mask)
    m = analyze_spot(hits_direct, 0.0, 0.0)
    return m.rms_radius_um


def refocus_cc_on_axis(dbf_mm: float) -> Quattro200PConfig:
    """Build a CC config at ``backfocus_offset_mm = dbf_mm`` and refocus on-axis via focuser travel."""
    cc = ComaCorrectorConfig(
        backfocus_offset_mm=dbf_mm,
        ar_coating="ideal",
        lens_edges="ideal_absorber",
        barrel_interior="ideal_absorber",
    )
    cfg0 = Quattro200PConfig.with_coma_corrector(
        cc,
        mirror_coating="ideal",
        tube_interior="ideal_absorber",
        detector_width_u=32.0,
        detector_height_v=32.0,
    )
    # First-order refocus: shifting focuser travel by -dbf_mm keeps FP near nominal x
    center = cfg0.focuser_travel_mm - dbf_mm

    # Golden-section search on [center - 0.5, center + 0.5] mm (~3 um precision in 12 iters)
    phi = 0.5 * (np.sqrt(5.0) - 1.0)
    a, b = center - 0.5, center + 0.5
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = _eval_on_axis_rms(replace(cfg0, focuser_travel_mm=float(c)))
    fd = _eval_on_axis_rms(replace(cfg0, focuser_travel_mm=float(d)))

    for _ in range(12):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = _eval_on_axis_rms(replace(cfg0, focuser_travel_mm=float(c)))
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = _eval_on_axis_rms(replace(cfg0, focuser_travel_mm=float(d)))

    best_travel = float(c if fc < fd else d)
    return replace(cfg0, focuser_travel_mm=best_travel)


def main():
    t0 = timer()
    out_path = Path("outputs/phase4_phase5_showcase/cc_position_scan_vs_bare.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    angles: List[Tuple[float, float]] = [(0.0, 0.0), (0.50, 0.0), (0.95, 0.0)]
    nphotons = 40_000

    rows = []  # list of (label, color, metrics_list, hits_list)

    # Row 0: Bare f/4 Newtonian (no coma corrector)
    print("[1/4] Tracing bare Quattro 200P f/4 (no coma corrector)...")
    cfg_bare = Quattro200PConfig(
        mirror_coating="ideal",
        tube_interior="ideal_absorber",
        detector_width_u=32.0,
        detector_height_v=32.0,
    )
    train_bare = build_quattro200p(cfg_bare, build_bvh=True)
    m_bare, h_bare = spot_diagram_sweep(
        train_bare, cfg_bare, angles, nphotons_per_star=nphotons, seed=42, direct_only=True
    )
    rows.append((
        f"No CC (Bare f/4)\nFP x={cfg_bare.detector_x:.1f} mm",
        "#fb7185",
        m_bare,
        h_bare,
    ))
    print(
        "  Bare f/4: "
        + ", ".join(f"{m.theta_x_deg:.2f}deg RMS={m.rms_radius_um:.2f}um" for m in m_bare)
    )

    # Rows 1-3: CC at BF = 53 mm (-2 mm), 55 mm (optimal), 57 mm (+2 mm)
    scan_specs = [
        (-2.0, "BF=53 mm (-2 mm)", "#38bdf8"),
        (0.0, "BF=55 mm (OPTIMAL)", "#22c55e"),
        (+2.0, "BF=57 mm (+2 mm)", "#38bdf8"),
    ]
    for idx, (dbf, tag, color) in enumerate(scan_specs, start=2):
        print(f"[{idx}/4] Refocusing & tracing {tag}...")
        cfg_cc = refocus_cc_on_axis(dbf)
        train_cc = build_quattro200p(cfg_cc, build_bvh=True)
        m_cc, h_cc = spot_diagram_sweep(
            train_cc, cfg_cc, angles, nphotons_per_star=nphotons, seed=42, direct_only=True
        )
        label = (
            f"{tag}\n"
            f"L1 x={cfg_cc.corrector_front_x:.1f} mm\n"
            f"FP x={cfg_cc.detector_x:.1f} mm"
        )
        rows.append((label, color, m_cc, h_cc))
        print(
            f"  {tag} (L1 x={cfg_cc.corrector_front_x:.1f}, FP x={cfg_cc.detector_x:.1f}): "
            + ", ".join(f"{m.theta_x_deg:.2f}deg RMS={m.rms_radius_um:.2f}um" for m in m_cc)
        )

    # Compute a single unified scale across all rows and columns so nothing clips
    max_extent_um = 0.0
    for _, _, m_list, h_list in rows:
        for m, h in zip(m_list, h_list):
            if h.n_detected == 0:
                continue
            du = (h.u_mm - m.centroid_u_mm) * 1e3
            dv = (h.v_mm - m.centroid_v_mm) * 1e3
            ext = float(max(np.percentile(np.abs(du), 99.8), np.percentile(np.abs(dv), 99.8)))
            max_extent_um = max(max_extent_um, ext)

    # Round up to a clean multiple of 20 um with comfortable margin
    box_half_um = float(np.ceil((max_extent_um * 1.12) / 20.0) * 20.0)
    print(f"\nUnified plot half-width: +/-{box_half_um:.0f} um (max 99.8% extent = {max_extent_um:.1f} um)")

    # Plot grid: 4 rows x 3 columns, identical scales on every panel
    nrows = len(rows)
    ncols = len(angles)
    airy_radius_um = 2.68  # 1.22 * 0.55 um * f/4

    fig, axes = plt.subplots(nrows, ncols, figsize=(11.2, 13.8), sharex=True, sharey=True)

    # Column header reference u_mm from the optimal CC row (row index 2)
    ref_metrics = rows[2][2]

    for r, (row_label, color, m_list, h_list) in enumerate(rows):
        for c, (m, h) in enumerate(zip(m_list, h_list)):
            ax = axes[r, c]
            du = (h.u_mm - m.centroid_u_mm) * 1e3
            dv = (h.v_mm - m.centroid_v_mm) * 1e3
            if len(du) > 15_000:
                step = len(du) // 15_000
                du, dv = du[::step], dv[::step]

            ax.scatter(du, dv, s=0.7, alpha=0.40, color=color, edgecolors="none", rasterized=True)
            circ = plt.Circle((0.0, 0.0), airy_radius_um, fill=False, color="#fbbf24", lw=1.0, ls="--")
            ax.add_patch(circ)

            ax.set_xlim(-box_half_um, box_half_um)
            ax.set_ylim(-box_half_um, box_half_um)
            ax.set_aspect("equal")
            ax.set_facecolor("#0b1020")
            ax.grid(True, color="#1e293b", lw=0.6)

            if r == 0:
                u_ref = ref_metrics[c].centroid_u_mm
                ax.set_title(
                    f"Field = {m.theta_x_deg:.2f} deg (u={u_ref:+.1f} mm)",
                    fontsize=10.5,
                    pad=6,
                )
            if c == 0:
                ax.set_ylabel(row_label, fontsize=9.5, labelpad=8)
            if r == nrows - 1:
                ax.set_xlabel("du (um)", fontsize=9.5)

            ax.text(
                0.04,
                0.95,
                f"RMS={m.rms_radius_um:.2f} um\nEE80={m.ee80_um:.2f} um",
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=8.5,
                color="#e2e8f0",
                bbox=dict(boxstyle="round,pad=0.28", fc="#0f172a", ec="#334155", alpha=0.88),
            )

    fig.suptitle(
        "4-Element GPU Coma Corrector Position Scan vs. Bare f/4 Newtonian\n"
        f"(Refocused On-Axis, Unified Scale: +/-{box_half_um:.0f} um, Dashed Circle = f/4 Airy Disk 2.68 um)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved {out_path} in {timer() - t0:.1f}s")


if __name__ == "__main__":
    main()
