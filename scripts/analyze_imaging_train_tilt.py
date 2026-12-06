#!/usr/bin/env python
"""High-statistics study of successive mechanical tilts of the imaging train
pivoting at the 2" focuser drawtube compression ring (x_pivot = drawtube_x_max).

Generates:
  - ``outputs/flat_field_study/05_imaging_train_tilt_2d_ratios.png``:
      Top row: Direct-light normalized 2D ratio maps (Tilted / Nominal - 1, %)
      for 0.10°, 0.25°, 0.50°, and 1.00° tilts.
      Bottom row: Full 2pi Lambertian (Direct + Indirect) normalized 2D ratio maps
      showing how the corrector-spacer stray-light ring responds to the tilt.
  - ``outputs/flat_field_study/06_imaging_train_tilt_profiles_and_modes.png``:
      (a) Horizontal slice along the tilt axis u (|v| < 1.5 mm)
      (b) Azimuthal modes m=0 (circular) & m=1 (dipole) vs radius r
      (c) Scaling of peak m=1 dipole, m=0 circular P-V, and edge-to-edge defocus vs tilt angle.
"""

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from scripts.analyze_flat_field_vignetting import (
    BG_AX,
    BG_FIG,
    FG_SUB,
    FG_TEXT,
    GRID_COL,
    OUT_DIR,
    SPINE_COL,
    azimuthal_fourier_modes,
    run_stratified_flat,
    style_ax,
)
from telescope_sim.instruments.quattro200p import Quattro200PConfig


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    tilts_deg = [0.10, 0.25, 0.50, 1.00]
    strata = [
        (0.0, 1.45, 140_000_000),  # ~14M direct hits
        (1.45, 4.50, 100_000_000), # ~19k corrector-spacer stray hits (smooth 2D ring)
    ]

    cfg_nom = Quattro200PConfig.with_imaging_train(active_filter="L", include_lens_hood=True)
    print("=== [0/4] Nominal (0.00 deg) Baseline ===")
    res_nom = run_stratified_flat(cfg_nom, "Nominal (0.00°)", strata, seed_base=11000)

    results = []
    for idx, t_deg in enumerate(tilts_deg):
        print(f"\n=== [{idx+1}/{len(tilts_deg)}] Imaging Train Tilt = {t_deg:.2f} deg ({t_deg*60:.0f}') ===")
        cfg_t = Quattro200PConfig.with_imaging_train(
            active_filter="L",
            include_lens_hood=True,
            imaging_train_tilt_u_arcmin=t_deg * 60.0,
        )
        res_t = run_stratified_flat(
            cfg_t, f"Tilt {t_deg:.2f}° ({t_deg*60:.0f}')", strata, seed_base=12000 + idx * 1000
        )
        results.append((t_deg, cfg_t, res_t))

    extent = [res_nom.u_edges[0], res_nom.u_edges[-1], res_nom.v_edges[0], res_nom.v_edges[-1]]
    u_c = 0.5 * (res_nom.u_edges[:-1] + res_nom.u_edges[1:])
    v_c = 0.5 * (res_nom.v_edges[:-1] + res_nom.v_edges[1:])
    r_bins = np.arange(1.0, 12.5, 0.75)

    # --- Figure 05: 2x4 Grid (Top = Direct-Only Ratio, Bottom = Total 2pi Flat Ratio) ---
    fig, axes = plt.subplots(2, 4, figsize=(18.5, 8.2))
    fig.patch.set_facecolor(BG_FIG)

    summary = {"pivot_x_mm": round(cfg_nom.drawtube_x_max, 2), "tilts": []}
    slice_curves_dir = []
    slice_curves_tot = []
    mode_curves_dir = []

    for col, (t_deg, cfg_t, res_t) in enumerate(results):
        # Lever arms from pivot (drawtube_x_max = 212.33 mm)
        l1_shift_mm = abs(cfg_nom.drawtube_x_max - cfg_nom.corrector_front_x) * np.tan(np.deg2rad(t_deg))
        sens_shift_mm = abs(cfg_nom.detector_x - cfg_nom.drawtube_x_max) * np.tan(np.deg2rad(t_deg))
        defocus_um = cfg_nom.detector_width_u * np.tan(np.deg2rad(t_deg)) * 1e3

        ratio_dir = res_t.direct_2d / np.maximum(res_nom.direct_2d, 1e-30)
        ratio_dir /= float(np.mean(ratio_dir))

        ratio_tot = res_t.total_2d / np.maximum(res_nom.total_2d, 1e-30)
        ratio_tot /= float(np.mean(ratio_tot))

        rm_d, m0_d, m1_d, m2_d = azimuthal_fourier_modes(ratio_dir, res_nom.u_edges, res_nom.v_edges, r_bins)
        rm_t, m0_t, m1_t, m2_t = azimuthal_fourier_modes(ratio_tot, res_nom.u_edges, res_nom.v_edges, r_bins)

        m0_d_pv = float(np.nanmax(m0_d) - np.nanmin(m0_d))
        m1_d_max = float(np.nanmax(m1_d))
        m0_t_pv = float(np.nanmax(m0_t) - np.nanmin(m0_t))
        m1_t_max = float(np.nanmax(m1_t))

        # Horizontal slice along tilt axis (|v| < 1.5 mm)
        v_band = np.abs(v_c) <= 1.5
        sl_dir = (np.mean(ratio_dir[v_band, :], axis=0) - 1.0) * 100.0
        sl_tot = (np.mean(ratio_tot[v_band, :], axis=0) - 1.0) * 100.0
        slice_curves_dir.append((t_deg, sl_dir))
        slice_curves_tot.append((t_deg, sl_tot))
        mode_curves_dir.append((t_deg, rm_d, m0_d, m1_d, m2_d))

        summary["tilts"].append({
            "tilt_deg": t_deg,
            "tilt_arcmin": round(t_deg * 60.0, 1),
            "l1_shift_mm": round(float(l1_shift_mm), 3),
            "sensor_shift_mm": round(float(sens_shift_mm), 3),
            "edge_to_edge_defocus_um": round(float(defocus_um), 1),
            "direct_m0_pv_pct": round(m0_d_pv, 3),
            "direct_m1_max_pct": round(m1_d_max, 3),
            "total_m0_pv_pct": round(m0_t_pv, 3),
            "total_m1_max_pct": round(m1_t_max, 3),
            "indirect_to_direct_pct": round(100.0 * (res_t.ghost_flux + res_t.mech_flux) / res_t.direct_flux, 3),
        })

        # Symmetric scale tailored per column so small tilts (0.10 deg) and large tilts (1.00 deg) are both readable
        vlim = max(0.8, min(5.5, float(np.ceil(max(m1_d_max, m1_t_max) * 1.4 * 2.0) / 2.0)))

        for row, (r2d, tag, m0pv, m1mx) in enumerate([
            (ratio_dir, "Direct Light", m0_d_pv, m1_d_max),
            (ratio_tot, "Total (Direct + Spacer Stray)", m0_t_pv, m1_t_max),
        ]):
            ax = axes[row, col]
            style_ax(ax)
            dev_pct = (gaussian_filter(r2d, 1.0) - 1.0) * 100.0
            im = ax.imshow(dev_pct, origin="lower", extent=extent, cmap="RdBu_r", vmin=-vlim, vmax=vlim, aspect="equal")
            ax.contour(u_c, v_c, dev_pct, levels=[0.0], colors="#0f172a", linewidths=0.9, linestyles="--", alpha=0.8)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cb.set_label("Ratio - 1 (%)", color=FG_TEXT, fontsize=7.5)
            cb.ax.tick_params(colors=FG_SUB, labelsize=7.5)

            if row == 0:
                ax.set_title(
                    f"Tilt = {t_deg:.2f}° ({t_deg*60:.0f}')\n"
                    f"L1: {l1_shift_mm:.2f} mm | Defocus: {defocus_um:.0f} µm",
                    fontsize=9.5,
                )
            else:
                ax.set_title(f"{tag} ({t_deg:.2f}°)", fontsize=9.0)
            ax.set_xlabel("Sensor u (mm)", fontsize=8)
            if col == 0:
                ax.set_ylabel(f"{tag}\nSensor v (mm)", fontsize=8.5)
            else:
                ax.set_ylabel("Sensor v (mm)", fontsize=8)

            ax.text(
                0.03, 0.96,
                f"m=0 (Circ P-V): {m0pv:.2f}%\nm=1 (Dipole):   {m1mx:.2f}%",
                transform=ax.transAxes, va="top", ha="left", fontsize=7.5, color="#f8fafc",
                bbox=dict(boxstyle="round,pad=0.22", fc="#0f172a", ec="#475569", alpha=0.88),
            )

    fig.suptitle(
        "Imaging-Train Mechanical Tilt Around Focuser Compression Ring (x_pivot = 212.3 mm): Normalized Ratio (Tilted / Nominal - 1, %)",
        fontsize=12.5, fontweight="bold", color=FG_TEXT,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_2d = OUT_DIR / "05_imaging_train_tilt_2d_ratios.png"
    fig.savefig(out_2d, dpi=170, facecolor=BG_FIG)
    plt.close(fig)

    # --- Figure 06: 1x3 Horizontal Slice, Radial Modes, and Scaling vs Tilt Angle ---
    fig2, axes2 = plt.subplots(1, 3, figsize=(17.2, 5.2))
    fig2.patch.set_facecolor(BG_FIG)
    for ax in axes2:
        style_ax(ax)

    cols = ["#38bdf8", "#10b981", "#f59e0b", "#f43f5e"]

    # Panel 1: Horizontal slice along tilt axis u (|v| < 1.5 mm)
    ax0 = axes2[0]
    ax0.axhline(0.0, color="#94a3b8", ls="--", lw=1.0)
    for (t_deg, sl_d), (_, sl_t), col in zip(slice_curves_dir, slice_curves_tot, cols):
        ax0.plot(u_c, gaussian_filter(sl_d, 1.0), "-", lw=2.1, color=col, label=f"{t_deg:.2f}° ({t_deg*60:.0f}') Direct")
        ax0.plot(u_c, gaussian_filter(sl_t, 1.0), ":", lw=1.5, color=col, alpha=0.85)
    ax0.set_xlabel("Sensor u along Tilt Axis (mm)")
    ax0.set_ylabel("Normalized Ratio - 1 (%)")
    ax0.set_title("Horizontal Cut (|v| < 1.5 mm): Solid=Direct, Dotted=Total")
    ax0.set_xlim(-11.75, 11.75)
    ax0.grid(True, color=GRID_COL, lw=0.7)
    ax0.legend(loc="best", fontsize=8.0, facecolor=BG_FIG, edgecolor=SPINE_COL, labelcolor=FG_TEXT)

    # Panel 2: m=1 (Dipole) and m=0 (Circular) vs radius r
    ax1 = axes2[1]
    ax1.axhline(0.0, color="#94a3b8", ls="--", lw=1.0)
    for (t_deg, rm, m0, m1, _), col in zip(mode_curves_dir, cols):
        v1 = np.isfinite(m1)
        ax1.plot(rm[v1], m1[v1], "-", lw=2.1, color=col, label=f"{t_deg:.2f}°  m=1 Dipole")
        ax1.plot(rm[v1], m0[v1], "--", lw=1.3, color=col, alpha=0.75)
    ax1.set_xlabel("Field Radius r (mm)")
    ax1.set_ylabel("Mode Amplitude (%)")
    ax1.set_title("Radial Modes: Solid = m=1 Dipole, Dashed = m=0 Circular")
    ax1.set_xlim(1.0, 12.0)
    ax1.grid(True, color=GRID_COL, lw=0.7)
    ax1.legend(loc="upper right", fontsize=8.0, facecolor=BG_FIG, edgecolor=SPINE_COL, labelcolor=FG_TEXT)

    # Panel 3: Scaling curve vs tilt angle
    ax2 = axes2[2]
    ang_arr = np.array([0.0] + [t["tilt_deg"] for t in summary["tilts"]])
    m1_dir_arr = np.array([0.0] + [t["direct_m1_max_pct"] for t in summary["tilts"]])
    m1_tot_arr = np.array([0.0] + [t["total_m1_max_pct"] for t in summary["tilts"]])
    m0_dir_arr = np.array([0.0] + [t["direct_m0_pv_pct"] for t in summary["tilts"]])
    def_arr = np.array([0.0] + [t["edge_to_edge_defocus_um"] for t in summary["tilts"]])

    l1, = ax2.plot(ang_arr, m1_dir_arr, "o-", lw=2.2, color="#f43f5e", label="Peak m=1 Dipole (Direct, %)")
    l2, = ax2.plot(ang_arr, m1_tot_arr, "s--", lw=1.8, color="#fbbf24", label="Peak m=1 Dipole (Total 2π, %)")
    l3, = ax2.plot(ang_arr, m0_dir_arr, "^:", lw=1.8, color="#38bdf8", label="m=0 Circular P-V (Direct, %)")
    ax2.set_xlabel("Imaging-Train Tilt Angle (degrees)")
    ax2.set_ylabel("Flat-Field Residual Amplitude (%)")
    ax2.set_title("Flat-Field Amplitude & Sensor Defocus vs. Tilt")
    ax2.grid(True, color=GRID_COL, lw=0.7)

    ax2_r = ax2.twinx()
    ax2_r.set_facecolor("none")
    for sp in ax2_r.spines.values():
        sp.set_color(SPINE_COL)
    l4, = ax2_r.plot(ang_arr, def_arr, "d-.", lw=1.6, color="#10b981", label="Edge-to-Edge Defocus (µm, right)")
    ax2_r.axhline(38.0, color="#10b981", ls=":", lw=1.0, alpha=0.6)
    ax2_r.text(0.05, 48.0, "f/4 CFZ (~38 µm)", color="#10b981", fontsize=7.5)
    ax2_r.set_ylabel("Sensor Edge-to-Edge Defocus (µm)", color="#10b981", fontsize=8.5)
    ax2_r.tick_params(axis="y", colors="#10b981", labelsize=8.5)

    lines = [l1, l2, l3, l4]
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=7.5, facecolor=BG_FIG, edgecolor=SPINE_COL, labelcolor=FG_TEXT)

    fig2.suptitle(
        "Compression-Ring Tilt Signatures: Horizontal Cuts, Circular vs. Dipole Modes & Scaling",
        fontsize=12.2, fontweight="bold", color=FG_TEXT,
    )
    fig2.tight_layout(rect=[0, 0, 1, 0.95])
    out_prof = OUT_DIR / "06_imaging_train_tilt_profiles_and_modes.png"
    fig2.savefig(out_prof, dpi=170, facecolor=BG_FIG)
    plt.close(fig2)

    summary["runtime_sec"] = round(time.perf_counter() - t0, 1)
    (OUT_DIR / "tilt_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== ALL DONE in {summary['runtime_sec']:.1f}s ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
