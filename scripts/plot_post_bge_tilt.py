#!/usr/bin/env python
"""Generate post-linear-BGE (degree-1 plane subtracted) 2D residual maps for
imaging-train compression-ring tilts (0.10°, 0.25°, 0.50°, 1.00°).

Produces ``outputs/flat_field_study/07_post_bge_embossed_rings.png``:
  - Top row: Raw normalized ratio (Tilted / Nominal - 1, %)
  - Middle row: Post-Linear-BGE residual (degree-1 plane a + b*u + c*v subtracted)
    -> exposes the exact embossed/beveled ring at r ~ 4.5-6 mm!
  - Bottom row: Horizontal cut along tilt axis (|v| < 1.5 mm) comparing raw S-curve,
    best-fit linear BGE plane, and post-BGE residual.
"""

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from scipy.ndimage import gaussian_filter

from scripts.analyze_flat_field_vignetting import (
    BG_FIG,
    FG_SUB,
    FG_TEXT,
    GRID_COL,
    OUT_DIR,
    SPINE_COL,
    run_stratified_flat,
    style_ax,
)
from telescope_sim.instruments.quattro200p import Quattro200PConfig


def subtract_linear_plane(arr_2d: np.ndarray, u_c: np.ndarray, v_c: np.ndarray):
    """Fit and subtract a 2D linear plane (a + b*u + c*v) via least squares."""
    uu, vv = np.meshgrid(u_c, v_c)
    X = np.column_stack([np.ones(uu.size), uu.ravel(), vv.ravel()])
    coef, _, _, _ = np.linalg.lstsq(X, arr_2d.ravel(), rcond=None)
    plane = (X @ coef).reshape(arr_2d.shape)
    return arr_2d - plane, plane, coef


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    tilts_deg = [0.10, 0.25, 0.50, 1.00]
    strata = [(0.0, 1.45, 120_000_000)]  # ~12M direct hits per case (~19s each)

    cfg_nom = Quattro200PConfig.with_imaging_train(active_filter="L", include_lens_hood=True)
    res_nom = run_stratified_flat(cfg_nom, "Nominal (0.00°)", strata, seed_base=21000)

    extent = [res_nom.u_edges[0], res_nom.u_edges[-1], res_nom.v_edges[0], res_nom.v_edges[-1]]
    u_c = 0.5 * (res_nom.u_edges[:-1] + res_nom.u_edges[1:])
    v_c = 0.5 * (res_nom.v_edges[:-1] + res_nom.v_edges[1:])
    v_band = np.abs(v_c) <= 1.5

    fig, axes = plt.subplots(3, 4, figsize=(18.5, 11.4), gridspec_kw={"height_ratios": [1.0, 1.0, 0.9]})
    fig.patch.set_facecolor(BG_FIG)

    for col, t_deg in enumerate(tilts_deg):
        cfg_t = Quattro200PConfig.with_imaging_train(
            active_filter="L",
            include_lens_hood=True,
            imaging_train_tilt_u_arcmin=t_deg * 60.0,
        )
        res_t = run_stratified_flat(
            cfg_t, f"Tilt {t_deg:.2f}°", strata, seed_base=22000 + col * 1000
        )

        ratio = res_t.direct_2d / np.maximum(res_nom.direct_2d, 1e-30)
        ratio /= float(np.mean(ratio))
        raw_pct = (ratio - 1.0) * 100.0
        post_bge_pct, plane_pct, coef = subtract_linear_plane(raw_pct, u_c, v_c)

        raw_sm = gaussian_filter(raw_pct, 1.1)
        bge_sm = gaussian_filter(post_bge_pct, 1.1)

        # Quantify embossed ring peak-to-valley inside r < 10 mm
        uu, vv = np.meshgrid(u_c, v_c)
        rr = np.hypot(uu, vv)
        inner = rr <= 9.5
        bge_pv = float(np.percentile(bge_sm[inner], 99.0) - np.percentile(bge_sm[inner], 1.0))
        bge_full_pv = float(np.percentile(bge_sm, 99.5) - np.percentile(bge_sm, 0.5))
        raw_pv = float(np.percentile(raw_sm, 99.5) - np.percentile(raw_sm, 0.5))
        print(
            f"  Tilt {t_deg:.2f}° ({t_deg*60:.0f}'): raw P-V={raw_pv:.2f}%, "
            f"linear slope={coef[1]:+.3f}%/mm, post-BGE embossed ring P-V (r<9.5mm)={bge_pv:.2f}% (full={bge_full_pv:.2f}%)"
        )

        # Row 0: Raw ratio
        ax0 = axes[0, col]
        style_ax(ax0)
        vlim_raw = max(1.0, float(np.ceil(np.percentile(np.abs(raw_sm), 99.0) * 2.0) / 2.0))
        im0 = ax0.imshow(raw_sm, origin="lower", extent=extent, cmap="RdBu_r", vmin=-vlim_raw, vmax=vlim_raw, aspect="equal")
        ax0.contour(u_c, v_c, raw_sm, levels=[0.0], colors="#0f172a", linewidths=0.9, linestyles="--", alpha=0.8)
        cb0 = fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)
        cb0.set_label("Raw Ratio - 1 (%)", color=FG_TEXT, fontsize=7.5)
        cb0.ax.tick_params(colors=FG_SUB, labelsize=7.5)
        ax0.set_title(f"Tilt = {t_deg:.2f}° ({t_deg*60:.0f}') — Raw", fontsize=9.8)
        ax0.set_xlabel("Sensor u (mm)", fontsize=8)
        ax0.set_ylabel("Raw Ratio\nSensor v (mm)" if col == 0 else "Sensor v (mm)", fontsize=8.2)

        # Row 1: Post-Linear-BGE residual (gray/RdBu diverging to highlight embossed 3D ring!)
        ax1 = axes[1, col]
        style_ax(ax1)
        vlim_bge = max(0.5, float(np.ceil(np.percentile(np.abs(bge_sm), 99.2) * 4.0) / 4.0))
        im1 = ax1.imshow(bge_sm, origin="lower", extent=extent, cmap="gray", vmin=-vlim_bge, vmax=vlim_bge, aspect="equal")
        # Subtle dashed reference circle at r = 4.8 mm (CC L1 knee)
        ax1.add_patch(Circle((0, 0), 4.8, fill=False, ec="#38bdf8", lw=1.0, ls=":", alpha=0.75))
        cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
        cb1.set_label("Post-BGE Residual (%)", color=FG_TEXT, fontsize=7.5)
        cb1.ax.tick_params(colors=FG_SUB, labelsize=7.5)
        ax1.set_title(f"Post-Linear-BGE (Ring P-V: {bge_pv:.2f}%)", fontsize=9.5)
        ax1.set_xlabel("Sensor u (mm)", fontsize=8)
        ax1.set_ylabel("Post-Linear-BGE\nSensor v (mm)" if col == 0 else "Sensor v (mm)", fontsize=8.2)
        if col == 0:
            ax1.text(
                0.03, 0.05, "Cyan dotted: r = 4.8 mm\n(CC L1 vignetting knee)",
                transform=ax1.transAxes, va="bottom", ha="left", fontsize=7.2, color="#38bdf8",
                bbox=dict(boxstyle="round,pad=0.2", fc="#0f172a", ec="#38bdf8", alpha=0.85),
            )

        # Row 2: 1D horizontal cut along tilt axis (|v| < 1.5 mm)
        ax2 = axes[2, col]
        style_ax(ax2)
        sl_raw = gaussian_filter(np.mean(raw_pct[v_band, :], axis=0), 1.0)
        sl_plane = np.mean(plane_pct[v_band, :], axis=0)
        sl_bge = gaussian_filter(np.mean(post_bge_pct[v_band, :], axis=0), 1.0)
        ax2.axhline(0.0, color="#64748b", ls=":", lw=0.9)
        ax2.axvline(-4.8, color="#38bdf8", ls=":", lw=0.9, alpha=0.7)
        ax2.axvline(+4.8, color="#38bdf8", ls=":", lw=0.9, alpha=0.7)
        ax2.plot(u_c, sl_raw, color="#f59e0b", lw=1.7, alpha=0.85, label="Raw S-curve")
        ax2.plot(u_c, sl_plane, "--", color="#94a3b8", lw=1.3, label="Linear BGE plane")
        ax2.plot(u_c, sl_bge, color="#f8fafc", lw=2.2, label="Post-BGE residual")
        ax2.set_xlim(-11.75, 11.75)
        ax2.set_xlabel("Sensor u along Tilt Axis (mm)", fontsize=8)
        ax2.set_ylabel("Residual (%)" if col == 0 else "", fontsize=8.2)
        ax2.set_title(f"Horizontal Cut (|v| < 1.5 mm)", fontsize=9.0)
        ax2.grid(True, color=GRID_COL, lw=0.7)
        if col == 0:
            ax2.legend(loc="upper left", fontsize=7.3, facecolor=BG_FIG, edgecolor=SPINE_COL, labelcolor=FG_TEXT)

    fig.suptitle(
        "Post-Linear-BGE Embossed Ring Artifact from Imaging-Train Compression-Ring Tilt (Grayscale Astro-Stretch View)",
        fontsize=12.5, fontweight="bold", color=FG_TEXT,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = OUT_DIR / "07_post_bge_embossed_rings.png"
    fig.savefig(out_path, dpi=170, facecolor=BG_FIG)
    plt.close(fig)
    print(f"Saved {out_path} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
