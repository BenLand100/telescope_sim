#!/usr/bin/env python
"""Simulate a statically unsquared focuser (0.50 deg, collimated) as the baseline,
plus dynamic gravity-induced imaging-train tilt (+0.10 deg, +0.25 deg parallel,
and +0.15 deg perpendicular) on top of that baseline.

Generates:
  - ``outputs/flat_field_study/08_unsquared_focuser_baseline_knees.png``:
      Baseline 2D flat field, asymmetric +u / -u / +/-v vignetting knees vs ideal f/4,
      and static deviation from a perfectly squared nominal telescope.
  - ``outputs/flat_field_study/09_unsquared_focuser_gravity_post_bge.png``:
      Raw ratio, post-linear-BGE grayscale astro-stretch embossed rings, and 1D cuts
      for gravity tilt relative to the collimated unsquared-focuser baseline.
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
    center_norm_2d,
    run_stratified_flat,
    style_ax,
)
from scripts.plot_post_bge_tilt import subtract_linear_plane
from telescope_sim.instruments.quattro200p import Quattro200PConfig


def make_collimated_unsquared_cfg(
    static_tilt_deg: float = 0.50,
    extra_grav_u_deg: float = 0.0,
    extra_grav_v_deg: float = 0.0,
) -> Quattro200PConfig:
    """Build a Quattro 200P with a statically unsquared focuser (collimated) + optional gravity sag."""
    a_rad = np.deg2rad(static_tilt_deg)
    x_piv = 212.328
    z_sec = 542.0
    t_hit = x_piv / (np.cos(a_rad) + np.sin(a_rad))
    x_hit = t_hit * np.sin(a_rad)
    z_hit = z_sec + x_hit
    gamma_arcmin = float(np.rad2deg(np.arctan2(x_hit, z_hit)) * 60.0)
    d_path = float((np.hypot(x_hit, z_hit) + t_hit) - (z_sec + x_piv))
    sec_arcmin = 0.5 * (static_tilt_deg * 60.0 + gamma_arcmin)
    prim_arcmin = gamma_arcmin

    cfg = Quattro200PConfig.with_imaging_train(
        active_filter="L",
        include_lens_hood=True,
        imaging_train_tilt_u_arcmin=(static_tilt_deg + extra_grav_u_deg) * 60.0,
        imaging_train_tilt_v_arcmin=extra_grav_v_deg * 60.0,
        secondary_tilt_y_arcmin=sec_arcmin,
        primary_tilt_y_arcmin=prim_arcmin,
    )
    cfg.focuser_travel_mm -= d_path
    return cfg


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Slightly wider 1.55 deg cone so the 0.194 deg tilted optical axis fills 100% of both corners
    strata_base = [(0.0, 1.55, 160_000_000)]
    strata_test = [(0.0, 1.55, 120_000_000)]

    print("=== [0/4] Nominal Perfectly Squared Reference (120M) ===")
    cfg_nom = Quattro200PConfig.with_imaging_train(active_filter="L", include_lens_hood=True)
    res_nom = run_stratified_flat(cfg_nom, "Nominal Squared", strata_test, seed_base=31000)

    print("\n=== [1/4] Baseline: 0.50 deg Unsquared Focuser, Collimated (160M) ===")
    cfg_base = make_collimated_unsquared_cfg(static_tilt_deg=0.50)
    res_base = run_stratified_flat(cfg_base, "0.50° Unsquared Baseline", strata_base, seed_base=32000)

    print("\n=== [2/4] Gravity Test 1: +0.10 deg (6') Parallel Sag (120M) ===")
    cfg_g1 = make_collimated_unsquared_cfg(static_tilt_deg=0.50, extra_grav_u_deg=0.10)
    res_g1 = run_stratified_flat(cfg_g1, "Baseline + 0.10° u-Sag", strata_test, seed_base=33000)

    print("\n=== [3/4] Gravity Test 2: +0.25 deg (15') Parallel Sag (120M) ===")
    cfg_g2 = make_collimated_unsquared_cfg(static_tilt_deg=0.50, extra_grav_u_deg=0.25)
    res_g2 = run_stratified_flat(cfg_g2, "Baseline + 0.25° u-Sag", strata_test, seed_base=34000)

    print("\n=== [4/4] Gravity Test 3: +0.15 deg (9') Perpendicular Sag (120M) ===")
    cfg_g3 = make_collimated_unsquared_cfg(static_tilt_deg=0.50, extra_grav_v_deg=0.15)
    res_g3 = run_stratified_flat(cfg_g3, "Baseline + 0.15° v-Sag", strata_test, seed_base=35000)

    extent = [res_base.u_edges[0], res_base.u_edges[-1], res_base.v_edges[0], res_base.v_edges[-1]]
    u_c = 0.5 * (res_base.u_edges[:-1] + res_base.u_edges[1:])
    v_c = 0.5 * (res_base.v_edges[:-1] + res_base.v_edges[1:])
    uu, vv = np.meshgrid(u_c, v_c)

    # --- Figure 08: Baseline 2D flat, Asymmetric Knees (+u vs -u vs +/-v), and Baseline/Nominal ratio ---
    c_base = center_norm_2d(res_base.direct_2d, res_base.u_edges, res_base.v_edges, r_norm=1.5)
    base_pct = 100.0 * res_base.direct_2d / c_base
    base_sm = gaussian_filter(base_pct, 1.0)

    # Measure illumination centroid of the >95% core to quantify static offset in mm & pixels
    core_mask = base_sm >= 95.0
    u_cent = float(np.mean(uu[core_mask]))
    v_cent = float(np.mean(vv[core_mask]))
    print(
        f"\nBaseline 95%-contour illumination center: u={u_cent:+.3f} mm ({u_cent/0.00376:+.0f} px), "
        f"v={v_cent:+.3f} mm ({v_cent/0.00376:+.0f} px)"
    )

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2))
    fig.patch.set_facecolor(BG_FIG)
    for ax in axes:
        style_ax(ax)

    # Panel 1: 2D Baseline Flat
    im0 = axes[0].imshow(base_sm, origin="lower", extent=extent, cmap="viridis", vmin=60.0, vmax=101.0, aspect="equal")
    cs = axes[0].contour(u_c, v_c, base_sm, levels=[70, 80, 90, 95, 99], colors="white", linewidths=1.0, alpha=0.9)
    axes[0].clabel(cs, fmt="%d%%", fontsize=7.5, colors="white")
    axes[0].plot(0, 0, "+", color="#94a3b8", ms=9, mew=1.5, label="Sensor center (0, 0)")
    axes[0].plot(u_cent, v_cent, "x", color="#f43f5e", ms=8, mew=2.0, label=f"95% core center ({u_cent:+.2f} mm / {u_cent/0.00376:+.0f} px)")
    cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    cb0.set_label("Relative Illumination (%)", color=FG_TEXT, fontsize=8)
    cb0.ax.tick_params(colors=FG_SUB, labelsize=8)
    axes[0].set_title("Baseline Flat: 0.50° Unsquared Focuser (Collimated)")
    axes[0].set_xlabel("Sensor u (mm)")
    axes[0].set_ylabel("Sensor v (mm)")
    axes[0].legend(loc="lower left", fontsize=7.3, facecolor=BG_FIG, edgecolor=SPINE_COL, labelcolor=FG_TEXT)

    # Panel 2: Asymmetric Vignetting Knees (+u vs -u vs +/-v vs Ideal f/4)
    v_strip = np.abs(v_c) <= 1.2
    u_strip = np.abs(u_c) <= 1.2
    prof_u = np.mean(base_pct[v_strip, :], axis=0)
    prof_v = np.mean(base_pct[:, u_strip], axis=1)

    pos_u = u_c >= 0.0
    neg_u = u_c <= 0.0
    r_pos_u = u_c[pos_u]
    dev_pos_u = prof_u[pos_u] - 100.0 / ((1.0 + (r_pos_u / 800.0) ** 2) ** 2)
    r_neg_u = -u_c[neg_u][::-1]
    dev_neg_u = prof_u[neg_u][::-1] - 100.0 / ((1.0 + (r_neg_u / 800.0) ** 2) ** 2)

    pos_v = v_c >= 0.0
    r_pos_v = v_c[pos_v]
    dev_pos_v = 0.5 * (prof_v[pos_v] + prof_v[v_c <= 0.0][::-1][:len(r_pos_v)]) - 100.0 / ((1.0 + (r_pos_v / 800.0) ** 2) ** 2)

    # Also compare to Nominal squared horizontal cut
    c_nom = center_norm_2d(res_nom.direct_2d, res_nom.u_edges, res_nom.v_edges, r_norm=1.5)
    nom_u = np.mean(100.0 * res_nom.direct_2d[v_strip, :] / c_nom, axis=0)
    dev_nom_u = 0.5 * (nom_u[pos_u] + nom_u[neg_u][::-1]) - 100.0 / ((1.0 + (r_pos_u / 800.0) ** 2) ** 2)

    ax1 = axes[1]
    ax1.axhline(0.0, color="#94a3b8", ls="--", lw=1.0, label="Ideal f/4 (cos⁴θ)")
    ax1.plot(r_pos_u, gaussian_filter(dev_nom_u, 0.8), ":", color="#94a3b8", lw=1.8, label="Nominal Squared (symmetric)")
    ax1.plot(r_pos_u, gaussian_filter(dev_pos_u, 0.8), "-", color="#f59e0b", lw=2.2, label="Baseline +u side (shifted knee)")
    ax1.plot(r_neg_u, gaussian_filter(dev_neg_u, 0.8), "-", color="#38bdf8", lw=2.2, label="Baseline -u side (earlier knee)")
    ax1.plot(r_pos_v, gaussian_filter(dev_pos_v, 0.8), "--", color="#10b981", lw=1.8, label="Baseline ±v axis (orthogonal)")
    ax1.axvline(4.8, color="#f43f5e", ls=":", lw=1.1, alpha=0.8)
    ax1.axvline(6.0, color="#a78bfa", ls=":", lw=1.1, alpha=0.8)
    ax1.text(4.9, -2.0, "CC L1\n(4.8 mm)", color="#f43f5e", fontsize=7.5, va="top")
    ax1.text(6.1, -18.5, "Nominal Sec\n(6.0 mm)", color="#a78bfa", fontsize=7.5, va="top")
    ax1.set_xlim(0.0, 11.75)
    ax1.set_ylim(-24.0, 2.5)
    ax1.set_xlabel("Distance from Sensor Center |u| or |v| (mm)")
    ax1.set_ylabel("Deviation from Ideal f/4 (% pts)")
    ax1.set_title("Baseline Vignetting Knees: +u vs. -u Asymmetry")
    ax1.grid(True, color=GRID_COL, lw=0.7)
    ax1.legend(loc="lower left", fontsize=7.6, facecolor=BG_FIG, edgecolor=SPINE_COL, labelcolor=FG_TEXT)

    # Panel 3: Baseline / Nominal Squared (shows the static offset built into the baseline!)
    r_stat = res_base.direct_2d / np.maximum(res_nom.direct_2d, 1e-30)
    r_stat /= float(np.mean(r_stat))
    stat_sm = gaussian_filter((r_stat - 1.0) * 100.0, 1.0)
    vlim_s = max(2.0, float(np.ceil(np.percentile(np.abs(stat_sm), 99.0) * 2.0) / 2.0))
    im2 = axes[2].imshow(stat_sm, origin="lower", extent=extent, cmap="RdBu_r", vmin=-vlim_s, vmax=vlim_s, aspect="equal")
    axes[2].contour(u_c, v_c, stat_sm, levels=[0.0], colors="#0f172a", linewidths=0.9, linestyles="--", alpha=0.8)
    cb2 = fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    cb2.set_label("Baseline / Nominal - 1 (%)", color=FG_TEXT, fontsize=8)
    cb2.ax.tick_params(colors=FG_SUB, labelsize=8)
    axes[2].set_title("Static Illumination Shift vs. Perfectly Squared OTA")
    axes[2].set_xlabel("Sensor u (mm)")
    axes[2].set_ylabel("Sensor v (mm)")

    fig.suptitle(
        "Collimated 0.50° Unsquared-Focuser Baseline: 2D Flat, Asymmetric Vignetting Knees & Static Offset",
        fontsize=12.4, fontweight="bold", color=FG_TEXT,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_08 = OUT_DIR / "08_unsquared_focuser_baseline_knees.png"
    fig.savefig(out_08, dpi=170, facecolor=BG_FIG)
    plt.close(fig)

    # --- Figure 09: Gravity Tilt Tests on top of the Collimated Unsquared Baseline (Raw + Post-Linear-BGE + 1D Cut) ---
    tests = [
        ("+0.10° (6') Parallel u-Sag\n(~40 px gravity shift)", res_g1, "u"),
        ("+0.25° (15') Parallel u-Sag\n(~100 px gravity shift)", res_g2, "u"),
        ("+0.15° (9') Orthogonal v-Sag\n(~60 px gravity shift)", res_g3, "v"),
    ]

    fig2, axes2 = plt.subplots(3, 3, figsize=(15.5, 11.4), gridspec_kw={"height_ratios": [1.0, 1.0, 0.9]})
    fig2.patch.set_facecolor(BG_FIG)

    for col, (title, res_t, axis_tag) in enumerate(tests):
        ratio = res_t.direct_2d / np.maximum(res_base.direct_2d, 1e-30)
        ratio /= float(np.mean(ratio))
        raw_pct = (ratio - 1.0) * 100.0
        post_bge_pct, plane_pct, coef = subtract_linear_plane(raw_pct, u_c, v_c)

        raw_sm = gaussian_filter(raw_pct, 1.1)
        bge_sm = gaussian_filter(post_bge_pct, 1.1)

        inner = np.hypot(uu, vv) <= 9.5
        bge_pv = float(np.percentile(bge_sm[inner], 99.0) - np.percentile(bge_sm[inner], 1.0))
        print(
            f"  {title.splitlines()[0]:32s}: linear slope=({coef[1]:+.3f} u, {coef[2]:+.3f} v) %/mm, "
            f"post-BGE embossed ring P-V (r<9.5mm)={bge_pv:.2f}%"
        )

        # Row 0: Raw ratio
        ax0 = axes2[0, col]
        style_ax(ax0)
        vlim_r = max(1.0, float(np.ceil(np.percentile(np.abs(raw_sm), 99.0) * 2.0) / 2.0))
        im0 = ax0.imshow(raw_sm, origin="lower", extent=extent, cmap="RdBu_r", vmin=-vlim_r, vmax=vlim_r, aspect="equal")
        ax0.contour(u_c, v_c, raw_sm, levels=[0.0], colors="#0f172a", linewidths=0.9, linestyles="--", alpha=0.8)
        cb0 = fig2.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)
        cb0.set_label("Test / Baseline - 1 (%)", color=FG_TEXT, fontsize=7.5)
        cb0.ax.tick_params(colors=FG_SUB, labelsize=7.5)
        ax0.set_title(title, fontsize=9.5)
        ax0.set_xlabel("Sensor u (mm)", fontsize=8)
        ax0.set_ylabel("Raw Ratio\nSensor v (mm)" if col == 0 else "Sensor v (mm)", fontsize=8.2)

        # Row 1: Post-Linear-BGE grayscale astro-stretch
        ax1 = axes2[1, col]
        style_ax(ax1)
        vlim_b = max(0.6, float(np.ceil(np.percentile(np.abs(bge_sm), 99.2) * 4.0) / 4.0))
        im1 = ax1.imshow(bge_sm, origin="lower", extent=extent, cmap="gray", vmin=-vlim_b, vmax=vlim_b, aspect="equal")
        ax1.add_patch(Circle((0, 0), 4.8, fill=False, ec="#38bdf8", lw=1.0, ls=":", alpha=0.75))
        ax1.add_patch(Circle((u_cent, v_cent), 4.8, fill=False, ec="#f59e0b", lw=1.0, ls="--", alpha=0.75))
        cb1 = fig2.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
        cb1.set_label("Post-BGE Residual (%)", color=FG_TEXT, fontsize=7.5)
        cb1.ax.tick_params(colors=FG_SUB, labelsize=7.5)
        ax1.set_title(f"Post-Linear-BGE (Ring P-V: {bge_pv:.2f}%)", fontsize=9.5)
        ax1.set_xlabel("Sensor u (mm)", fontsize=8)
        ax1.set_ylabel("Post-Linear-BGE\nSensor v (mm)" if col == 0 else "Sensor v (mm)", fontsize=8.2)
        if col == 0:
            ax1.text(
                0.03, 0.04, "Cyan: r=4.8 mm @ sensor center\nOrange: r=4.8 mm @ baseline core",
                transform=ax1.transAxes, va="bottom", ha="left", fontsize=7.0, color="#f8fafc",
                bbox=dict(boxstyle="round,pad=0.2", fc="#0f172a", ec="#475569", alpha=0.88),
            )

        # Row 2: 1D cut along gravity-sag axis
        ax2 = axes2[2, col]
        style_ax(ax2)
        if axis_tag == "u":
            coord = u_c
            sl_raw = gaussian_filter(np.mean(raw_pct[np.abs(v_c) <= 1.5, :], axis=0), 1.0)
            sl_pln = np.mean(plane_pct[np.abs(v_c) <= 1.5, :], axis=0)
            sl_bge = gaussian_filter(np.mean(post_bge_pct[np.abs(v_c) <= 1.5, :], axis=0), 1.0)
            xlabel = "Sensor u along Sag Axis (mm)"
            lim = 11.75
        else:
            coord = v_c
            sl_raw = gaussian_filter(np.mean(raw_pct[:, np.abs(u_c) <= 1.5], axis=1), 1.0)
            sl_pln = np.mean(plane_pct[:, np.abs(u_c) <= 1.5], axis=1)
            sl_bge = gaussian_filter(np.mean(post_bge_pct[:, np.abs(u_c) <= 1.5], axis=1), 1.0)
            xlabel = "Sensor v along Sag Axis (mm)"
            lim = 7.85
        ax2.axhline(0.0, color="#64748b", ls=":", lw=0.9)
        ax2.axvline(-4.8, color="#38bdf8", ls=":", lw=0.9, alpha=0.7)
        ax2.axvline(+4.8, color="#38bdf8", ls=":", lw=0.9, alpha=0.7)
        ax2.plot(coord, sl_raw, color="#f59e0b", lw=1.7, alpha=0.85, label="Raw S-curve")
        ax2.plot(coord, sl_pln, "--", color="#94a3b8", lw=1.3, label="Linear BGE plane")
        ax2.plot(coord, sl_bge, color="#f8fafc", lw=2.2, label="Post-BGE residual")
        ax2.set_xlim(-lim, lim)
        ax2.set_xlabel(xlabel, fontsize=8)
        ax2.set_ylabel("Residual (%)" if col == 0 else "", fontsize=8.2)
        ax2.set_title(f"1D Cut along {axis_tag}-Sag Axis", fontsize=9.0)
        ax2.grid(True, color=GRID_COL, lw=0.7)
        if col == 0:
            ax2.legend(loc="upper left", fontsize=7.5, facecolor=BG_FIG, edgecolor=SPINE_COL, labelcolor=FG_TEXT)

    fig2.suptitle(
        "Gravity Sag on Top of a Collimated 0.50° Unsquared-Focuser Baseline — Post-Linear-BGE Embossed Rings",
        fontsize=12.4, fontweight="bold", color=FG_TEXT,
    )
    fig2.tight_layout(rect=[0, 0, 1, 0.96])
    out_09 = OUT_DIR / "09_unsquared_focuser_gravity_post_bge.png"
    fig2.savefig(out_09, dpi=170, facecolor=BG_FIG)
    plt.close(fig2)

    print(f"\nSaved {out_08} and {out_09} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
