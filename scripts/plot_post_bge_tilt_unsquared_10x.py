#!/usr/bin/env python
"""High-statistics (10x: 1.2B photons/case) version of 07_post_bge_embossed_rings
using a collimated 1.00° unsquared-focuser baseline shifted in the UP (+v) direction.

Produces ``outputs/flat_field_study/12_post_bge_embossed_rings_unsquared_up1deg_10x.png``:
  - Top row: Raw normalized ratio (Tilted / Baseline - 1, %)
  - Middle row: Post-Linear-BGE residual (degree-1 plane subtracted, grayscale astro-stretch)
    with r = 4.8 mm circles at sensor center (cyan) and upward-shifted baseline core (orange)
  - Bottom row: 1D horizontal cut through the upward-shifted core (|v - v_cent| < 1.5 mm)
"""

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from scipy.ndimage import gaussian_filter

from chroma.gpu.sources import flat_field_aperture
from chroma.sim import Simulation

from scripts.analyze_flat_field_vignetting import (
    BG_FIG,
    FG_SUB,
    FG_TEXT,
    GRID_COL,
    GRID_SHAPE,
    OUT_DIR,
    SPINE_COL,
    center_norm_2d,
    style_ax,
)
from scripts.plot_post_bge_tilt import subtract_linear_plane
from telescope_sim.analysis.attribution import infer_expected_direct_bounces
from telescope_sim.instruments.quattro200p import Quattro200PConfig, build_quattro200p
from telescope_sim.sources.illumination import capture_focal_plane


def make_collimated_unsquared_up_cfg(
    static_v_deg: float = 1.00,
    extra_u_deg: float = 0.0,
) -> Quattro200PConfig:
    """Build a Quattro 200P with a statically unsquared focuser shifted UP (+v) by
    ``static_v_deg`` (collimated on-axis) plus an optional dynamic ``u``-axis tilt."""
    b_rad = np.deg2rad(static_v_deg)
    x_piv = 212.328
    z_sec = 542.0
    t_hit = x_piv / np.cos(b_rad)
    y_hit = -x_piv * np.tan(b_rad)
    g_rad = np.arctan2(y_hit, z_sec)

    d_in = np.array([0.0, np.sin(g_rad), np.cos(g_rad)])
    d_out = np.array([np.cos(b_rad), np.sin(b_rad), 0.0])
    n_req = d_out - d_in
    n_req /= np.linalg.norm(n_req)
    sx_rad = np.arctan2(n_req[1], -n_req[2])
    px_rad = -g_rad
    d_path = float((np.hypot(y_hit, z_sec) + t_hit) - (z_sec + x_piv))

    cfg = Quattro200PConfig.with_imaging_train(
        active_filter="L",
        include_lens_hood=True,
        imaging_train_tilt_v_arcmin=static_v_deg * 60.0,
        imaging_train_tilt_u_arcmin=extra_u_deg * 60.0,
        secondary_tilt_x_arcmin=float(np.rad2deg(sx_rad) * 60.0),
        primary_tilt_x_arcmin=float(np.rad2deg(px_rad) * 60.0),
    )
    cfg.focuser_travel_mm -= d_path
    return cfg


def run_fast_direct_flat(
    cfg: Quattro200PConfig,
    label: str,
    n_photons: int = 1_200_000_000,
    th_max_deg: float = 1.75,
    batch_size: int = 30_000_000,
    seed_base: int = 50000,
):
    """High-throughput GPU direct-light 2D flat-field accumulator."""
    t0 = time.perf_counter()
    train = build_quattro200p(cfg, build_bvh=True)
    masks = train.solid_nominal_masks()
    exp_bounces = np.uint32(infer_expected_direct_bounces(train))

    w_u = cfg.detector_width_u
    h_v = cfg.detector_height_v
    u_edges = np.linspace(-0.5 * w_u, 0.5 * w_u, GRID_SHAPE[1] + 1)
    v_edges = np.linspace(-0.5 * h_v, 0.5 * h_v, GRID_SHAPE[0] + 1)

    direct_2d = np.zeros(GRID_SHAPE, dtype=np.float64)
    z_panel = cfg.lens_hood_z_max + 0.5
    r_panel = 0.5 * cfg.tube_outer_diameter
    half_ang = float(np.deg2rad(th_max_deg))

    n_batches = (n_photons + batch_size - 1) // batch_size
    emitted = 0
    total_direct = 0

    with Simulation(train.detector, seed=seed_base, wavelengths=train.wavelengths) as sim:
        for b in range(n_batches):
            nb = min(batch_size, n_photons - emitted)
            p = flat_field_aperture(
                nb,
                origin=(0.0, 0.0, z_panel),
                axis=(0.0, 0.0, -1.0),
                radius=r_panel,
                half_angle=half_ang,
                lambertian=True,
                wavelength=(400.0, 700.0),
                seed=seed_base + b,
                offset=emitted,
            )
            hits = capture_focal_plane(
                sim, p, cfg, record_attribution=True, solid_nominal_masks=masks
            )
            emitted += nb
            if hits.n_detected == 0:
                continue
            attr = hits.attribution
            dm = (attr.stray_count == 0) & (attr.bounce_count == exp_bounces)
            nd = int(np.sum(dm))
            if nd > 0:
                hd2, _, _ = np.histogram2d(hits.v_mm[dm], hits.u_mm[dm], bins=[v_edges, u_edges])
                direct_2d += hd2
                total_direct += nd

    dt = time.perf_counter() - t0
    print(
        f"  [{label:26s}] {n_photons/1e9:.2f}B photons in {dt:5.1f}s ({n_photons/1e6/dt:.2f}M/s) "
        f"-> {total_direct:,} direct hits",
        flush=True,
    )
    return direct_2d, u_edges, v_edges, total_direct


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    n_photons = 1_200_000_000  # 10x the 120M in plot_post_bge_tilt.py
    tilts_deg = [0.10, 0.25, 0.50, 1.00]
    cache_path = OUT_DIR / "unsquared_up1deg_10x_cache.npz"

    print("=== Running 10x-Stats (1.2B/case) Unsquared +1.00° UP Focuser Tilt Study ===", flush=True)
    cfg_base = make_collimated_unsquared_up_cfg(static_v_deg=1.00, extra_u_deg=0.0)
    base_2d, u_edges, v_edges, base_hits = run_fast_direct_flat(
        cfg_base, "Baseline (Up +1.00°)", n_photons=n_photons, seed_base=51000
    )

    tilt_maps = {}
    tilt_hits = {}
    for idx, t_deg in enumerate(tilts_deg):
        cfg_t = make_collimated_unsquared_up_cfg(static_v_deg=1.00, extra_u_deg=t_deg)
        t_2d, _, _, n_h = run_fast_direct_flat(
            cfg_t, f"Up +1.00° + {t_deg:.2f}° u-Tilt", n_photons=n_photons, seed_base=52000 + idx * 1000
        )
        tilt_maps[t_deg] = t_2d
        tilt_hits[t_deg] = n_h

    np.savez(
        cache_path,
        u_edges=u_edges,
        v_edges=v_edges,
        base_2d=base_2d,
        base_hits=base_hits,
        **{f"tilt_{t:.2f}": tilt_maps[t] for t in tilts_deg},
    )
    print(f"Cached raw 2D maps to {cache_path}", flush=True)

    # --- Plot Figure 12 (matching 07_post_bge_embossed_rings layout) ---
    extent = [u_edges[0], u_edges[-1], v_edges[0], v_edges[-1]]
    u_c = 0.5 * (u_edges[:-1] + u_edges[1:])
    v_c = 0.5 * (v_edges[:-1] + v_edges[1:])
    uu, vv = np.meshgrid(u_c, v_c)

    # Measure baseline 95% illumination core center
    c_base = center_norm_2d(base_2d, u_edges, v_edges, r_norm=1.5)
    base_sm = gaussian_filter(100.0 * base_2d / c_base, 1.0)
    core_mask = base_sm >= 95.0
    u_cent = float(np.mean(uu[core_mask]))
    v_cent = float(np.mean(vv[core_mask]))
    print(
        f"\nBaseline 95% core center: u={u_cent:+.3f} mm ({u_cent/0.00376:+.0f} px), "
        f"v={v_cent:+.3f} mm ({v_cent/0.00376:+.0f} px)",
        flush=True,
    )

    v_band = np.abs(v_c - v_cent) <= 1.5
    inner = np.hypot(uu - u_cent, vv - v_cent) <= 9.5

    fig, axes = plt.subplots(3, 4, figsize=(18.5, 11.4), gridspec_kw={"height_ratios": [1.0, 1.0, 0.9]})
    fig.patch.set_facecolor(BG_FIG)

    for col, t_deg in enumerate(tilts_deg):
        ratio = tilt_maps[t_deg] / np.maximum(base_2d, 1e-30)
        ratio /= float(np.mean(ratio))
        raw_pct = (ratio - 1.0) * 100.0
        post_bge_pct, plane_pct, coef = subtract_linear_plane(raw_pct, u_c, v_c)

        # Lighter smoothing (sigma=0.8) thanks to 10x stats!
        raw_sm = gaussian_filter(raw_pct, 0.8)
        bge_sm = gaussian_filter(post_bge_pct, 0.8)

        bge_pv = float(np.percentile(bge_sm[inner], 99.0) - np.percentile(bge_sm[inner], 1.0))
        bge_full_pv = float(np.percentile(bge_sm, 99.5) - np.percentile(bge_sm, 0.5))
        raw_pv = float(np.percentile(raw_sm, 99.5) - np.percentile(raw_sm, 0.5))
        print(
            f"  Tilt {t_deg:.2f}° ({t_deg*60:.0f}'): raw P-V={raw_pv:.2f}%, "
            f"linear slope=({coef[1]:+.3f} u, {coef[2]:+.3f} v) %/mm, "
            f"post-BGE ring P-V (r<9.5mm)={bge_pv:.2f}% (full={bge_full_pv:.2f}%)",
            flush=True,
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

        # Row 1: Post-Linear-BGE grayscale astro-stretch
        ax1 = axes[1, col]
        style_ax(ax1)
        vlim_bge = max(0.5, float(np.ceil(np.percentile(np.abs(bge_sm), 99.2) * 4.0) / 4.0))
        im1 = ax1.imshow(bge_sm, origin="lower", extent=extent, cmap="gray", vmin=-vlim_bge, vmax=vlim_bge, aspect="equal")
        ax1.add_patch(Circle((0, 0), 4.8, fill=False, ec="#38bdf8", lw=1.0, ls=":", alpha=0.75))
        ax1.add_patch(Circle((u_cent, v_cent), 4.8, fill=False, ec="#f59e0b", lw=1.1, ls="--", alpha=0.85))
        cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
        cb1.set_label("Post-BGE Residual (%)", color=FG_TEXT, fontsize=7.5)
        cb1.ax.tick_params(colors=FG_SUB, labelsize=7.5)
        ax1.set_title(f"Post-Linear-BGE (Ring P-V: {bge_pv:.2f}%)", fontsize=9.5)
        ax1.set_xlabel("Sensor u (mm)", fontsize=8)
        ax1.set_ylabel("Post-Linear-BGE\nSensor v (mm)" if col == 0 else "Sensor v (mm)", fontsize=8.2)
        if col == 0:
            ax1.text(
                0.03, 0.04,
                f"Cyan: r=4.8 mm @ sensor center\nOrange: r=4.8 mm @ core ({u_cent:+.1f}, {v_cent:+.1f}) mm",
                transform=ax1.transAxes, va="bottom", ha="left", fontsize=6.9, color="#f8fafc",
                bbox=dict(boxstyle="round,pad=0.2", fc="#0f172a", ec="#475569", alpha=0.88),
            )

        # Row 2: 1D horizontal cut through the upward-shifted core (|v - v_cent| < 1.5 mm)
        ax2 = axes[2, col]
        style_ax(ax2)
        sl_raw = gaussian_filter(np.mean(raw_pct[v_band, :], axis=0), 0.7)
        sl_plane = np.mean(plane_pct[v_band, :], axis=0)
        sl_bge = gaussian_filter(np.mean(post_bge_pct[v_band, :], axis=0), 0.7)
        ax2.axhline(0.0, color="#64748b", ls=":", lw=0.9)
        ax2.axvline(u_cent - 4.8, color="#f59e0b", ls="--", lw=0.9, alpha=0.75)
        ax2.axvline(u_cent + 4.8, color="#f59e0b", ls="--", lw=0.9, alpha=0.75)
        ax2.plot(u_c, sl_raw, color="#f59e0b", lw=1.7, alpha=0.85, label="Raw S-curve")
        ax2.plot(u_c, sl_plane, "--", color="#94a3b8", lw=1.3, label="Linear BGE plane")
        ax2.plot(u_c, sl_bge, color="#f8fafc", lw=2.2, label="Post-BGE residual")
        ax2.set_xlim(-11.75, 11.75)
        ax2.set_xlabel("Sensor u along Tilt Axis (mm)", fontsize=8)
        ax2.set_ylabel("Residual (%)" if col == 0 else "", fontsize=8.2)
        ax2.set_title(f"Horizontal Cut (|v - {v_cent:+.1f} mm| < 1.5 mm)", fontsize=8.8)
        ax2.grid(True, color=GRID_COL, lw=0.7)
        if col == 0:
            ax2.legend(loc="upper left", fontsize=7.3, facecolor=BG_FIG, edgecolor=SPINE_COL, labelcolor=FG_TEXT)

    fig.suptitle(
        f"Post-Linear-BGE Embossed Rings (10x Stats: 1.2B/case) — Collimated 1.00° Upward (+v) Unsquared Focuser",
        fontsize=12.3, fontweight="bold", color=FG_TEXT,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = OUT_DIR / "12_post_bge_embossed_rings_unsquared_up1deg_10x.png"
    fig.savefig(out_path, dpi=180, facecolor=BG_FIG)
    plt.close(fig)
    print(f"\nSaved {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
