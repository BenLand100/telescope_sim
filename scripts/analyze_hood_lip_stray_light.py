#!/usr/bin/env python
"""Simulate an asymmetrically illuminated front lip of the 12" lens hood (street-light clip)
on the collimated 0.50 deg unsquared-focuser baseline, calibrate it with the baseline
flat field, and compare the post-linear-BGE signature directly against gravitational sag.

Generates:
  - ``outputs/flat_field_study/10_hood_lip_stray_light_raw.png``:
      Raw 2D stray-light images on the ASI2600MM sensor for +x, -x, and +y illuminated
      hood lips, 1D cuts, and physical component attribution breakdown.
  - ``outputs/flat_field_study/11_hood_lip_flat_calibrated_vs_gravity.png``:
      Flat-field calibrated frames (raw ratio, post-linear-BGE grayscale astro-stretch,
      and 1D cuts) for +x, -x, and +y hood-lip stray light side-by-side with +0.25 deg
      gravitational sag on the exact same unsquared-focuser baseline.
"""

from dataclasses import dataclass
from typing import Dict, Tuple
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from scipy.ndimage import gaussian_filter

from chroma.event import Photons
from chroma.gpu.photon import GPUPhotons
from chroma.sim import Simulation

from scripts.analyze_collimated_focuser_tilt import make_collimated_unsquared_cfg
from scripts.analyze_flat_field_vignetting import (
    BG_FIG,
    FG_SUB,
    FG_TEXT,
    GRID_COL,
    GRID_SHAPE,
    OUT_DIR,
    SPINE_COL,
    center_norm_2d,
    run_stratified_flat,
    style_ax,
)
from scripts.plot_post_bge_tilt import subtract_linear_plane
from telescope_sim.analysis.attribution import classify_hits
from telescope_sim.instruments.quattro200p import Quattro200PConfig, build_quattro200p
from telescope_sim.sources.illumination import capture_focal_plane


@dataclass
class HoodLipStrayResult:
    label: str
    phi_center_deg: float
    u_edges: np.ndarray
    v_edges: np.ndarray
    stray_2d: np.ndarray        # Weighted stray-light flux per bin (GRID_SHAPE)
    stray_var_2d: np.ndarray    # Monte Carlo variance per bin
    n_emitted: int
    n_detected: int
    total_flux: float
    eff_rate_full_hemisphere: float
    mean_u_mm: float
    mean_v_mm: float
    comp_flux: Dict[str, float]


def run_hood_lip_stray(
    cfg: Quattro200PConfig,
    label: str,
    phi_center_deg: float,
    street_angle_deg: float = 72.0,
    n_photons: int = 200_000_000,
    batch_size: int = 20_000_000,
    seed_base: int = 40000,
) -> HoodLipStrayResult:
    """Simulate a distant street light clipping the front inner lip of the 12" lens hood.

    Geometry:
      A collimated beam at off-axis angle ``street_angle_deg`` (default 72 deg from +z)
      grazes the opposite front rim and illuminates a crescent on the inner hood wall
      centered at azimuth ``phi_center_deg``:
        - azimuth ``phi`` in ``[phi0 - pi/2, phi0 + pi/2]``
        - depth from front lip ``dz in [0, 2 * R_hood * cos(phi - phi0) / tan(theta_s)]``
        - local wall irradiance proportional to ``cos(phi - phi0)``
      The crescent scatters diffusely (Lambertian inward) and is importance-sampled
      onto the OTA tube entrance disk (``z = tube_z_max``, ``r <= r_hood_in``) with the
      exact Lambertian solid-angle Jacobian and Chroma weighted transport.
    """
    t0 = time.perf_counter()
    train = build_quattro200p(cfg, build_bvh=True)
    masks = train.solid_nominal_masks()

    w_u = cfg.detector_width_u
    h_v = cfg.detector_height_v
    u_edges = np.linspace(-0.5 * w_u, 0.5 * w_u, GRID_SHAPE[1] + 1)
    v_edges = np.linspace(-0.5 * h_v, 0.5 * h_v, GRID_SHAPE[0] + 1)

    stray_2d = np.zeros(GRID_SHAPE, dtype=np.float64)
    stray_var_2d = np.zeros(GRID_SHAPE, dtype=np.float64)
    comp_flux: Dict[str, float] = {}
    total_hits = 0
    total_flux = 0.0
    sum_wu = 0.0
    sum_wv = 0.0

    r_in = float(0.5 * cfg.tube_outer_diameter - 0.1)  # 118.9 mm
    z_max = float(cfg.lens_hood_z_max - 0.1)           # 998.7 mm
    z_q = float(cfg.tube_z_max)                        # 690.0 mm
    A_disk = np.pi * (r_in ** 2)
    tan_s = float(np.tan(np.deg2rad(street_angle_deg)))
    phi0 = float(np.deg2rad(phi_center_deg))
    max_depth = min(cfg.lens_hood_length_mm - 1.0, (2.0 * r_in) / tan_s)

    n_batches = (n_photons + batch_size - 1) // batch_size
    emitted_so_far = 0

    with Simulation(train.detector, seed=seed_base, wavelengths=train.wavelengths) as sim:
        for b in range(n_batches):
            nb = min(batch_size, n_photons - emitted_so_far)
            rng = np.random.default_rng(seed_base + 1000 + b)

            # Sample azimuth dphi in [-pi/2, +pi/2] with pdf p(dphi) = 0.5 * cos(dphi)
            # (matches the cos(dphi) wall irradiance of a collimated street light!)
            # CDF: F(dphi) = 0.5 * (sin(dphi) + 1) -> dphi = arcsin(2*u - 1)
            u_az = rng.uniform(-1.0, 1.0, size=nb).astype(np.float32)
            dphi = np.arcsin(u_az)
            c_dphi = np.cos(dphi)  # >= 0
            phi = np.float32(phi0) + dphi

            # Crescent depth at azimuth phi: dz_max(phi) = min(L_hood, 2*R*cos(dphi)/tan_s)
            # Weight by c_dphi because the area of the illuminated strip at azimuth phi
            # is proportional to dz_max(phi) ~ cos(dphi) (normalized so mean(w_area) = 1).
            dz_lim = np.minimum(np.float32(max_depth), np.float32(2.0 * r_in / tan_s) * c_dphi)
            z = np.float32(z_max) - rng.uniform(0.0, 1.0, size=nb).astype(np.float32) * dz_lim
            # Mean of cos(dphi) when p(dphi) = 0.5*cos(dphi) is pi/4
            w_area = c_dphi / np.float32(np.pi / 4.0)

            c_phi = np.cos(phi)
            s_phi = np.sin(phi)
            px = np.float32(r_in) * c_phi
            py = np.float32(r_in) * s_phi
            pos = np.column_stack([px, py, z]).astype(np.float32)

            # Target disk at z = tube_z_max (690 mm), radius = r_in
            rq = np.float32(r_in) * np.sqrt(rng.uniform(0.0, 1.0, size=nb).astype(np.float32))
            pq = rng.uniform(0.0, 2.0 * np.pi, size=nb).astype(np.float32)
            qx = rq * np.cos(pq)
            qy = rq * np.sin(pq)

            rx = qx - px
            ry = qy - py
            rz = np.float32(z_q) - z
            d2 = rx * rx + ry * ry + rz * rz
            inv_d = 1.0 / np.sqrt(d2)
            dx, dy, dz = rx * inv_d, ry * inv_d, rz * inv_d
            dirs = np.column_stack([dx, dy, dz]).astype(np.float32)

            # Exact Lambertian solid-angle Jacobian onto OTA entrance disk
            cos_n = np.maximum(np.float32(0.0), -(dx * c_phi + dy * s_phi))
            cos_q = np.abs(dz)
            w_is = w_area * (cos_n / np.float32(np.pi)) * (cos_q * np.float32(A_disk) / d2)

            pol = np.column_stack([-dy, dx, np.zeros_like(dx)]).astype(np.float32)
            pol /= np.maximum(np.linalg.norm(pol, axis=1, keepdims=True), np.float32(1e-6))
            wls = rng.uniform(390.0, 710.0, size=nb).astype(np.float32)

            gpu_ph = GPUPhotons(Photons(pos, dirs, pol, wls, weights=w_is.astype(np.float32)))
            hits = capture_focal_plane(
                sim,
                gpu_ph,
                cfg,
                record_attribution=True,
                solid_nominal_masks=masks,
                max_steps=40,
                use_weights=True,
            )
            emitted_so_far += nb

            if hits.n_detected > 0:
                w = hits.weights.astype(np.float64)
                # Histogram2d expects (v, u) for (row, col)
                h2d, _, _ = np.histogram2d(hits.v_mm, hits.u_mm, bins=[v_edges, u_edges], weights=w)
                h2d_sq, _, _ = np.histogram2d(hits.v_mm, hits.u_mm, bins=[v_edges, u_edges], weights=w * w)
                stray_2d += h2d
                stray_var_2d += h2d_sq
                total_hits += hits.n_detected
                total_flux += float(np.sum(w))
                sum_wu += float(np.sum(w * hits.u_mm))
                sum_wv += float(np.sum(w * hits.v_mm))

                # Weighted component attribution
                rep = classify_hits(hits, train)
                for cc in rep.by_component:
                    comp_flux[cc.name] = comp_flux.get(cc.name, 0.0) + float(cc.weighted_flux)

    # Normalize to flux per emitted photon
    stray_2d /= float(n_photons)
    stray_var_2d /= float(n_photons) ** 2
    eff_rate = total_flux / float(n_photons)
    mean_u = sum_wu / max(total_flux, 1e-30)
    mean_v = sum_wv / max(total_flux, 1e-30)
    dt = time.perf_counter() - t0
    print(
        f"  [{label}] {n_photons/1e6:.0f}M photons in {dt:.1f}s -> "
        f"{total_hits:,} hits | rate={eff_rate:.3e} | centroid=({mean_u:+.2f}, {mean_v:+.2f}) mm"
    )
    return HoodLipStrayResult(
        label=label,
        phi_center_deg=phi_center_deg,
        u_edges=u_edges,
        v_edges=v_edges,
        stray_2d=stray_2d,
        stray_var_2d=stray_var_2d,
        n_emitted=n_photons,
        n_detected=total_hits,
        total_flux=total_flux,
        eff_rate_full_hemisphere=eff_rate,
        mean_u_mm=mean_u,
        mean_v_mm=mean_v,
        comp_flux=comp_flux,
    )


def azimuthal_mode_rms(arr_2d: np.ndarray, u_c: np.ndarray, v_c: np.ndarray, r_max: float = 7.5) -> Tuple[float, float, float]:
    """Decompose 2D residual inside r <= r_max into m=0 (radial), m=1 (dipole), m=2 (quadrupole) RMS."""
    uu, vv = np.meshgrid(u_c, v_c)
    rr = np.hypot(uu, vv)
    th = np.arctan2(vv, uu)
    r_edges = np.linspace(0.0, r_max, 16)
    m0_map = np.zeros_like(arr_2d)
    m1_map = np.zeros_like(arr_2d)
    m2_map = np.zeros_like(arr_2d)
    mask_all = rr <= r_max
    for i in range(len(r_edges) - 1):
        m = (rr >= r_edges[i]) & (rr < r_edges[i + 1])
        if np.sum(m) < 8:
            continue
        vals = arr_2d[m]
        ang = th[m]
        a0 = float(np.mean(vals))
        c1 = 2.0 * float(np.mean(vals * np.cos(ang)))
        s1 = 2.0 * float(np.mean(vals * np.sin(ang)))
        c2 = 2.0 * float(np.mean(vals * np.cos(2.0 * ang)))
        s2 = 2.0 * float(np.mean(vals * np.sin(2.0 * ang)))
        m0_map[m] = a0
        m1_map[m] = c1 * np.cos(ang) + s1 * np.sin(ang)
        m2_map[m] = c2 * np.cos(2.0 * ang) + s2 * np.sin(2.0 * ang)
    rms0 = float(np.sqrt(np.mean(m0_map[mask_all] ** 2)))
    rms1 = float(np.sqrt(np.mean(m1_map[mask_all] ** 2)))
    rms2 = float(np.sqrt(np.mean(m2_map[mask_all] ** 2)))
    return rms0, rms1, rms2


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Baseline: collimated 0.50 deg unsquared focuser (exact same as analyze_collimated_focuser_tilt.py)
    cfg_base = make_collimated_unsquared_cfg(static_tilt_deg=0.50)
    cfg_grav = make_collimated_unsquared_cfg(static_tilt_deg=0.50, extra_grav_u_deg=0.25)

    print("=== [1/5] Baseline 0.50 deg Unsquared-Focuser Flat Field (160M) ===")
    res_base = run_stratified_flat(cfg_base, "0.50° Unsquared Baseline", [(0.0, 1.55, 160_000_000)], seed_base=32000)

    print("\n=== [2/5] Reference: +0.25 deg Parallel Gravity Sag on Same Baseline (120M) ===")
    res_grav = run_stratified_flat(cfg_grav, "Baseline + 0.25° u-Sag", [(0.0, 1.55, 120_000_000)], seed_base=34000)

    print("\n=== [3/5] Street-Light-Clipped +x Hood Lip (Focuser Side, 200M) ===")
    stray_px = run_hood_lip_stray(cfg_base, "+x Lip (Focuser Side)", phi_center_deg=0.0, n_photons=200_000_000, seed_base=41000)

    print("\n=== [4/5] Street-Light-Clipped -x Hood Lip (Opposite Focuser, 200M) ===")
    stray_nx = run_hood_lip_stray(cfg_base, "-x Lip (Opposite Focuser)", phi_center_deg=180.0, n_photons=200_000_000, seed_base=42000)

    print("\n=== [5/5] Street-Light-Clipped +y Hood Lip (Perpendicular, 200M) ===")
    stray_py = run_hood_lip_stray(cfg_base, "+y Lip (Perpendicular)", phi_center_deg=90.0, n_photons=200_000_000, seed_base=43000)

    u_c = 0.5 * (res_base.u_edges[:-1] + res_base.u_edges[1:])
    v_c = 0.5 * (res_base.v_edges[:-1] + res_base.v_edges[1:])
    uu, vv = np.meshgrid(u_c, v_c)
    extent = [res_base.u_edges[0], res_base.u_edges[-1], res_base.v_edges[0], res_base.v_edges[-1]]

    # Baseline core center (for reference circle)
    c_base = center_norm_2d(res_base.direct_2d, res_base.u_edges, res_base.v_edges, r_norm=1.5)
    base_sm = gaussian_filter(100.0 * res_base.direct_2d / c_base, 1.0)
    core_mask = base_sm >= 95.0
    u_cent = float(np.mean(uu[core_mask]))
    v_cent = float(np.mean(vv[core_mask]))

    # =========================================================================
    # FIGURE 10: Raw Stray-Light Images from Asymmetrically Illuminated Hood Lip
    # =========================================================================
    stray_cases = [stray_px, stray_nx, stray_py]
    fig10, axes10 = plt.subplots(2, 3, figsize=(16.5, 9.6), gridspec_kw={"height_ratios": [1.15, 0.95]})
    fig10.patch.set_facecolor(BG_FIG)

    for col, sres in enumerate(stray_cases):
        # Normalize stray image to mean = 1.0
        s_norm = sres.stray_2d / max(float(np.mean(sres.stray_2d)), 1e-30)
        s_sm = gaussian_filter(s_norm, 1.2)

        ax0 = axes10[0, col]
        style_ax(ax0)
        vmax = float(np.percentile(s_sm, 99.5))
        im = ax0.imshow(s_sm, origin="lower", extent=extent, cmap="inferno", vmin=0.0, vmax=vmax, aspect="equal")
        ax0.contour(u_c, v_c, s_sm, levels=np.linspace(0.4, vmax * 0.9, 5), colors="white", linewidths=0.75, alpha=0.65)
        ax0.plot(sres.mean_u_mm, sres.mean_v_mm, "x", color="#38bdf8", ms=8, mew=2.0,
                 label=f"Centroid ({sres.mean_u_mm:+.1f}, {sres.mean_v_mm:+.1f}) mm")
        ax0.plot(0, 0, "+", color="#94a3b8", ms=8, mew=1.3)
        cb = fig10.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)
        cb.set_label("Relative Stray Flux (mean = 1.0)", color=FG_TEXT, fontsize=7.8)
        cb.ax.tick_params(colors=FG_SUB, labelsize=7.5)
        ax0.set_title(
            f"{sres.label}\n({sres.n_detected:,} hits, rate={sres.eff_rate_full_hemisphere:.2e})",
            fontsize=9.8,
        )
        ax0.set_xlabel("Sensor u (mm)", fontsize=8.2)
        ax0.set_ylabel("Sensor v (mm)" if col == 0 else "", fontsize=8.2)
        ax0.legend(loc="lower left", fontsize=7.5, facecolor=BG_FIG, edgecolor=SPINE_COL, labelcolor=FG_TEXT)

    # Bottom-left & Bottom-middle: 1D cuts along u and v for all 3 lips
    ax_u = axes10[1, 0]
    style_ax(ax_u)
    v_strip = np.abs(v_c) <= 2.0
    u_strip = np.abs(u_c) <= 2.0
    colors_c = ["#f59e0b", "#38bdf8", "#10b981"]
    for sres, col_c in zip(stray_cases, colors_c):
        s_norm = sres.stray_2d / max(float(np.mean(sres.stray_2d)), 1e-30)
        prof_u = gaussian_filter(np.mean(s_norm[v_strip, :], axis=0), 1.0)
        ax_u.plot(u_c, prof_u, lw=2.0, color=col_c, label=sres.label)
    ax_u.axhline(1.0, color="#64748b", ls=":", lw=1.0)
    ax_u.set_xlim(-11.75, 11.75)
    ax_u.set_xlabel("Sensor u (mm)")
    ax_u.set_ylabel("Normalized Stray Flux (mean = 1)")
    ax_u.set_title("Horizontal Cut (|v| < 2 mm)")
    ax_u.grid(True, color=GRID_COL, lw=0.7)
    ax_u.legend(loc="upper center", fontsize=7.8, facecolor=BG_FIG, edgecolor=SPINE_COL, labelcolor=FG_TEXT)

    ax_v = axes10[1, 1]
    style_ax(ax_v)
    for sres, col_c in zip(stray_cases, colors_c):
        s_norm = sres.stray_2d / max(float(np.mean(sres.stray_2d)), 1e-30)
        prof_v = gaussian_filter(np.mean(s_norm[:, u_strip], axis=1), 1.0)
        ax_v.plot(v_c, prof_v, lw=2.0, color=col_c, label=sres.label)
    ax_v.axhline(1.0, color="#64748b", ls=":", lw=1.0)
    ax_v.set_xlim(-7.85, 7.85)
    ax_v.set_xlabel("Sensor v (mm)")
    ax_v.set_ylabel("Normalized Stray Flux (mean = 1)")
    ax_v.set_title("Vertical Cut (|u| < 2 mm)")
    ax_v.grid(True, color=GRID_COL, lw=0.7)
    ax_v.legend(loc="upper right", fontsize=7.8, facecolor=BG_FIG, edgecolor=SPINE_COL, labelcolor=FG_TEXT)

    # Bottom-right: Top physical scatter surfaces (last stray solid) for +x lip
    ax_bar = axes10[1, 2]
    style_ax(ax_bar)
    tot_px = max(sum(stray_px.comp_flux.values()), 1e-30)
    top_comps = sorted(stray_px.comp_flux.items(), key=lambda kv: -kv[1])[:9]
    names = [k for k, _ in top_comps][::-1]
    pcts = [100.0 * v / tot_px for _, v in top_comps][::-1]
    y_pos = np.arange(len(names))
    ax_bar.barh(y_pos, pcts, color="#f59e0b", alpha=0.88, edgecolor="#fde68a", lw=0.6)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(names, fontsize=7.8)
    ax_bar.set_xlabel("Share of Detected Stray Flux (%)")
    ax_bar.set_title("Last-Bounce Origin Surfaces (+x Hood Lip)")
    ax_bar.grid(True, axis="x", color=GRID_COL, lw=0.7)

    fig10.suptitle(
        "Raw Sensor Image from Street-Light-Clipped 12\" Lens Hood Front Lip (0.50° Unsquared Baseline)",
        fontsize=12.4, fontweight="bold", color=FG_TEXT,
    )
    fig10.tight_layout(rect=[0, 0, 1, 0.95])
    out_10 = OUT_DIR / "10_hood_lip_stray_light_raw.png"
    fig10.savefig(out_10, dpi=170, facecolor=BG_FIG)
    plt.close(fig10)

    # =========================================================================
    # FIGURE 11: Flat-Field Calibrated Stray Light vs. Gravitational Sag
    # =========================================================================
    # Flat field F(u, v) = baseline direct flat normalized to mean = 1.0
    F_base = res_base.direct_2d / float(np.mean(res_base.direct_2d))

    # Gravity sag reference: Test / Baseline (mean = 1.0)
    grav_ratio = res_grav.direct_2d / np.maximum(res_base.direct_2d, 1e-30)
    grav_ratio /= float(np.mean(grav_ratio))
    grav_raw_pct = (grav_ratio - 1.0) * 100.0
    grav_bge_pct, grav_plane, grav_coef = subtract_linear_plane(grav_raw_pct, u_c, v_c)
    grav_slope_mag = float(np.hypot(grav_coef[1], grav_coef[2]))

    print(f"\n=== Flat-Field Calibration & Post-Linear-BGE Comparison ===")
    print(f"Reference +0.25° u-Gravity Sag: linear slope = ({grav_coef[1]:+.3f} u, {grav_coef[2]:+.3f} v) %/mm (|grad|={grav_slope_mag:.3f} %/mm)")

    # For a direct apple-to-apple visual comparison, we scale each stray-light frame's
    # additive amplitude alpha so its mean stray-light level is 3% of the sky background
    # (which produces a ~2.5-4% raw gradient comparable to 0.15-0.25 deg gravity sag!).
    # Note: post-BGE shape is strictly linear in alpha.
    ALPHA_MEAN_STRAY = 0.03  # 3% mean additive stray light relative to mean sky

    panels = []
    for sres, axis_tag in [(stray_px, "u"), (stray_nx, "u"), (stray_py, "v")]:
        L_norm = sres.stray_2d / max(float(np.mean(sres.stray_2d)), 1e-30)
        # Light frame = uniform sky imaged through baseline OTA + additive stray light
        # Calibrated = (F_base + alpha * L_norm) / F_base = 1 + alpha * (L_norm / F_base)
        cal_ratio = (F_base + ALPHA_MEAN_STRAY * L_norm) / np.maximum(F_base, 1e-30)
        cal_ratio /= float(np.mean(cal_ratio))
        raw_pct = (cal_ratio - 1.0) * 100.0
        bge_pct, pln_pct, coef = subtract_linear_plane(raw_pct, u_c, v_c)
        panels.append((
            f"{sres.label}\n(3% mean stray / flat)",
            raw_pct, bge_pct, pln_pct, coef, axis_tag,
        ))

    panels.append((
        "Reference: +0.25° u-Sag\n(Gravity Tilt / Flat)",
        grav_raw_pct, grav_bge_pct, grav_plane, grav_coef, "u",
    ))

    fig11, axes11 = plt.subplots(3, 4, figsize=(18.5, 11.4), gridspec_kw={"height_ratios": [1.0, 1.0, 0.9]})
    fig11.patch.set_facecolor(BG_FIG)

    inner = np.hypot(uu, vv) <= 9.5
    grav_bge_sm = gaussian_filter(grav_bge_pct, 1.1)

    for col, (title, raw_pct, bge_pct, pln_pct, coef, axis_tag) in enumerate(panels):
        raw_sm = gaussian_filter(raw_pct, 1.1)
        bge_sm = gaussian_filter(bge_pct, 1.1)

        bge_pv = float(np.percentile(bge_sm[inner], 99.0) - np.percentile(bge_sm[inner], 1.0))
        bge_full_pv = float(np.percentile(bge_sm, 99.5) - np.percentile(bge_sm, 0.5))
        rms0, rms1, rms2 = azimuthal_mode_rms(bge_sm, u_c, v_c, r_max=7.5)
        corr_grav = float(np.corrcoef(bge_sm[inner].ravel(), grav_bge_sm[inner].ravel())[0, 1])
        print(
            f"  {title.splitlines()[0]:28s}: slope=({coef[1]:+.3f} u, {coef[2]:+.3f} v) %/mm | "
            f"post-BGE P-V(r<9.5)={bge_pv:.2f}% (full={bge_full_pv:.2f}%) | "
            f"modes(m0={rms0:.3f}, m1={rms1:.3f}, m2={rms2:.3f})% | corr_vs_grav={corr_grav:+.2f}"
        )

        # Row 0: Raw calibrated residual
        ax0 = axes11[0, col]
        style_ax(ax0)
        vlim_r = max(1.0, float(np.ceil(np.percentile(np.abs(raw_sm), 99.0) * 2.0) / 2.0))
        im0 = ax0.imshow(raw_sm, origin="lower", extent=extent, cmap="RdBu_r", vmin=-vlim_r, vmax=vlim_r, aspect="equal")
        ax0.contour(u_c, v_c, raw_sm, levels=[0.0], colors="#0f172a", linewidths=0.9, linestyles="--", alpha=0.8)
        cb0 = fig11.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)
        cb0.set_label("Calibrated - 1 (%)", color=FG_TEXT, fontsize=7.5)
        cb0.ax.tick_params(colors=FG_SUB, labelsize=7.5)
        ax0.set_title(title, fontsize=9.5)
        ax0.set_xlabel("Sensor u (mm)", fontsize=8)
        ax0.set_ylabel("Flat-Calibrated Raw\nSensor v (mm)" if col == 0 else "Sensor v (mm)", fontsize=8.2)

        # Row 1: Post-Linear-BGE grayscale astro-stretch
        ax1 = axes11[1, col]
        style_ax(ax1)
        vlim_b = max(0.6, float(np.ceil(np.percentile(np.abs(bge_sm), 99.2) * 4.0) / 4.0))
        im1 = ax1.imshow(bge_sm, origin="lower", extent=extent, cmap="gray", vmin=-vlim_b, vmax=vlim_b, aspect="equal")
        ax1.add_patch(Circle((0, 0), 4.8, fill=False, ec="#38bdf8", lw=1.0, ls=":", alpha=0.75))
        ax1.add_patch(Circle((u_cent, v_cent), 4.8, fill=False, ec="#f59e0b", lw=1.0, ls="--", alpha=0.75))
        cb1 = fig11.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
        cb1.set_label("Post-BGE Residual (%)", color=FG_TEXT, fontsize=7.5)
        cb1.ax.tick_params(colors=FG_SUB, labelsize=7.5)
        ax1.set_title(f"Post-Linear-BGE (P-V: {bge_full_pv:.2f}% | m0={rms0:.2f}%, m1={rms1:.2f}%)", fontsize=8.6)
        ax1.set_xlabel("Sensor u (mm)", fontsize=8)
        ax1.set_ylabel("Post-Linear-BGE\nSensor v (mm)" if col == 0 else "Sensor v (mm)", fontsize=8.2)
        if col == 0:
            ax1.text(
                0.03, 0.04, "Cyan: r=4.8 mm @ sensor center\nOrange: r=4.8 mm @ baseline core",
                transform=ax1.transAxes, va="bottom", ha="left", fontsize=6.8, color="#f8fafc",
                bbox=dict(boxstyle="round,pad=0.2", fc="#0f172a", ec="#475569", alpha=0.88),
            )

        # Row 2: 1D cut along primary axis
        ax2 = axes11[2, col]
        style_ax(ax2)
        if axis_tag == "u":
            coord = u_c
            sl_raw = gaussian_filter(np.mean(raw_pct[np.abs(v_c) <= 1.5, :], axis=0), 1.0)
            sl_pln = np.mean(pln_pct[np.abs(v_c) <= 1.5, :], axis=0)
            sl_bge = gaussian_filter(np.mean(bge_pct[np.abs(v_c) <= 1.5, :], axis=0), 1.0)
            xlabel = "Sensor u (mm)"
            lim = 11.75
        else:
            coord = v_c
            sl_raw = gaussian_filter(np.mean(raw_pct[:, np.abs(u_c) <= 1.5], axis=1), 1.0)
            sl_pln = np.mean(pln_pct[:, np.abs(u_c) <= 1.5], axis=1)
            sl_bge = gaussian_filter(np.mean(bge_pct[:, np.abs(u_c) <= 1.5], axis=1), 1.0)
            xlabel = "Sensor v (mm)"
            lim = 7.85
        ax2.axhline(0.0, color="#64748b", ls=":", lw=0.9)
        ax2.axvline(-4.8, color="#38bdf8", ls=":", lw=0.9, alpha=0.7)
        ax2.axvline(+4.8, color="#38bdf8", ls=":", lw=0.9, alpha=0.7)
        ax2.plot(coord, sl_raw, color="#f59e0b", lw=1.7, alpha=0.85, label="Raw calibrated")
        ax2.plot(coord, sl_pln, "--", color="#94a3b8", lw=1.3, label="Linear BGE plane")
        ax2.plot(coord, sl_bge, color="#f8fafc", lw=2.2, label="Post-BGE residual")
        ax2.set_xlim(-lim, lim)
        ax2.set_xlabel(xlabel, fontsize=8)
        ax2.set_ylabel("Residual (%)" if col == 0 else "", fontsize=8.2)
        ax2.set_title(f"1D Cut along {axis_tag}-Axis", fontsize=9.0)
        ax2.grid(True, color=GRID_COL, lw=0.7)
        if col == 0:
            ax2.legend(loc="upper left", fontsize=7.3, facecolor=BG_FIG, edgecolor=SPINE_COL, labelcolor=FG_TEXT)

    fig11.suptitle(
        "Asymmetric Hood-Lip Stray Light Calibrated by Flat Field vs. Gravitational Sag (0.50° Unsquared Baseline)",
        fontsize=12.4, fontweight="bold", color=FG_TEXT,
    )
    fig11.tight_layout(rect=[0, 0, 1, 0.96])
    out_11 = OUT_DIR / "11_hood_lip_flat_calibrated_vs_gravity.png"
    fig11.savefig(out_11, dpi=170, facecolor=BG_FIG)
    plt.close(fig11)

    print(f"\nSaved {out_10} and {out_11} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
