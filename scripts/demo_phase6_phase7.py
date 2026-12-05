#!/usr/bin/env python
"""Phase 6 & 7 Showcase: Full Quattro 200P Imaging Train.

Demonstrates:
  1. Complete mechanical & optical assembly: Quattro 200P + 12" flocked lens hood +
     4-element GPU coma corrector + 17.5 mm flocked M48 spacer + ZWO 7x2" EFW
     (Antlia LRGB Dark & 4.5 nm EDGE SHO) + ZWO ASI2600MM Pro + Ogma Z'Tilter.
  2. Antlia LRGB Dark & 4.5 nm EDGE SHO spectral transmission curves + IMX571 QE +
     f/4 cone angle-of-incidence blue-shift.
  3. Native 3.76 um IMX571 star ROI + weighted (use_weights=True) optical ghost
     attribution (sensor-to-window, filter, and coma-corrector reflections).
  4. 12" flocked lens hood wide-angle (15-45 deg) stray-light & direct-sky-leak
     suppression comparison.

Outputs saved to ``outputs/phase6_phase7_showcase/``.
"""

from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from chroma.sim import Simulation

from telescope_sim.analysis.attribution import classify_hits
from telescope_sim.analysis.imaging import (
    bin_attribution_to_sensor,
    bin_hits_to_roi,
    stretch_image,
)
from telescope_sim.analysis.visualize import (
    export_web_viewer_html,
    plot_ota_cutaway,
    trace_fan_rays,
)
from telescope_sim.instruments.filter_wheel import ANTLIA_FILTER_SET
from telescope_sim.instruments.quattro200p import Quattro200PConfig, build_quattro200p
from telescope_sim.optics.surfaces import silicon_sensor
from telescope_sim.sources.illumination import capture_focal_plane, flat_field, single_star


OUT_DIR = Path("outputs/phase6_phase7_showcase")


def plot_antlia_curves(out_path: Path) -> None:
    wls = np.arange(350.0, 750.5, 0.25, dtype=np.float64)
    qe_surf = silicon_sensor(wls.astype(np.float32))
    qe_vals = qe_surf.detect[:, 1] if qe_surf.detect.ndim == 2 else qe_surf.detect

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0b1120")
        ax.tick_params(colors="#cbd5e1")
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(True, color="#1e293b", lw=0.6)

    colors = {
        "L": "#e2e8f0",
        "B": "#3b82f6",
        "G": "#22c55e",
        "R": "#ef4444",
        "OIII": "#06b6d4",
        "Ha": "#f43f5e",
        "SII": "#f97316",
    }
    for key in ("L", "B", "G", "R", "OIII", "Ha", "SII"):
        spec = ANTLIA_FILTER_SET[key]
        t = spec.transmission(wls, aoi_deg=0.0)
        ls = "--" if key == "L" else "-"
        lw = 1.6 if not spec.is_narrowband else 2.0
        ax1.plot(wls, 100.0 * t, color=colors[key], ls=ls, lw=lw, label=spec.label)

    ax1.plot(wls, 100.0 * qe_vals, color="#facc15", ls=":", lw=1.8, label="IMX571 Mono QE (~91% peak)")
    ax1.set_xlim(360, 740)
    ax1.set_ylim(0, 104)
    ax1.set_xlabel("Wavelength (nm)")
    ax1.set_ylabel("Transmission / QE (%)")
    ax1.set_title("Antlia LRGB Dark & 4.5 nm EDGE SHO + IMX571 QE")
    ax1.legend(loc="lower center", ncol=2, fontsize=7.8, facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")

    # Zoomed f/4 AOI blue-shift on 4.5 nm EDGE H-alpha
    w_ha = np.arange(649.0, 663.0, 0.05)
    ha_spec = ANTLIA_FILTER_SET["Ha"]
    for deg, col, lbl in (
        (0.0, "#f43f5e", "0.0° (normal)"),
        (4.0, "#fb923c", "4.0° (mid-zone)"),
        (7.125, "#38bdf8", "7.1° (f/4 marginal)"),
        (12.0, "#a78bfa", "12.0° (f/2.4 ref)"),
    ):
        ax2.plot(w_ha, 100.0 * ha_spec.transmission(w_ha, aoi_deg=deg), color=col, lw=1.8, label=lbl)
    ax2.axvline(656.28, color="#e2e8f0", ls="--", lw=1.0, alpha=0.8, label="Hα 656.28 nm")
    ax2.set_xlim(649.5, 662.5)
    ax2.set_ylim(0, 100)
    ax2.set_xlabel("Wavelength (nm)")
    ax2.set_ylabel("Transmission (%)")
    ax2.set_title("Antlia 4.5 nm EDGE Hα — f/4 Cone AOI Blue-Shift")
    ax2.legend(loc="upper left", fontsize=8.2, facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Phase 6 & 7 Showcase: Full Quattro 200P Imaging Train ===")

    # 1. Full imaging train cutaway + interactive 3D HTML viewer
    cfg_L = Quattro200PConfig.with_imaging_train(active_filter="L")
    train_L = build_quattro200p(cfg_L, build_bvh=True)
    print(train_L.summary())

    rays = trace_fan_rays(train_L, cfg_L, field_angles_deg=((0.0, 0.0), (0.65, 0.0)), n_rays_per_angle=11)
    cutaway_path = plot_ota_cutaway(
        train_L,
        cfg_L,
        OUT_DIR / "01_full_imaging_train_cutaway.png",
        ray_groups=rays,
        title="Quattro 200P + 12\" Flocked Hood + 4-El CC + ZWO 7x2\" EFW + ASI2600MM (Ogma Z'Tilter)",
    )
    html_path = export_web_viewer_html(
        train_L,
        OUT_DIR / "01_full_imaging_train_3d.html",
        ray_groups=rays,
        title="Quattro 200P Full Imaging Train — Interactive 3D Viewer",
    )
    print(f"Saved cutaway -> {cutaway_path}")
    print(f"Saved 3D HTML -> {html_path}")

    # 2. Antlia LRGB Dark & 4.5 nm EDGE SHO curves
    curves_path = OUT_DIR / "02_antlia_filter_curves.png"
    plot_antlia_curves(curves_path)
    print(f"Saved filter curves -> {curves_path}")

    # 3. Weighted bright-star optical ghost map & native 3.76 um ROI on ASI2600MM
    with Simulation(train_L.detector, seed=6701, wavelengths=train_L.wavelengths) as sim:
        ph = single_star(500_000, cfg_L, theta_x_deg=0.0, theta_y_deg=0.0, wavelength=550.0, seed=6701)
        hits = capture_focal_plane(
            sim, ph, cfg_L,
            record_attribution=True,
            solid_nominal_masks=train_L.solid_nominal_masks(),
            use_weights=True,
        )
    rep = classify_hits(hits, train_L, use_weights=True)
    print(rep.summary())

    roi = bin_hits_to_roi(hits, center_uv_mm=(0.0, 0.0), roi_pixels=96, pixel_size_um=3.76, use_weights=True)
    maps = bin_attribution_to_sensor(rep, camera=cfg_L.camera, binning=16, use_weights=True)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#0b1120")
        ax.tick_params(colors="#cbd5e1")
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")

    axes[0].imshow(
        stretch_image(roi.data, mode="asinh", asinh_a=0.01),
        origin="lower", extent=[e * 1e3 for e in roi.extent_mm], cmap="inferno",
    )
    axes[0].set_title("Native 3.76 µm IMX571 Star ROI (96×96 px)")
    axes[0].set_xlabel("u (µm)")
    axes[0].set_ylabel("v (µm)")

    axes[1].imshow(
        stretch_image(maps["ghost"].data, mode="log", log_a=2000.0),
        origin="lower", extent=maps["ghost"].extent_mm, cmap="magma",
    )
    axes[1].set_title(f"Optical Ghost Halo (16× bin, {100.0*rep.ghost_fraction:.3f}% flux)")
    axes[1].set_xlabel("u (mm)")
    axes[1].set_ylabel("v (mm)")

    top = rep.by_component[:8]
    if top:
        names = [c.name for c in top][::-1]
        vals = [100.0 * c.fraction_of_total for c in top][::-1]
        axes[2].barh(names, vals, color="#38bdf8")
    axes[2].set_xlabel("% of Total Detected Flux")
    axes[2].set_title("Top Indirect / Ghost Contributors")
    axes[2].grid(True, axis="x", color="#1e293b", lw=0.6)

    fig.tight_layout()
    ghost_path = OUT_DIR / "03_asi2600mm_ghost_and_roi.png"
    fig.savefig(ghost_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved ghost & ROI -> {ghost_path}")

    # 4. 12" Flocked Lens Hood stray-light rejection comparison (15-45 deg annular flat)
    stray_results = {}
    for label, hood_on in (("No Lens Hood", False), ("12\" Flocked Lens Hood", True)):
        cfg_h = Quattro200PConfig.with_imaging_train(active_filter="L", include_lens_hood=hood_on)
        tr_h = build_quattro200p(cfg_h, build_bvh=True)
        with Simulation(tr_h.detector, seed=6702, wavelengths=tr_h.wavelengths) as sim_h:
            ph_h = flat_field(
                400_000, cfg_h, min_half_angle_deg=15.0, max_half_angle_deg=45.0,
                wavelength=550.0, seed=6702,
            )
            hits_h = capture_focal_plane(
                sim_h, ph_h, cfg_h,
                record_attribution=True,
                solid_nominal_masks=tr_h.solid_nominal_masks(),
                use_weights=True,
            )
        rep_h = classify_hits(hits_h, tr_h, use_weights=True)
        maps_h = bin_attribution_to_sensor(rep_h, camera=cfg_h.camera, binning=24, use_weights=True)
        stray_results[label] = (rep_h, maps_h["total"])
        print(f"Stray test [{label}]: total_flux={rep_h.total_flux:.3f} ({hits_h.n_detected} hits)")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    fig.patch.set_facecolor("#0f172a")
    vmax = max(float(np.max(img.data)) for _, img in stray_results.values())
    for ax, (label, (rep_h, img_h)) in zip(axes, stray_results.items()):
        ax.set_facecolor("#0b1120")
        ax.tick_params(colors="#cbd5e1")
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        ax.imshow(
            stretch_image(img_h.data, mode="log", vmin=0.0, vmax=max(vmax, 1e-6), log_a=500.0),
            origin="lower", extent=img_h.extent_mm, cmap="inferno",
        )
        ax.set_title(f"{label}\n15°–45° Stray Flux = {rep_h.total_flux:.2f}")
        ax.set_xlabel("u (mm)")
        ax.set_ylabel("v (mm)")

    fig.suptitle("12\" Flocked Lens Hood — Wide-Angle Stray-Light Rejection", color="#f8fafc", fontsize=13, fontweight="bold")
    fig.tight_layout()
    hood_path = OUT_DIR / "04_lens_hood_stray_rejection.png"
    fig.savefig(hood_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved hood stray comparison -> {hood_path}")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
