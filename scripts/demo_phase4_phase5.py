#!/usr/bin/env python
"""Phase 4 & 5 showcase: Stray-light attribution, 3D origin mapping, and 4-element coma corrector.

Generates outputs under ``outputs/phase4_phase5_showcase/``:
  1. Cutaway PNG & interactive 3D HTML viewer of Quattro 200P + 4-element coma corrector
  2. Spot diagram comparison across APS-C (bare f/4 Newtonian vs. GPU 4-element corrector)
  3. Phase 4 wide-angle stray-light focal-plane decomposition & contrast map
  4. Phase 4 3D physical stray-light origin map with deterministically replayed 3D ray tracks
  5. Phase 5 coma-corrector optical ghost attribution & replayed multi-bounce ghost tracks
"""

from pathlib import Path
from timeit import default_timer as timer

from chroma.sim import Simulation

from telescope_sim.analysis import (
    classify_hits,
    export_web_viewer_html,
    plot_attribution_decomposition,
    plot_ota_cutaway,
    plot_spot_diagram_grid,
    plot_stray_light_origins_3d,
    replay_focal_plane_roi,
    spot_diagram_sweep,
    trace_fan_rays,
)
from telescope_sim.instruments import (
    ComaCorrectorConfig,
    Quattro200PConfig,
    build_quattro200p,
)
from telescope_sim.sources import capture_focal_plane, flat_field, single_star


def main():
    t0 = timer()
    out_dir = Path("outputs/phase4_phase5_showcase")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cutaway & Interactive 3D Viewer with 4-element Coma Corrector
    print("[1/4] Building Quattro 200P + 4-element GPU coma corrector & tracing rays...")
    cc_real = ComaCorrectorConfig(
        ar_coating="broadband",
        lens_edges="blackened",
        barrel_interior="anodized",
    )
    cfg_cc = Quattro200PConfig.with_coma_corrector(
        cc_real,
        mirror_coating="raq",
        tube_interior="matte_black",
    )
    train_cc = build_quattro200p(cfg_cc, build_bvh=True)
    print(train_cc.summary())

    ray_groups = trace_fan_rays(
        train_cc, cfg_cc, field_angles_deg=[(0.0, 0.0), (0.65, 0.0)], n_rays_per_angle=11
    )
    p_cut = plot_ota_cutaway(
        train_cc, cfg_cc, out_dir / "quattro200p_corrector_cutaway.png", ray_groups=ray_groups
    )
    p_html = export_web_viewer_html(
        train_cc, out_dir / "quattro200p_corrector_3d_viewer.html", ray_groups=ray_groups
    )
    print(f"  Saved {p_cut} and {p_html}")

    # 2. Spot diagram comparison: Bare Newtonian vs. 4-element Coma Corrector
    print("\n[2/4] Comparing APS-C spot diagrams (bare f/4 vs. 4-element coma corrector)...")
    angles = [(0.0, 0.0), (0.25, 0.0), (0.50, 0.0), (0.75, 0.0), (0.95, 0.0)]
    cfg_bare = Quattro200PConfig(
        focuser_travel_mm=15.0,
        mirror_coating="ideal",
        tube_interior="ideal_absorber",
        detector_width_u=32.0,
        detector_height_v=32.0,
    )
    train_bare = build_quattro200p(cfg_bare, build_bvh=True)
    m_bare, h_bare = spot_diagram_sweep(
        train_bare, cfg_bare, angles, nphotons_per_star=40_000, seed=42, direct_only=True
    )

    cfg_cc_spot = Quattro200PConfig.with_coma_corrector(
        ComaCorrectorConfig(ar_coating="ideal", lens_edges="ideal_absorber", barrel_interior="ideal_absorber"),
        mirror_coating="ideal",
        tube_interior="ideal_absorber",
        detector_width_u=32.0,
        detector_height_v=32.0,
    )
    train_cc_spot = build_quattro200p(cfg_cc_spot, build_bvh=True)
    m_cc, h_cc = spot_diagram_sweep(
        train_cc_spot, cfg_cc_spot, angles, nphotons_per_star=40_000, seed=42, direct_only=True
    )

    for mb, mc in zip(m_bare, m_cc):
        print(
            f"  theta={mb.theta_x_deg:4.2f} deg: bare RMS={mb.rms_radius_um:6.2f} um -> "
            f"corrected RMS={mc.rms_radius_um:5.2f} um ({mb.rms_radius_um / max(mc.rms_radius_um, 1e-3):4.1f}x better)"
        )
    p_spot_cc = plot_spot_diagram_grid(
        m_cc,
        h_cc,
        out_dir / "spot_diagrams_corrected.png",
        title="Spot Diagrams vs. Field Angle (Quattro 200P + 4-Element GPU Coma Corrector)",
    )
    print(f"  Saved {p_spot_cc}")

    # 3. Phase 4: Wide-angle stray-light attribution, decomposition & 3D origin mapping
    print("\n[3/4] Running Phase 4 wide-angle stray-light attribution & 3D origin replay...")
    masks = train_cc.solid_nominal_masks()
    with Simulation(train_cc.detector, seed=100, wavelengths=train_cc.wavelengths) as sim:
        p_flat = flat_field(
            2_000_000,
            cfg_cc,
            max_half_angle_deg=18.0,
            min_half_angle_deg=0.0,
            lambertian=True,
            wavelength=550.0,
            seed=101,
        )
        hits_flat = capture_focal_plane(
            sim,
            p_flat,
            cfg_cc,
            record_attribution=True,
            solid_nominal_masks=masks,
            max_steps=45,
            use_weights=True,
        )
        rep_flat = classify_hits(hits_flat, train_cc, use_weights=True)
        print(rep_flat.summary())

        stray_tracks = replay_focal_plane_roi(
            sim,
            p_flat,
            rep_flat,
            kind="mechanical_stray",
            max_tracks=20,
            max_steps=45,
            use_weights=True,
            seed=9,
        )
        p_dec = plot_attribution_decomposition(
            rep_flat,
            out_dir / "stray_light_decomposition.png",
            use_weights=True,
            title="Quattro 200P + Coma Corrector — Wide-Angle Stray-Light Decomposition",
        )
        p_3d = plot_stray_light_origins_3d(
            rep_flat,
            train_cc,
            cfg_cc,
            out_dir / "stray_light_origins_3d.png",
            replay_tracks=stray_tracks,
        )
        print(f"  Saved {p_dec} and {p_3d}")

        # 4. Phase 5: Bright-star optical ghost attribution through the 4-element corrector
        print("\n[4/4] Tracing bright-star optical ghosts through the 4-element corrector...")
        p_star = single_star(
            1_000_000,
            cfg_cc,
            theta_x_deg=0.35,
            theta_y_deg=0.0,
            wavelength=550.0,
            seed=202,
        )
        hits_star = capture_focal_plane(
            sim,
            p_star,
            cfg_cc,
            record_attribution=True,
            solid_nominal_masks=masks,
            max_steps=45,
            use_weights=True,
        )
        rep_star = classify_hits(hits_star, train_cc, use_weights=True)
        print(rep_star.summary())
        ghost_tracks = replay_focal_plane_roi(
            sim,
            p_star,
            rep_star,
            kind="optical_ghost",
            max_tracks=15,
            max_steps=45,
            use_weights=True,
            seed=12,
        )
        p_ghost_dec = plot_attribution_decomposition(
            rep_star,
            out_dir / "corrector_ghost_decomposition.png",
            use_weights=True,
            title="Bright Star (0.35 deg) — 4-Element Corrector BBAR Optical Ghost Attribution",
        )
        p_ghost_3d = plot_stray_light_origins_3d(
            rep_star,
            train_cc,
            cfg_cc,
            out_dir / "corrector_ghost_origins_3d.png",
            replay_tracks=ghost_tracks,
            title="Bright Star — 3D Inter-Lens Optical Ghost Origins & Replayed Tracks",
        )
        print(f"  Saved {p_ghost_dec} and {p_ghost_3d}")

    print(f"\nPhase 4 & 5 showcase finished in {timer() - t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
