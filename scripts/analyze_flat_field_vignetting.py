#!/usr/bin/env python
"""Very high-statistics L-filter flat-field vignetting & mechanical pathology study.

Generates publication-quality diagnostics in ``outputs/flat_field_study/``:
  1. ``01_nominal_l_flat_field.png``:
     Nominal Quattro 200P full imaging train (L filter, 12" flocked hood) illuminated
     by a true 2pi Lambertian flat panel at the front of the lens hood via 3-stratum
     importance sampling. Separates Direct, Indirect (Total), Optical Ghosts, and
     Mechanical Stray Light (2D maps, radial profiles, and component budget).
  2. ``02_nominal_direct_vs_ideal_f4.png``:
     Direct-light relative illumination vs ideal unobscured f/4 (cos^4 theta),
     deviation Delta I(r) in percentage points, radial slope dI/dr, and Bare OTA
     vs Full Imaging Train comparison to expose every clear-aperture vignetting knee.
  3. ``03_pathology_2d_ratios.png``:
     2D normalized ratio maps (Perturbed / Nominal, mean=1.0) for:
       - 0.5 mm lateral shift of the entire imaging train (collimated)
       - 3 arcmin primary mirror tilt
       - +2.0 mm secondary z-offset (re-collimated & refocused)
       - +2.0 mm secondary z-offset (raw / uncompensated)
       - +2.0 mm axial focuser travel shift (pure circular mechanism)
       - Flat-panel Total / Direct-only (indirect stray-light circular mismatch)
  4. ``04_pathology_circular_vs_dipole.png``:
     Azimuthal Fourier decomposition (m=0 circular/radial ring vs m=1 dipole gradient
     vs m=2 quadrupole) for every pathology, showing exactly which mechanical changes
     produce circular artifacts vs one-sided gradients.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from chroma.gpu.sources import flat_field_aperture
from chroma.sim import Simulation

from telescope_sim.analysis.attribution import (
    CLASS_DIRECT,
    CLASS_MECHANICAL_STRAY,
    CLASS_OPTICAL_GHOST,
    classify_hits,
)
from telescope_sim.instruments.quattro200p import Quattro200PConfig, build_quattro200p
from telescope_sim.sources.illumination import capture_focal_plane

OUT_DIR = Path("outputs/flat_field_study")
GRID_SHAPE = (48, 72)  # 48 v-rows x 72 u-cols (~0.326 mm/bin across 23.5 x 15.7 mm APS-C)
RADIAL_BIN_MM = 0.25
BATCH_SIZE = 20_000_000

# Dark slate theme matching existing showcase figures
BG_FIG = "#0f172a"
BG_AX = "#0b1120"
FG_TEXT = "#f8fafc"
FG_SUB = "#cbd5e1"
GRID_COL = "#1e293b"
SPINE_COL = "#334155"


def style_ax(ax):
    ax.set_facecolor(BG_AX)
    ax.tick_params(colors=FG_SUB, labelsize=8.5)
    ax.xaxis.label.set_color(FG_TEXT)
    ax.yaxis.label.set_color(FG_TEXT)
    ax.title.set_color(FG_TEXT)
    for sp in ax.spines.values():
        sp.set_color(SPINE_COL)


@dataclass
class StratifiedFlatResult:
    """High-stats 2D & radial flat-field maps separated by direct / ghost / mechanical."""

    label: str
    u_edges: np.ndarray
    v_edges: np.ndarray
    r_edges: np.ndarray
    # 2D flux maps (shape GRID_SHAPE) in physical Lambertian flux units
    direct_2d: np.ndarray
    ghost_2d: np.ndarray
    mech_2d: np.ndarray
    # 2D variance maps (for exact uncertainty propagation)
    direct_var_2d: np.ndarray
    indirect_var_2d: np.ndarray
    # Fine 1D radial profiles (0.25 mm bins) in physical flux per unit area
    r_mids: np.ndarray
    direct_rad: np.ndarray
    direct_rad_err: np.ndarray
    ghost_rad: np.ndarray
    mech_rad: np.ndarray
    indirect_rad_err: np.ndarray
    # Summary tallies
    direct_flux: float
    ghost_flux: float
    mech_flux: float
    direct_hits: int
    ghost_hits: int
    mech_hits: int
    comp_flux: Dict[str, float]
    ghost_pair_flux: Dict[str, float]
    # Sensor incident angle diagnostics (from core stratum direct hits)
    sensor_aoi_r_mids: Optional[np.ndarray] = None
    sensor_chief_angle_deg: Optional[np.ndarray] = None
    sensor_cone_half_angle_deg: Optional[np.ndarray] = None

    @property
    def indirect_2d(self) -> np.ndarray:
        return self.ghost_2d + self.mech_2d

    @property
    def total_2d(self) -> np.ndarray:
        return self.direct_2d + self.indirect_2d

    @property
    def indirect_rad(self) -> np.ndarray:
        return self.ghost_rad + self.mech_rad

    @property
    def total_rad(self) -> np.ndarray:
        return self.direct_rad + self.indirect_rad


def _radial_bin_area_on_rect(r_edges: np.ndarray, width_u: float, height_v: float) -> np.ndarray:
    """Exact area of each radial annulus intersected with the rectangular APS-C sensor."""
    # High-resolution quadrature grid (1000 x 668) inside [-w/2, w/2] x [-h/2, h/2]
    nu, nv = 1200, 800
    du = width_u / nu
    dv = height_v / nv
    u = np.linspace(-0.5 * width_u + 0.5 * du, 0.5 * width_u - 0.5 * du, nu)
    v = np.linspace(-0.5 * height_v + 0.5 * dv, 0.5 * height_v - 0.5 * dv, nv)
    uu, vv = np.meshgrid(u, v)
    rr = np.hypot(uu, vv).ravel()
    counts, _ = np.histogram(rr, bins=r_edges)
    return counts.astype(np.float64) * (du * dv)


def run_stratified_flat(
    cfg: Quattro200PConfig,
    label: str,
    strata: List[Tuple[float, float, int]],
    seed_base: int = 1000,
    record_sensor_angles: bool = False,
) -> StratifiedFlatResult:
    """Run a multi-stratum exact Lambertian flat-field simulation with GPU path attribution.

    Each entry in ``strata`` is ``(min_deg, max_deg, nphotons)``.
    The flat panel sits right at the front opening of the lens hood
    (``z = cfg.lens_hood_z_max + 0.5 mm``, ``radius = 0.5 * cfg.tube_outer_diameter``).
    """
    t_start = time.perf_counter()
    train = build_quattro200p(cfg, build_bvh=True)
    masks = train.solid_nominal_masks()

    w_u = cfg.detector_width_u
    h_v = cfg.detector_height_v
    u_edges = np.linspace(-0.5 * w_u, 0.5 * w_u, GRID_SHAPE[1] + 1)
    v_edges = np.linspace(-0.5 * h_v, 0.5 * h_v, GRID_SHAPE[0] + 1)
    r_max = float(np.hypot(0.5 * w_u, 0.5 * h_v))
    r_edges = np.arange(0.0, r_max + RADIAL_BIN_MM, RADIAL_BIN_MM)
    r_mids = 0.5 * (r_edges[:-1] + r_edges[1:])
    r_areas = _radial_bin_area_on_rect(r_edges, w_u, h_v)

    direct_2d = np.zeros(GRID_SHAPE, dtype=np.float64)
    ghost_2d = np.zeros(GRID_SHAPE, dtype=np.float64)
    mech_2d = np.zeros(GRID_SHAPE, dtype=np.float64)
    direct_var_2d = np.zeros(GRID_SHAPE, dtype=np.float64)
    indirect_var_2d = np.zeros(GRID_SHAPE, dtype=np.float64)

    n_rbins = len(r_mids)
    direct_rad = np.zeros(n_rbins, dtype=np.float64)
    direct_rad_var = np.zeros(n_rbins, dtype=np.float64)
    ghost_rad = np.zeros(n_rbins, dtype=np.float64)
    mech_rad = np.zeros(n_rbins, dtype=np.float64)
    indirect_rad_var = np.zeros(n_rbins, dtype=np.float64)

    direct_hits = 0
    ghost_hits = 0
    mech_hits = 0
    comp_flux: Dict[str, float] = {}
    ghost_pair_flux: Dict[str, float] = {}

    # Optional angular distribution accumulation at sensor (core stratum)
    aoi_r_edges = np.linspace(0.0, 14.0, 15)
    aoi_r_mids = 0.5 * (aoi_r_edges[:-1] + aoi_r_edges[1:])
    aoi_sum_dx = np.zeros(len(aoi_r_mids), dtype=np.float64)
    aoi_sum_du = np.zeros(len(aoi_r_mids), dtype=np.float64)
    aoi_sum_dv = np.zeros(len(aoi_r_mids), dtype=np.float64)
    aoi_sum_ang2 = np.zeros(len(aoi_r_mids), dtype=np.float64)
    aoi_cnt = np.zeros(len(aoi_r_mids), dtype=np.float64)
    aoi_cone_p95 = np.zeros(len(aoi_r_mids), dtype=np.float64)
    aoi_samples_r = []
    aoi_samples_dir = []

    z_panel = cfg.lens_hood_z_max + 0.5
    r_panel = 0.5 * cfg.tube_outer_diameter

    with Simulation(train.detector, seed=seed_base, wavelengths=train.wavelengths) as sim:
        for s_idx, (th_min_deg, th_max_deg, n_total) in enumerate(strata):
            if n_total <= 0:
                continue
            sin2_min = float(np.sin(np.deg2rad(th_min_deg)) ** 2)
            sin2_max = float(np.sin(np.deg2rad(th_max_deg)) ** 2)
            # Physical weight per emitted photon in this Lambertian stratum
            w_photon = (sin2_max - sin2_min) / float(n_total)

            n_batches = (n_total + BATCH_SIZE - 1) // BATCH_SIZE
            emitted = 0
            s_dir_hits = 0
            s_ind_hits = 0
            for b in range(n_batches):
                n_this = min(BATCH_SIZE, n_total - emitted)
                p = flat_field_aperture(
                    n_this,
                    origin=(0.0, 0.0, z_panel),
                    axis=(0.0, 0.0, -1.0),
                    radius=r_panel,
                    half_angle=float(np.deg2rad(th_max_deg)),
                    min_half_angle=float(np.deg2rad(th_min_deg)),
                    lambertian=True,
                    wavelength=(400.0, 700.0),
                    seed=seed_base + s_idx * 100 + b,
                    offset=emitted,
                )
                hits = capture_focal_plane(
                    sim, p, cfg, record_attribution=True, solid_nominal_masks=masks
                )
                emitted += n_this

                if hits.n_detected == 0:
                    continue

                rep = classify_hits(hits, train)
                u = hits.u_mm
                v = hits.v_mm
                r = np.hypot(u, v)

                dm = rep.direct_mask
                gm = rep.ghost_mask
                mm = rep.mechanical_mask
                im = rep.indirect_mask

                nd = int(np.sum(dm))
                ng = int(np.sum(gm))
                nm = int(np.sum(mm))
                direct_hits += nd
                ghost_hits += ng
                mech_hits += nm
                s_dir_hits += nd
                s_ind_hits += ng + nm

                if nd > 0:
                    hd2, _, _ = np.histogram2d(v[dm], u[dm], bins=[v_edges, u_edges])
                    direct_2d += hd2 * w_photon
                    direct_var_2d += hd2 * (w_photon ** 2)
                    hdr, _ = np.histogram(r[dm], bins=r_edges)
                    direct_rad += hdr * w_photon
                    direct_rad_var += hdr * (w_photon ** 2)

                    if record_sensor_angles and s_idx == 0 and b == 0:
                        # Subsample 200k direct hits to measure incident angular distribution
                        step = max(1, nd // 200_000)
                        aoi_samples_r.append(r[dm][::step])
                        aoi_samples_dir.append(hits.dirs[dm][::step])

                if ng > 0:
                    hg2, _, _ = np.histogram2d(v[gm], u[gm], bins=[v_edges, u_edges])
                    ghost_2d += hg2 * w_photon
                    hgr, _ = np.histogram(r[gm], bins=r_edges)
                    ghost_rad += hgr * w_photon

                if nm > 0:
                    hm2, _, _ = np.histogram2d(v[mm], u[mm], bins=[v_edges, u_edges])
                    mech_2d += hm2 * w_photon
                    hmr, _ = np.histogram(r[mm], bins=r_edges)
                    mech_rad += hmr * w_photon

                if ng + nm > 0:
                    hi2, _, _ = np.histogram2d(v[im], u[im], bins=[v_edges, u_edges])
                    indirect_var_2d += hi2 * (w_photon ** 2)
                    hir, _ = np.histogram(r[im], bins=r_edges)
                    indirect_rad_var += hir * (w_photon ** 2)

                for c in rep.by_component:
                    comp_flux[c.name] = comp_flux.get(c.name, 0.0) + c.weighted_flux * w_photon
                if rep.ghost_pairs:
                    for gp in rep.ghost_pairs:
                        ghost_pair_flux[gp.label] = (
                            ghost_pair_flux.get(gp.label, 0.0) + gp.weighted_flux * w_photon
                        )

            print(
                f"  [{label}] stratum [{th_min_deg:4.2f}, {th_max_deg:5.2f}] deg "
                f"({n_total/1e6:5.1f}M): direct={s_dir_hits:9,d}, indirect={s_ind_hits:7,d}"
            )

    # Convert radial counts*weight to flux per unit area (mm^-2)
    valid_a = r_areas > 1e-6
    direct_rad_dens = np.where(valid_a, direct_rad / np.where(valid_a, r_areas, 1.0), np.nan)
    direct_rad_err = np.where(valid_a, np.sqrt(direct_rad_var) / np.where(valid_a, r_areas, 1.0), np.nan)
    ghost_rad_dens = np.where(valid_a, ghost_rad / np.where(valid_a, r_areas, 1.0), np.nan)
    mech_rad_dens = np.where(valid_a, mech_rad / np.where(valid_a, r_areas, 1.0), np.nan)
    indirect_rad_err = np.where(valid_a, np.sqrt(indirect_rad_var) / np.where(valid_a, r_areas, 1.0), np.nan)

    # Sensor incident angle diagnostics
    chief_deg = None
    cone_deg = None
    if record_sensor_angles and aoi_samples_r:
        rr_s = np.concatenate(aoi_samples_r)
        dd_s = np.concatenate(aoi_samples_dir)
        # Sensor normal is -x; rays travel mostly along +x (dd_s[:, 0] > 0)
        chief_deg = np.full(len(aoi_r_mids), np.nan)
        cone_deg = np.full(len(aoi_r_mids), np.nan)
        for k in range(len(aoi_r_mids)):
            m = (rr_s >= aoi_r_edges[k]) & (rr_s < aoi_r_edges[k + 1])
            if np.sum(m) > 50:
                d_sub = dd_s[m]
                mean_d = np.mean(d_sub, axis=0)
                mean_d /= np.linalg.norm(mean_d)
                # Chief ray angle relative to +x sensor normal
                chief_deg[k] = float(np.rad2deg(np.arccos(np.clip(mean_d[0], -1.0, 1.0))))
                # Angular spread around chief ray (99th percentile = marginal ray half-angle)
                cos_rel = np.clip(d_sub @ mean_d, -1.0, 1.0)
                cone_deg[k] = float(np.percentile(np.rad2deg(np.arccos(cos_rel)), 99.0))

    dt = time.perf_counter() - t_start
    d_flx = float(np.sum(direct_2d))
    g_flx = float(np.sum(ghost_2d))
    m_flx = float(np.sum(mech_2d))
    print(
        f"==> [{label}] DONE in {dt:.1f}s | hits: dir={direct_hits:,}, ghost={ghost_hits:,}, mech={mech_hits:,} "
        f"| indirect/direct = {100.0*(g_flx+m_flx)/max(d_flx,1e-30):.3f}% "
        f"(ghost={100.0*g_flx/max(d_flx,1e-30):.3f}%, mech={100.0*m_flx/max(d_flx,1e-30):.3f}%)"
    )

    return StratifiedFlatResult(
        label=label,
        u_edges=u_edges,
        v_edges=v_edges,
        r_edges=r_edges,
        direct_2d=direct_2d,
        ghost_2d=ghost_2d,
        mech_2d=mech_2d,
        direct_var_2d=direct_var_2d,
        indirect_var_2d=indirect_var_2d,
        r_mids=r_mids,
        direct_rad=direct_rad_dens,
        direct_rad_err=direct_rad_err,
        ghost_rad=ghost_rad_dens,
        mech_rad=mech_rad_dens,
        indirect_rad_err=indirect_rad_err,
        direct_flux=d_flx,
        ghost_flux=g_flx,
        mech_flux=m_flx,
        direct_hits=direct_hits,
        ghost_hits=ghost_hits,
        mech_hits=mech_hits,
        comp_flux=comp_flux,
        ghost_pair_flux=ghost_pair_flux,
        sensor_aoi_r_mids=aoi_r_mids if chief_deg is not None else None,
        sensor_chief_angle_deg=chief_deg,
        sensor_cone_half_angle_deg=cone_deg,
    )


def center_norm_2d(arr: np.ndarray, u_edges: np.ndarray, v_edges: np.ndarray, r_norm: float = 2.0) -> float:
    u_c = 0.5 * (u_edges[:-1] + u_edges[1:])
    v_c = 0.5 * (v_edges[:-1] + v_edges[1:])
    uu, vv = np.meshgrid(u_c, v_c)
    m = np.hypot(uu, vv) <= r_norm
    return float(np.mean(arr[m]))


def center_norm_rad(r_mids: np.ndarray, prof: np.ndarray, r_norm: float = 2.0) -> float:
    m = (r_mids <= r_norm) & np.isfinite(prof)
    return float(np.mean(prof[m]))


def azimuthal_fourier_modes(
    ratio_2d: np.ndarray, u_edges: np.ndarray, v_edges: np.ndarray, r_bins: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decompose 2D ratio map R(u, v) into m=0 (circular), m=1 (dipole), m=2 (quadrupole) vs r.

    Returns ``(r_mids, m0_dev_pct, m1_amp_pct, m2_amp_pct)`` where:
      - ``m0_dev_pct(r) = (mean_phi(R) - 1) * 100``  (pure circular ring / radial shift)
      - ``m1_amp_pct(r) = sqrt(c1^2 + s1^2) * 100``  (dipole / one-sided gradient amplitude)
      - ``m2_amp_pct(r) = sqrt(c2^2 + s2^2) * 100``  (quadrupole / elliptical amplitude)
    """
    u_c = 0.5 * (u_edges[:-1] + u_edges[1:])
    v_c = 0.5 * (v_edges[:-1] + v_edges[1:])
    uu, vv = np.meshgrid(u_c, v_c)
    rr = np.hypot(uu, vv)
    phi = np.arctan2(vv, uu)

    r_mids = 0.5 * (r_bins[:-1] + r_bins[1:])
    m0 = np.full(len(r_mids), np.nan)
    m1 = np.full(len(r_mids), np.nan)
    m2 = np.full(len(r_mids), np.nan)

    for k in range(len(r_mids)):
        mask = (rr >= r_bins[k]) & (rr < r_bins[k + 1]) & np.isfinite(ratio_2d)
        if np.sum(mask) < 8:
            continue
        vals = ratio_2d[mask]
        ph = phi[mask]
        # m=0 is always well-defined as the azimuthal mean in the annulus
        m0[k] = (float(np.mean(vals)) - 1.0) * 100.0
        # Fit m=1 and m=2 only where angular coverage is well-conditioned (r <= 11.5 mm)
        if r_mids[k] > 11.5:
            continue
        X = np.column_stack([
            np.ones_like(ph),
            np.cos(ph), np.sin(ph),
            np.cos(2.0 * ph), np.sin(2.0 * ph),
        ])
        if np.linalg.cond(X) < 20.0:
            coef, _, _, _ = np.linalg.lstsq(X, vals, rcond=None)
            m0[k] = (coef[0] - 1.0) * 100.0
            m1[k] = np.hypot(coef[1], coef[2]) * 100.0
            m2[k] = np.hypot(coef[3], coef[4]) * 100.0
        else:
            X1 = X[:, :3]
            if np.linalg.cond(X1) < 20.0:
                coef, _, _, _ = np.linalg.lstsq(X1, vals, rcond=None)
                m0[k] = (coef[0] - 1.0) * 100.0
                m1[k] = np.hypot(coef[1], coef[2]) * 100.0

    return r_mids, m0, m1, m2


def plot_01_nominal(res: StratifiedFlatResult, out_path: Path):
    """Plot 2D Direct, Indirect, Ghost, Mechanical maps + radial profiles + top contributors."""
    c_dir_2d = center_norm_2d(res.direct_2d, res.u_edges, res.v_edges)
    c_dir_rad = center_norm_rad(res.r_mids, res.direct_rad)

    dir_pct = 100.0 * res.direct_2d / c_dir_2d
    ind_pct = 100.0 * res.indirect_2d / c_dir_2d
    gho_pct = 100.0 * res.ghost_2d / c_dir_2d
    mch_pct = 100.0 * res.mech_2d / c_dir_2d

    extent = [res.u_edges[0], res.u_edges[-1], res.v_edges[0], res.v_edges[-1]]
    u_c = 0.5 * (res.u_edges[:-1] + res.u_edges[1:])
    v_c = 0.5 * (res.v_edges[:-1] + res.v_edges[1:])

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))
    fig.patch.set_facecolor(BG_FIG)
    for ax in axes.ravel():
        style_ax(ax)

    # (0,0) Direct Light 2D
    im0 = axes[0, 0].imshow(dir_pct, origin="lower", extent=extent, cmap="viridis", vmin=60.0, vmax=101.0, aspect="equal")
    cs = axes[0, 0].contour(u_c, v_c, gaussian_filter(dir_pct, 1.0), levels=[70, 80, 90, 95, 99], colors="white", linewidths=1.0, alpha=0.9)
    axes[0, 0].clabel(cs, fmt="%d%%", fontsize=7.5, colors="white")
    cb0 = fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)
    cb0.set_label("% of Central Direct", color=FG_TEXT, fontsize=8)
    cb0.ax.tick_params(colors=FG_SUB, labelsize=8)
    axes[0, 0].set_title(f"Direct Light ({res.direct_hits/1e6:.2f}M hits)")
    axes[0, 0].set_xlabel("Sensor u (mm)")
    axes[0, 0].set_ylabel("Sensor v (mm)")

    # (0,1) Total Indirect Light 2D (% of central direct)
    ind_sm = gaussian_filter(ind_pct, 0.8)
    vmax_ind = max(float(np.nanpercentile(ind_sm, 99)), 0.5)
    im1 = axes[0, 1].imshow(ind_sm, origin="lower", extent=extent, cmap="magma", vmin=0.0, vmax=vmax_ind, aspect="equal")
    cb1 = fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)
    cb1.set_label("% of Central Direct", color=FG_TEXT, fontsize=8)
    cb1.ax.tick_params(colors=FG_SUB, labelsize=8)
    axes[0, 1].set_title(f"Indirect Light Total ({100*(res.ghost_flux+res.mech_flux)/res.direct_flux:.2f}% of Direct)")
    axes[0, 1].set_xlabel("Sensor u (mm)")
    axes[0, 1].set_ylabel("Sensor v (mm)")

    # (0,2) Optical Ghosts 2D (% of central direct)
    gho_sm = gaussian_filter(gho_pct, 0.8)
    vmax_gho = max(float(np.nanpercentile(gho_sm, 99)), 0.3)
    im2 = axes[0, 2].imshow(gho_sm, origin="lower", extent=extent, cmap="inferno", vmin=0.0, vmax=vmax_gho, aspect="equal")
    cb2 = fig.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)
    cb2.set_label("% of Central Direct", color=FG_TEXT, fontsize=8)
    cb2.ax.tick_params(colors=FG_SUB, labelsize=8)
    axes[0, 2].set_title(f"Optical Ghosts ({100*res.ghost_flux/res.direct_flux:.3f}% of Direct)")
    axes[0, 2].set_xlabel("Sensor u (mm)")
    axes[0, 2].set_ylabel("Sensor v (mm)")

    # (1,0) Mechanical Stray Light 2D (% of central direct)
    mch_sm = gaussian_filter(mch_pct, 1.0)
    vmax_mch = max(float(np.nanpercentile(mch_sm, 99)), 0.2)
    im3 = axes[1, 0].imshow(mch_sm, origin="lower", extent=extent, cmap="plasma", vmin=0.0, vmax=vmax_mch, aspect="equal")
    cb3 = fig.colorbar(im3, ax=axes[1, 0], fraction=0.046, pad=0.04)
    cb3.set_label("% of Central Direct", color=FG_TEXT, fontsize=8)
    cb3.ax.tick_params(colors=FG_SUB, labelsize=8)
    axes[1, 0].set_title(f"Mechanical Stray Light ({100*res.mech_flux/res.direct_flux:.3f}% of Direct)")
    axes[1, 0].set_xlabel("Sensor u (mm)")
    axes[1, 0].set_ylabel("Sensor v (mm)")

    # (1,1) Radial profiles: Direct vs Indirect (with twin y-axis for Indirect %)
    r = res.r_mids
    valid = (r <= 14.0) & np.isfinite(res.direct_rad)
    dir_r_pct = 100.0 * res.direct_rad / c_dir_rad
    ind_r_pct = 100.0 * res.indirect_rad / c_dir_rad
    gho_r_pct = 100.0 * res.ghost_rad / c_dir_rad
    mch_r_pct = 100.0 * res.mech_rad / c_dir_rad
    ind_r_err = 100.0 * res.indirect_rad_err / c_dir_rad

    ax_r = axes[1, 1]
    l1, = ax_r.plot(r[valid], dir_r_pct[valid], color="#38bdf8", lw=2.2, label="Direct (left axis)")
    ax_r.set_xlabel("Field Radius r (mm)")
    ax_r.set_ylabel("Direct Illumination (%)", color="#38bdf8")
    ax_r.tick_params(axis="y", colors="#38bdf8")
    ax_r.set_ylim(60.0, 104.0)
    ax_r.set_xlim(0.0, 14.3)
    ax_r.grid(True, color=GRID_COL, lw=0.7)

    ax_r2 = ax_r.twinx()
    ax_r2.set_facecolor("none")
    for sp in ax_r2.spines.values():
        sp.set_color(SPINE_COL)
    l2, = ax_r2.plot(r[valid], ind_r_pct[valid], color="#f43f5e", lw=2.0, label="Indirect Total (right)")
    ax_r2.fill_between(r[valid], ind_r_pct[valid] - ind_r_err[valid], ind_r_pct[valid] + ind_r_err[valid], color="#f43f5e", alpha=0.2)
    l3, = ax_r2.plot(r[valid], gho_r_pct[valid], "--", color="#fbbf24", lw=1.6, label="Optical Ghosts (right)")
    l4, = ax_r2.plot(r[valid], mch_r_pct[valid], ":", color="#c084fc", lw=1.8, label="Mechanical Stray (right)")
    ax_r2.set_ylabel("Indirect Light (% of Central Direct)", color="#f43f5e", fontsize=8.5)
    ax_r2.tick_params(axis="y", colors="#f43f5e", labelsize=8.5)
    ax_r2.set_ylim(0.0, max(float(np.nanmax(ind_r_pct[valid])) * 1.25, 0.8))

    lines = [l1, l2, l3, l4]
    ax_r.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=7.8, facecolor=BG_FIG, edgecolor=SPINE_COL, labelcolor=FG_TEXT)
    ax_r.set_title("Radial Profiles: Direct vs. Indirect Light")

    # (1,2) Top indirect contributors bar chart (% of central direct)
    ax_b = axes[1, 2]
    sorted_comps = sorted(res.comp_flux.items(), key=lambda kv: kv[1], reverse=True)[:10]
    names = [kv[0] for kv in sorted_comps][::-1]
    vals = [100.0 * kv[1] / res.direct_flux for kv in sorted_comps][::-1]
    colors = [
        "#fbbf24" if any(k in n for k in ("filter", "window", "corrector_l", "focal_plane")) else "#c084fc"
        for n in names
    ]
    ax_b.barh(names, vals, color=colors, edgecolor="#0f172a", height=0.72)
    for idx_v, val in enumerate(vals):
        ax_b.text(val + max(vals) * 0.02, idx_v, f"{val:.3f}%", va="center", ha="left", fontsize=7.8, color=FG_TEXT)
    ax_b.set_xlim(0.0, max(vals) * 1.28 if vals else 1.0)
    ax_b.set_xlabel("Flux (% of Total Direct Light)")
    ax_b.set_title("Top Indirect Contributors (Yellow=Optic, Purple=Mech)")
    ax_b.grid(True, axis="x", color=GRID_COL, lw=0.7)

    fig.suptitle(
        "Nominal Quattro 200P + 12\" Flocked Hood + 4-El CC + EFW (Antlia L) + ASI2600MM — Full 2π Lambertian Flat Field",
        fontsize=12.5, fontweight="bold", color=FG_TEXT,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=170, facecolor=BG_FIG)
    plt.close(fig)


def plot_02_direct_vs_ideal_f4(
    res_full: StratifiedFlatResult,
    res_bare: StratifiedFlatResult,
    cfg: Quattro200PConfig,
    out_path: Path,
):
    """Plot Direct Light deviation from ideal f/4 (cos^4 theta) and expose vignetting knees."""
    r = res_full.r_mids
    valid = (r <= 14.0) & np.isfinite(res_full.direct_rad) & np.isfinite(res_bare.direct_rad)
    rv = r[valid]

    c_full = center_norm_rad(res_full.r_mids, res_full.direct_rad, r_norm=1.5)
    c_bare = center_norm_rad(res_bare.r_mids, res_bare.direct_rad, r_norm=1.5)

    I_full = 100.0 * res_full.direct_rad[valid] / c_full
    E_full = 100.0 * res_full.direct_rad_err[valid] / c_full
    I_bare = 100.0 * res_bare.direct_rad[valid] / c_bare
    E_bare = 100.0 * res_bare.direct_rad_err[valid] / c_bare

    # Ideal unobscured rectilinear f/4 natural illumination: cos^4(theta)
    cos4_pct = 100.0 / ((1.0 + (rv / cfg.focal_length) ** 2) ** 2)
    dev_full = I_full - cos4_pct
    dev_bare = I_bare - cos4_pct

    # Radial slope d(dev)/dr (%/mm) using slight Gaussian smoothing (sigma=1.2 bins = 0.30 mm)
    dr = float(np.median(np.diff(rv)))
    slope_full = np.gradient(gaussian_filter(dev_full, 1.2), dr)
    slope_bare = np.gradient(gaussian_filter(dev_bare, 1.2), dr)

    # Analytical paraxial vignetting knee radii (with 192 mm primary mask -> R_p = 96.0 mm, f = 800 mm)
    R_p = 0.5 * cfg.primary_mask_inner_diameter  # 96.0 mm
    f = cfg.focal_length  # 800.0 mm
    # 1) CC L1 front clear aperture (R = 22.0 mm, front lip R ~ 21.5 mm at x_cc_front = 116.9 mm, d = 150.4 mm)
    d_l1 = cfg.detector_x - cfg.corrector_front_x
    r_beam_l1 = R_p * (d_l1 / f)
    r_knee_cc_lip = (21.5 - r_beam_l1) / (1.0 - d_l1 / f)
    r_knee_cc_l1 = (22.0 - r_beam_l1) / (1.0 - d_l1 / f)
    # 2) Secondary mirror (70 mm minor axis -> R_sec = 35.0 mm, at z_sec = 542 mm, d = 258 mm)
    d_sec = f - cfg.z_secondary
    r_beam_sec = R_p * (d_sec / f)
    r_knee_sec = (0.5 * cfg.secondary_minor_axis - r_beam_sec) / (cfg.z_secondary / f)
    # 3) Front aperture ring (ID = 216 mm -> R = 108.0 mm at z = 690 mm)
    r_knee_front_ring = (0.5 * cfg.front_ring_inner_diameter - R_p) / (cfg.tube_z_max / f)

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2))
    fig.patch.set_facecolor(BG_FIG)
    for ax in axes:
        style_ax(ax)

    # Panel 1: Deviation from Ideal f/4 (cos^4 theta)
    ax = axes[0]
    ax.axhline(0.0, color="#94a3b8", ls="--", lw=1.2, label="Ideal f/4 (cos⁴θ, -0.06% at corner)")
    ax.errorbar(rv, dev_bare, yerr=E_bare, fmt="-", color="#38bdf8", lw=2.0, elinewidth=0.7, alpha=0.95, label="Bare 200P OTA (Direct)")
    ax.errorbar(rv, dev_full, yerr=E_full, fmt="-", color="#f59e0b", lw=2.2, elinewidth=0.7, alpha=0.95, label="Full Imaging Train L-Filter (Direct)")

    for rk, txt, col, yoff in [
        (r_knee_cc_lip, f"CC Front Lip/L1\n(~{r_knee_cc_lip:.1f}–{r_knee_cc_l1:.1f} mm)", "#f43f5e", -6.0),
        (r_knee_sec, f"70mm Secondary\n(~{r_knee_sec:.1f} mm)", "#38bdf8", -14.5),
        (r_knee_front_ring, f"Front Ring\n(~{r_knee_front_ring:.1f} mm)", "#a78bfa", -22.5),
    ]:
        ax.axvline(rk, color=col, ls=":", lw=1.2, alpha=0.85)
        ax.text(rk + 0.15, yoff, txt, color=col, fontsize=7.8, va="top", ha="left")

    ax.set_xlim(0.0, 14.3)
    ax.set_ylim(-36.0, 2.5)
    ax.set_xlabel("Field Radius r (mm)")
    ax.set_ylabel("Deviation from Ideal f/4:  I_direct(r) - cos⁴θ  (% pts)")
    ax.set_title("Direct-Light Deviation from Ideal f/4")
    ax.grid(True, color=GRID_COL, lw=0.7)
    ax.legend(loc="lower left", fontsize=8.0, facecolor=BG_FIG, edgecolor=SPINE_COL, labelcolor=FG_TEXT)

    # Panel 2: Radial slope d(Delta I)/dr (%/mm) — makes knees pop as sharp slope breaks!
    ax2 = axes[1]
    ax2.axhline(0.0, color="#94a3b8", ls="--", lw=1.0)
    ax2.plot(rv, slope_bare, color="#38bdf8", lw=2.0, label="Bare 200P OTA  dI/dr")
    ax2.plot(rv, slope_full, color="#f59e0b", lw=2.2, label="Full Train (L)  dI/dr")
    ax2.axvline(r_knee_cc_lip, color="#f43f5e", ls=":", lw=1.2, label=f"CC Front Lip ({r_knee_cc_lip:.1f} mm)")
    ax2.axvline(r_knee_sec, color="#38bdf8", ls=":", lw=1.2, label=f"Secondary ({r_knee_sec:.1f} mm)")
    ax2.axvline(11.75, color="#10b981", ls="--", lw=1.0, alpha=0.7, label="APS-C u-edge (11.75 mm)")
    ax2.set_xlim(0.0, 14.3)
    ax2.set_xlabel("Field Radius r (mm)")
    ax2.set_ylabel("Radial Falloff Slope  dI/dr  (% / mm)")
    ax2.set_title("Vignetting Slope (Knees = Sharp Slope Drops)")
    ax2.grid(True, color=GRID_COL, lw=0.7)
    ax2.legend(loc="lower left", fontsize=7.8, facecolor=BG_FIG, edgecolor=SPINE_COL, labelcolor=FG_TEXT)

    # Panel 3: Direct-light angular distribution arriving at sensor
    ax3 = axes[2]
    if res_full.sensor_aoi_r_mids is not None:
        rm = res_full.sensor_aoi_r_mids
        m = np.isfinite(res_full.sensor_chief_angle_deg)
        ax3.plot(rm[m], res_full.sensor_cone_half_angle_deg[m], "o-", color="#38bdf8", lw=2.0, ms=4, label="99% Marginal Cone Half-Angle (°)")
        ax3.axhline(np.rad2deg(np.arctan(1.0 / (2.0 * (800.0 / 192.0)))), color="#94a3b8", ls="--", lw=1.1, label="Ideal f/4.17 (192mm mask: 6.84°)")
        ax3.plot(rm[m], res_full.sensor_chief_angle_deg[m], "s-", color="#fbbf24", lw=2.0, ms=4, label="Chief Ray Incidence Angle (°)")
        ax3.set_xlabel("Field Radius r (mm)")
        ax3.set_ylabel("Angle at Sensor (degrees)")
        ax3.set_title("Direct-Light Angular Distribution at Sensor")
        ax3.set_xlim(0.0, 14.3)
        ax3.set_ylim(0.0, 9.5)
        ax3.grid(True, color=GRID_COL, lw=0.7)
        ax3.legend(loc="best", fontsize=8.0, facecolor=BG_FIG, edgecolor=SPINE_COL, labelcolor=FG_TEXT)

    fig.suptitle(
        "Direct-Light Vignetting Analysis: Deviation from Ideal f/4, Clear-Aperture Knees & Sensor Beam Angles",
        fontsize=12.2, fontweight="bold", color=FG_TEXT,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=170, facecolor=BG_FIG)
    plt.close(fig)


def plot_03_and_04_pathologies(
    nom: StratifiedFlatResult,
    cases: List[Tuple[str, StratifiedFlatResult, bool]],
    out_2d: Path,
    out_modes: Path,
):
    """Plot 2D Perturbed/Nominal ratio maps and m=0/m=1/m=2 Fourier mode decomposition."""
    extent = [nom.u_edges[0], nom.u_edges[-1], nom.v_edges[0], nom.v_edges[-1]]
    u_c = 0.5 * (nom.u_edges[:-1] + nom.u_edges[1:])
    v_c = 0.5 * (nom.v_edges[:-1] + nom.v_edges[1:])

    # Build list of (title, ratio_2d_normalized) including Indirect-Light Mismatch as 6th panel
    panels: List[Tuple[str, np.ndarray]] = []
    for title, res, use_total in cases:
        num = res.total_2d if use_total else res.direct_2d
        den = nom.total_2d if use_total else nom.direct_2d
        ratio = (num / np.maximum(den, 1e-30))
        ratio /= float(np.mean(ratio))
        panels.append((title, ratio))

    # 6th panel: Flat-Panel Total / Direct-Only Sky (normalized to mean=1.0)
    r_ind_mismatch = (nom.total_2d / np.maximum(nom.direct_2d, 1e-30))
    r_ind_mismatch /= float(np.mean(r_ind_mismatch))
    panels.append(("Indirect-Light Mismatch\n(2π Flat Total / Direct Sky)", r_ind_mismatch))

    # --- Figure 03: 2x3 2D Ratio Maps ---
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0))
    fig.patch.set_facecolor(BG_FIG)
    summary_metrics = {}

    r_bins = np.arange(0.0, 14.5, 0.75)
    mode_results = []

    for idx, (title, ratio) in enumerate(panels):
        ax = axes[idx // 3, idx % 3]
        style_ax(ax)
        dev_pct = (gaussian_filter(ratio, 0.9) - 1.0) * 100.0
        # Choose symmetric colorbar range tailored to each panel so structure is unmistakable
        p99 = float(np.nanpercentile(np.abs(dev_pct), 99.0))
        vlim = max(0.3, min(12.0, np.ceil(p99 * 10.0) / 10.0))
        if p99 < 0.8:
            vlim = max(0.25, np.ceil(p99 * 20.0) / 20.0)

        im = ax.imshow(dev_pct, origin="lower", extent=extent, cmap="RdBu_r", vmin=-vlim, vmax=vlim, aspect="equal")
        # Add subtle zero-contour
        ax.contour(u_c, v_c, dev_pct, levels=[0.0], colors="#0f172a", linewidths=1.0, linestyles="--", alpha=0.8)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("Ratio - 1 (%)", color=FG_TEXT, fontsize=8)
        cb.ax.tick_params(colors=FG_SUB, labelsize=8)

        rm, m0, m1, m2 = azimuthal_fourier_modes(ratio, nom.u_edges, nom.v_edges, r_bins)
        mode_results.append((title.replace("\n", " "), rm, m0, m1, m2))

        m0_pv = float(np.nanmax(m0) - np.nanmin(m0)) if np.any(np.isfinite(m0)) else 0.0
        m1_max = float(np.nanmax(m1)) if np.any(np.isfinite(m1)) else 0.0
        m2_max = float(np.nanmax(m2)) if np.any(np.isfinite(m2)) else 0.0
        tot_pv = float(np.nanpercentile(dev_pct, 99.5) - np.nanpercentile(dev_pct, 0.5))

        summary_metrics[title.replace("\n", " ")] = {
            "total_pv_pct": round(tot_pv, 3),
            "m0_circular_pv_pct": round(m0_pv, 3),
            "m1_dipole_max_pct": round(m1_max, 3),
            "m2_quadrupole_max_pct": round(m2_max, 3),
        }

        ax.set_title(title, fontsize=10.0)
        ax.set_xlabel("Sensor u (mm)")
        ax.set_ylabel("Sensor v (mm)")
        ax.text(
            0.03, 0.96,
            f"m=0 (Circular P-V): {m0_pv:.2f}%\nm=1 (Dipole max):   {m1_max:.2f}%\nm=2 (Quad max):     {m2_max:.2f}%",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.6, color="#f8fafc",
            bbox=dict(boxstyle="round,pad=0.25", fc="#0f172a", ec="#475569", alpha=0.88),
        )

    fig.suptitle(
        "Flat-Field Pathology Signatures: Normalized 2D Ratio Maps (Perturbed / Nominal - 1, in %)",
        fontsize=12.5, fontweight="bold", color=FG_TEXT,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_2d, dpi=170, facecolor=BG_FIG)
    plt.close(fig)

    # --- Figure 04: Circular (m=0) vs Dipole (m=1) vs Quadrupole (m=2) Radial Modes ---
    fig2, axes2 = plt.subplots(1, 3, figsize=(17.0, 5.2))
    fig2.patch.set_facecolor(BG_FIG)
    for ax in axes2:
        style_ax(ax)

    palette = ["#38bdf8", "#f59e0b", "#f43f5e", "#a78bfa", "#10b981", "#fb7185"]
    styles = ["-", "-", "-", "--", "-", ":"]
    for idx, (label, rm, m0, m1, m2) in enumerate(mode_results):
        col = palette[idx % len(palette)]
        ls = styles[idx % len(styles)]
        valid = np.isfinite(m0) & (rm <= 13.8)
        axes2[0].plot(rm[valid], m0[valid], ls=ls, lw=2.0, color=col, label=label)
        valid1 = np.isfinite(m1) & (rm <= 13.8)
        axes2[1].plot(rm[valid1], m1[valid1], ls=ls, lw=2.0, color=col, label=label)
        valid2 = np.isfinite(m2) & (rm <= 13.8)
        axes2[2].plot(rm[valid2], m2[valid2], ls=ls, lw=2.0, color=col, label=label)

    axes2[0].axhline(0.0, color="#94a3b8", ls="--", lw=1.0)
    axes2[0].set_title("m = 0 Mode: Pure Circular / Radial Artifact")
    axes2[0].set_xlabel("Field Radius r (mm)")
    axes2[0].set_ylabel("Azimuthal Mean Ratio - 1 (%)")
    axes2[0].set_xlim(0.0, 14.0)
    axes2[0].grid(True, color=GRID_COL, lw=0.7)

    axes2[1].set_title("m = 1 Mode: One-Sided Dipole Gradient")
    axes2[1].set_xlabel("Field Radius r (mm)")
    axes2[1].set_ylabel("Dipole Amplitude (%)")
    axes2[1].set_xlim(0.0, 14.0)
    axes2[1].grid(True, color=GRID_COL, lw=0.7)

    axes2[2].set_title("m = 2 Mode: Quadrupole / Elliptical Residual")
    axes2[2].set_xlabel("Field Radius r (mm)")
    axes2[2].set_ylabel("Quadrupole Amplitude (%)")
    axes2[2].set_xlim(0.0, 14.0)
    axes2[2].grid(True, color=GRID_COL, lw=0.7)

    axes2[0].legend(loc="best", fontsize=7.5, facecolor=BG_FIG, edgecolor=SPINE_COL, labelcolor=FG_TEXT)

    fig2.suptitle(
        "Azimuthal Mode Decomposition: Which Mechanical Changes Produce Circular Rings (m=0) vs. Gradients (m=1)?",
        fontsize=12.2, fontweight="bold", color=FG_TEXT,
    )
    fig2.tight_layout(rect=[0, 0, 1, 0.95])
    fig2.savefig(out_modes, dpi=170, facecolor=BG_FIG)
    plt.close(fig2)

    return summary_metrics


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. Very high-stats nominal L-filter flat field (400M photons across 2pi Lambertian hemisphere)
    # Split mid-angle into [1.45, 4.5] deg (where corrector_spacer_1/2 glints originate!) and [4.5, 15] deg
    print("=== [1/3] Very High-Stats Nominal L-Filter Flat Field (400M photons) ===")
    cfg_nom = Quattro200PConfig.with_imaging_train(active_filter="L", include_lens_hood=True)
    res_nom = run_stratified_flat(
        cfg_nom,
        label="Nominal L-Filter",
        strata=[
            (0.0, 1.45, 200_000_000),   # ultra-high stats core direct + near-axis ghosts
            (1.45, 4.5, 140_000_000),   # fine-sampled corrector-spacer / drawtube glint zone
            (4.5, 15.0, 40_000_000),    # outer OTA / baffle / spider stray zone
            (15.0, 90.0, 20_000_000),   # wide-angle hood / upper-OTA check
        ],
        seed_base=1000,
        record_sensor_angles=True,
    )

    # 2. Bare 200P OTA direct-light reference (100M photons in core cone) to isolate CC vs Secondary knees
    print("\n=== [2/3] Bare 200P OTA Reference (100M photons) ===")
    cfg_bare = Quattro200PConfig(
        focuser_travel_mm=15.0,
        mirror_coating="raq",
        tube_interior="matte_black",
        include_lens_hood=True,
    )
    res_bare = run_stratified_flat(
        cfg_bare,
        label="Bare 200P OTA",
        strata=[(0.0, 1.45, 100_000_000)],
        seed_base=2000,
    )

    plot_01_nominal(res_nom, OUT_DIR / "01_nominal_l_flat_field.png")
    plot_02_direct_vs_ideal_f4(res_nom, res_bare, cfg_nom, OUT_DIR / "02_nominal_direct_vs_ideal_f4.png")
    print(f"Saved {OUT_DIR / '01_nominal_l_flat_field.png'} and {OUT_DIR / '02_nominal_direct_vs_ideal_f4.png'}")

    # 3. Mechanical pathology suite (140M core photons each -> ~14M direct hits, ~0.15% pixel noise!)
    print("\n=== [3/3] Mechanical Pathology Suite (140M core photons each) ===")
    path_strata = [
        (0.0, 1.45, 140_000_000),
    ]

    # Case 1: 0.5 mm lateral shift of entire imaging train (+u), properly collimated OTA
    cfg_shift = Quattro200PConfig.with_imaging_train(
        active_filter="L", include_lens_hood=True, imaging_train_shift_u_mm=0.5
    )
    res_shift = run_stratified_flat(cfg_shift, "0.5mm Lateral Shift (+u)", path_strata, seed_base=3000)

    # Case 2: 3 arcmin primary mirror tilt (+y -> ~1.38 mm beam shift along +u)
    cfg_ptilt = Quattro200PConfig.with_imaging_train(
        active_filter="L", include_lens_hood=True, primary_tilt_y_arcmin=3.0
    )
    res_ptilt = run_stratified_flat(cfg_ptilt, "3' Primary Mirror Tilt", path_strata, seed_base=4000)

    # Case 3: +2.0 mm secondary z-offset, re-collimated & refocused (classic Newtonian pathology)
    dz = 2.0
    half_th = 0.5 * float(np.rad2deg(np.arctan(dz / cfg_nom.z_secondary)) * 60.0)
    cfg_sec_recol = Quattro200PConfig.with_imaging_train(
        active_filter="L",
        include_lens_hood=True,
        secondary_z_error_mm=dz,
        secondary_tilt_y_arcmin=-half_th,
        primary_tilt_y_arcmin=-half_th,
    )
    cfg_sec_recol.focuser_travel_mm -= dz
    res_sec_recol = run_stratified_flat(cfg_sec_recol, "+2mm Sec Z-Offset (Re-collimated)", path_strata, seed_base=5000)

    # Case 4: +2.0 mm secondary z-offset, raw (uncompensated)
    cfg_sec_raw = Quattro200PConfig.with_imaging_train(
        active_filter="L", include_lens_hood=True, secondary_z_error_mm=dz
    )
    res_sec_raw = run_stratified_flat(cfg_sec_raw, "+2mm Sec Z-Offset (Raw)", path_strata, seed_base=6000)

    # Case 5: +2.0 mm axial focuser travel shift (pure axial spacing change -> pure circular ring!)
    cfg_axial = Quattro200PConfig.with_imaging_train(active_filter="L", include_lens_hood=True)
    cfg_axial.focuser_travel_mm += 2.0
    res_axial = run_stratified_flat(cfg_axial, "+2mm Axial Focuser Shift", path_strata, seed_base=7000)

    cases = [
        ("0.5 mm Lateral Shift (+u)\n(Entire Imaging Train, Collimated)", res_shift, False),
        ("3' Primary Mirror Tilt\n(~1.38 mm Beam Shift at Sensor)", res_ptilt, False),
        ("+2.0 mm Secondary Z-Offset\n(Re-Collimated & Refocused)", res_sec_recol, False),
        ("+2.0 mm Secondary Z-Offset\n(Raw / Uncompensated)", res_sec_raw, False),
        ("+2.0 mm Axial Focuser Shift\n(Pure Spacing / Backfocus Change)", res_axial, False),
    ]

    summary_modes = plot_03_and_04_pathologies(
        res_nom,
        cases,
        OUT_DIR / "03_pathology_2d_ratios.png",
        OUT_DIR / "04_pathology_circular_vs_dipole.png",
    )

    # Save quantitative JSON summary
    c_nom_rad = center_norm_rad(res_nom.r_mids, res_nom.direct_rad, r_norm=1.5)
    c_bare_rad = center_norm_rad(res_bare.r_mids, res_bare.direct_rad, r_norm=1.5)
    sample_radii = [0.5, 2.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 13.75]
    radial_table = []
    for sr in sample_radii:
        k = int(np.argmin(np.abs(res_nom.r_mids - sr)))
        r_val = float(res_nom.r_mids[k])
        cos4 = 100.0 / ((1.0 + (r_val / cfg_nom.focal_length) ** 2) ** 2)
        radial_table.append({
            "r_mm": round(r_val, 3),
            "ideal_f4_cos4_pct": round(cos4, 3),
            "bare_direct_pct": round(float(100.0 * res_bare.direct_rad[k] / c_bare_rad), 3),
            "full_direct_pct": round(float(100.0 * res_nom.direct_rad[k] / c_nom_rad), 3),
            "full_direct_err_pct": round(float(100.0 * res_nom.direct_rad_err[k] / c_nom_rad), 4),
            "full_dev_from_f4_pct": round(float(100.0 * res_nom.direct_rad[k] / c_nom_rad - cos4), 3),
            "full_indirect_pct_of_center": round(float(100.0 * res_nom.indirect_rad[k] / c_nom_rad), 4),
            "full_ghost_pct_of_center": round(float(100.0 * res_nom.ghost_rad[k] / c_nom_rad), 4),
            "full_mech_pct_of_center": round(float(100.0 * res_nom.mech_rad[k] / c_nom_rad), 4),
        })

    out_json = {
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "nominal": {
            "direct_hits": res_nom.direct_hits,
            "ghost_hits": res_nom.ghost_hits,
            "mech_hits": res_nom.mech_hits,
            "indirect_to_direct_pct": round(100.0 * (res_nom.ghost_flux + res_nom.mech_flux) / res_nom.direct_flux, 4),
            "ghost_to_direct_pct": round(100.0 * res_nom.ghost_flux / res_nom.direct_flux, 4),
            "mech_to_direct_pct": round(100.0 * res_nom.mech_flux / res_nom.direct_flux, 4),
            "top_components_pct_of_direct": {
                k: round(100.0 * v / res_nom.direct_flux, 4)
                for k, v in sorted(res_nom.comp_flux.items(), key=lambda kv: kv[1], reverse=True)[:10]
            },
            "top_ghost_pairs_pct_of_direct": {
                k: round(100.0 * v / res_nom.direct_flux, 4)
                for k, v in sorted(res_nom.ghost_pair_flux.items(), key=lambda kv: kv[1], reverse=True)[:8]
            },
            "radial_table": radial_table,
        },
        "pathologies": summary_modes,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(out_json, indent=2))
    print(f"\n=== ALL DONE in {time.perf_counter() - t0:.1f}s ===")
    print(json.dumps(out_json, indent=2))


if __name__ == "__main__":
    main()
