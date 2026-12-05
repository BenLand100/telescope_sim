"""Direct vs. indirect light attribution, component decomposition, and 3D origin mapping."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from chroma.event import REFLECT_SPECULAR
from chroma.sim import Simulation

from telescope_sim.analysis.imaging import FocalPlaneImage, bin_hits_to_image, stretch_image
from telescope_sim.analysis.visualize import CATEGORY_STYLES, _slice_triangles_plane_y0
from telescope_sim.geometry.train import ComponentRecord, OpticalTrain
from telescope_sim.instruments.quattro200p import Quattro200PConfig
from telescope_sim.sources.illumination import FocalPlaneHits

CLASS_DIRECT = 0
CLASS_OPTICAL_GHOST = 1
CLASS_MECHANICAL_STRAY = 2

OPTICAL_GHOST_CATEGORIES = frozenset({"lens", "filter", "window", "detector"})


@dataclass
class ComponentContribution:
    """Indirect focal-plane flux attributed to a single optical/mechanical component."""

    name: str
    solid_id: int
    category: str
    count: int
    weighted_flux: float
    fraction_of_total: float
    fraction_of_indirect: float


@dataclass
class GhostPairContribution:
    """Optical ghost flux attributed to a ``first_stray -> last_stray`` surface pair."""

    first_name: str
    last_name: str
    first_solid_id: int
    last_solid_id: int
    count: int
    weighted_flux: float
    fraction_of_total: float
    fraction_of_ghosts: float

    @property
    def label(self) -> str:
        return f"{self.first_name} -> {self.last_name}"


@dataclass
class AttributionReport:
    """Classified direct, optical-ghost, and mechanical stray-light breakdown."""

    hits: FocalPlaneHits
    labels: np.ndarray  # int8: CLASS_DIRECT / CLASS_OPTICAL_GHOST / CLASS_MECHANICAL_STRAY
    expected_direct_bounces: Optional[int]
    total_flux: float
    direct_flux: float
    ghost_flux: float
    mechanical_flux: float
    by_component: List[ComponentContribution]
    by_category: Dict[str, float]
    solid_id_to_name: Dict[int, str]
    solid_id_to_category: Dict[int, str]
    ghost_pairs: List[GhostPairContribution] = None

    @property
    def direct_mask(self) -> np.ndarray:
        return self.labels == CLASS_DIRECT

    @property
    def ghost_mask(self) -> np.ndarray:
        return self.labels == CLASS_OPTICAL_GHOST

    @property
    def mechanical_mask(self) -> np.ndarray:
        return self.labels == CLASS_MECHANICAL_STRAY

    @property
    def indirect_mask(self) -> np.ndarray:
        return self.labels != CLASS_DIRECT

    @property
    def indirect_flux(self) -> float:
        return self.ghost_flux + self.mechanical_flux

    @property
    def direct_fraction(self) -> float:
        return self.direct_flux / self.total_flux if self.total_flux > 0.0 else 0.0

    @property
    def ghost_fraction(self) -> float:
        return self.ghost_flux / self.total_flux if self.total_flux > 0.0 else 0.0

    @property
    def mechanical_fraction(self) -> float:
        return self.mechanical_flux / self.total_flux if self.total_flux > 0.0 else 0.0

    @property
    def indirect_fraction(self) -> float:
        return self.indirect_flux / self.total_flux if self.total_flux > 0.0 else 0.0

    @property
    def indirect_to_direct_ratio(self) -> float:
        return self.indirect_flux / self.direct_flux if self.direct_flux > 0.0 else np.inf

    def component_mask(self, name: str) -> np.ndarray:
        """Boolean mask of indirect hits attributed to component ``name``."""
        attr = self.hits.attribution
        if name == "direct_sky_leak":
            return self.mechanical_mask & (attr.stray_solid < 0)
        if name == "multi_bounce_mirror_ghost":
            return self.ghost_mask & (attr.stray_solid < 0)
        matching_ids = [sid for sid, nm in self.solid_id_to_name.items() if nm == name]
        if not matching_ids:
            return np.zeros(len(self.labels), dtype=bool)
        return self.indirect_mask & (attr.stray_solid == matching_ids[0])

    def ghost_pair_mask(self, first_name: str, last_name: str) -> np.ndarray:
        """Boolean mask of optical ghosts matching ``first_name -> last_name``."""
        attr = self.hits.attribution
        first_ids = [sid for sid, nm in self.solid_id_to_name.items() if nm == first_name]
        last_ids = [sid for sid, nm in self.solid_id_to_name.items() if nm == last_name]
        if not first_ids or not last_ids or not hasattr(attr, "first_stray_solid"):
            return np.zeros(len(self.labels), dtype=bool)
        return (
            self.ghost_mask
            & (attr.first_stray_solid == first_ids[0])
            & (attr.stray_solid == last_ids[0])
        )

    def summary(self) -> str:
        lines = [
            f"Focal-Plane Light Attribution ({self.hits.n_detected} detected hits, "
            f"total_flux={self.total_flux:.1f}):",
            f"  Direct (nominal):    {self.direct_flux:10.1f}  ({100.0 * self.direct_fraction:6.3f}%)",
            f"  Optical ghosts:      {self.ghost_flux:10.1f}  ({100.0 * self.ghost_fraction:6.3f}%)",
            f"  Mechanical stray:    {self.mechanical_flux:10.1f}  ({100.0 * self.mechanical_fraction:6.3f}%)",
            f"  Indirect / Direct:   {self.indirect_to_direct_ratio:.4e}",
        ]
        if self.by_component:
            lines.append("  Top indirect sources:")
            for c in self.by_component[:10]:
                lines.append(
                    f"    - {c.name:28s} ({c.category:10s}): {c.weighted_flux:9.1f} "
                    f"({100.0 * c.fraction_of_indirect:5.1f}% of indirect, "
                    f"{100.0 * c.fraction_of_total:6.3f}% of total)"
                )
        if self.ghost_pairs:
            lines.append("  Top optical ghost pairs (first -> last reflection):")
            for gp in self.ghost_pairs[:8]:
                lines.append(
                    f"    - {gp.label:42s}: {gp.weighted_flux:9.1f} "
                    f"({100.0 * gp.fraction_of_ghosts:5.1f}% of ghosts, "
                    f"{100.0 * gp.fraction_of_total:6.3f}% of total)"
                )
        return "\n".join(lines)


def infer_expected_direct_bounces(train: OpticalTrain) -> int:
    """Infer nominal boundary-interaction count for a direct ray through ``train``.

    Counts 1 bounce per mirror, 2 transmissions per transmissive optic
    (``lens``, ``filter``, ``window``), and 1 final absorption/detection on the
    focal-plane detector.
    """
    n_mirrors = sum(1 for c in train.components if c.category == "mirror")
    n_trans = sum(
        1 for c in train.components if c.category in ("lens", "filter", "window")
    )
    n_det = 1 if any(c.is_detector for c in train.components) else 0
    return n_mirrors + 2 * n_trans + n_det


def classify_hits(
    hits: FocalPlaneHits,
    train: OpticalTrain,
    expected_direct_bounces: Optional[int] = None,
    use_weights: bool = False,
) -> AttributionReport:
    """Classify every detected focal-plane photon into direct, optical ghost, or mechanical stray.

    Args:
        hits: ``FocalPlaneHits`` captured with ``record_attribution=True``.
        train: The ``OpticalTrain`` used to build the simulation geometry.
        expected_direct_bounces: Expected nominal bounce count. If ``None``,
            inferred automatically from ``train`` (set to ``-1`` to disable
            bounce-count bypass/ghost checks and rely strictly on ``stray_count``).
        use_weights: If True, weight flux tallies by ``hits.weights``.
    """
    attr = hits.attribution
    if attr is None:
        raise ValueError(
            "FocalPlaneHits has no attribution data; pass record_attribution=True "
            "and solid_nominal_masks=train.solid_nominal_masks() to capture_focal_plane()."
        )

    n_det = len(hits.u_mm)
    if expected_direct_bounces is None:
        exp_bounces: Optional[int] = infer_expected_direct_bounces(train)
    elif expected_direct_bounces < 0:
        exp_bounces = None
    else:
        exp_bounces = int(expected_direct_bounces)

    solid_id_to_name: Dict[int, str] = {c.solid_id: c.name for c in train.components}
    solid_id_to_cat: Dict[int, str] = {c.solid_id: c.category for c in train.components}
    max_sid = max(solid_id_to_name.keys(), default=0)

    is_ghost_solid = np.zeros(max_sid + 1, dtype=bool)
    for c in train.components:
        if c.category in OPTICAL_GHOST_CATEGORIES:
            is_ghost_solid[c.solid_id] = True

    labels = np.full(n_det, CLASS_DIRECT, dtype=np.int8)
    w = hits.weights.astype(np.float64) if use_weights else np.ones(n_det, dtype=np.float64)

    if n_det > 0:
        is_ind = attr.stray_count > 0
        s_sid = attr.stray_solid
        s_flg = attr.stray_flags

        # Default all stray_count > 0 hits to mechanical stray, then promote specular optical ghosts
        labels[is_ind] = CLASS_MECHANICAL_STRAY
        valid_sid = is_ind & (s_sid >= 0) & (s_sid <= max_sid)
        if np.any(valid_sid):
            ghost_cand = np.zeros(n_det, dtype=bool)
            ghost_cand[valid_sid] = is_ghost_solid[s_sid[valid_sid]]
            is_spec_ghost = ghost_cand & ((s_flg & np.uint32(REFLECT_SPECULAR)) != 0)
            labels[is_spec_ghost] = CLASS_OPTICAL_GHOST

        # Check stray_count == 0 anomalies (unbaffled direct sky leaks or extra bounces)
        if exp_bounces is not None:
            nom_zero = ~is_ind
            bypass = nom_zero & (attr.bounce_count < np.uint32(exp_bounces))
            extra_bounce = nom_zero & (attr.bounce_count > np.uint32(exp_bounces))
            labels[bypass] = CLASS_MECHANICAL_STRAY
            labels[extra_bounce] = CLASS_OPTICAL_GHOST

    total_flux = float(np.sum(w))
    direct_flux = float(np.sum(w[labels == CLASS_DIRECT]))
    ghost_flux = float(np.sum(w[labels == CLASS_OPTICAL_GHOST]))
    mech_flux = float(np.sum(w[labels == CLASS_MECHANICAL_STRAY]))
    indirect_flux = ghost_flux + mech_flux

    # Per-component & per-category breakdown of indirect light
    by_comp: List[ComponentContribution] = []
    by_cat: Dict[str, float] = {}

    if n_det > 0 and indirect_flux > 0.0:
        ind_mask = labels != CLASS_DIRECT
        # Synthetic IDs: -1 for direct_sky_leak, -2 for multi_bounce_mirror_ghost
        eff_sid = attr.stray_solid.copy()
        eff_sid[(labels == CLASS_MECHANICAL_STRAY) & (attr.stray_solid < 0)] = -1
        eff_sid[(labels == CLASS_OPTICAL_GHOST) & (attr.stray_solid < 0)] = -2

        uniq_sids = np.unique(eff_sid[ind_mask])
        for sid in uniq_sids:
            sid_i = int(sid)
            m = ind_mask & (eff_sid == sid_i)
            cnt = int(np.sum(m))
            flx = float(np.sum(w[m]))
            if sid_i == -1:
                cname, ccat = "direct_sky_leak", "leak"
            elif sid_i == -2:
                cname, ccat = "multi_bounce_mirror_ghost", "ghost"
            else:
                cname = solid_id_to_name.get(sid_i, f"solid_{sid_i}")
                ccat = solid_id_to_cat.get(sid_i, "unknown")

            by_comp.append(
                ComponentContribution(
                    name=cname,
                    solid_id=sid_i,
                    category=ccat,
                    count=cnt,
                    weighted_flux=flx,
                    fraction_of_total=flx / total_flux if total_flux > 0.0 else 0.0,
                    fraction_of_indirect=flx / indirect_flux if indirect_flux > 0.0 else 0.0,
                )
            )
            by_cat[ccat] = by_cat.get(ccat, 0.0) + flx

        by_comp.sort(key=lambda c: c.weighted_flux, reverse=True)

    # Ghost-pair breakdown (first_stray_solid -> stray_solid) for optical ghosts
    ghost_pairs: List[GhostPairContribution] = []
    if n_det > 0 and ghost_flux > 0.0 and hasattr(attr, "first_stray_solid"):
        g_mask = (labels == CLASS_OPTICAL_GHOST) & (attr.stray_solid >= 0) & (attr.first_stray_solid >= 0)
        if np.any(g_mask):
            fs = attr.first_stray_solid[g_mask].astype(np.int64)
            ls = attr.stray_solid[g_mask].astype(np.int64)
            gw = w[g_mask]
            # Pack (first_id, last_id) into 64-bit keys for fast grouping
            keys = (fs << 32) | (ls & 0xFFFFFFFF)
            uniq_keys, inv = np.unique(keys, return_inverse=True)
            for idx_k, k in enumerate(uniq_keys):
                m_k = inv == idx_k
                f_id = int(k >> 32)
                l_id = int(k & 0xFFFFFFFF)
                flx = float(np.sum(gw[m_k]))
                ghost_pairs.append(
                    GhostPairContribution(
                        first_name=solid_id_to_name.get(f_id, f"solid_{f_id}"),
                        last_name=solid_id_to_name.get(l_id, f"solid_{l_id}"),
                        first_solid_id=f_id,
                        last_solid_id=l_id,
                        count=int(np.sum(m_k)),
                        weighted_flux=flx,
                        fraction_of_total=flx / total_flux if total_flux > 0.0 else 0.0,
                        fraction_of_ghosts=flx / ghost_flux if ghost_flux > 0.0 else 0.0,
                    )
                )
            ghost_pairs.sort(key=lambda g: g.weighted_flux, reverse=True)

    return AttributionReport(
        hits=hits,
        labels=labels,
        expected_direct_bounces=exp_bounces,
        total_flux=total_flux,
        direct_flux=direct_flux,
        ghost_flux=ghost_flux,
        mechanical_flux=mech_flux,
        by_component=by_comp,
        by_category=by_cat,
        solid_id_to_name=solid_id_to_name,
        solid_id_to_category=solid_id_to_cat,
        ghost_pairs=ghost_pairs,
    )


def decompose_focal_plane(
    report: AttributionReport,
    width_mm: float = 23.5,
    height_mm: float = 15.7,
    shape: Tuple[int, int] = (256, 384),
    top_n_components: int = 4,
    use_weights: bool = False,
) -> Dict[str, FocalPlaneImage]:
    """Bin focal-plane hits into total, direct, indirect, ghost, mechanical, contrast, and per-component images."""
    hits = report.hits

    def _bin(mask: Optional[np.ndarray]) -> FocalPlaneImage:
        sub = hits if mask is None else hits.subset(mask)
        return bin_hits_to_image(
            sub,
            width_mm=width_mm,
            height_mm=height_mm,
            shape=shape,
            use_weights=use_weights,
        )

    img_total = _bin(None)
    img_direct = _bin(report.direct_mask)
    img_indirect = _bin(report.indirect_mask)
    img_ghost = _bin(report.ghost_mask)
    img_mech = _bin(report.mechanical_mask)

    # Indirect-to-direct contrast ratio map
    eps = max(float(np.max(img_direct.data)) * 1e-6, 1e-9)
    ratio = np.where(
        img_direct.data > 0.0,
        img_indirect.data / (img_direct.data + eps),
        np.where(img_indirect.data > 0.0, np.nan, 0.0),
    ).astype(np.float32)
    img_contrast = FocalPlaneImage(
        data=ratio,
        u_edges_mm=img_total.u_edges_mm,
        v_edges_mm=img_total.v_edges_mm,
        pixel_size_u_um=img_total.pixel_size_u_um,
        pixel_size_v_um=img_total.pixel_size_v_um,
        n_hits_in_frame=img_indirect.n_hits_in_frame,
    )

    out: Dict[str, FocalPlaneImage] = {
        "total": img_total,
        "direct": img_direct,
        "indirect": img_indirect,
        "optical_ghost": img_ghost,
        "mechanical_stray": img_mech,
        "contrast_ratio": img_contrast,
    }

    for comp in report.by_component[: max(0, int(top_n_components))]:
        out[f"comp:{comp.name}"] = _bin(report.component_mask(comp.name))

    return out


def replay_focal_plane_roi(
    sim: Simulation,
    photons_beg,
    report: AttributionReport,
    u_range_mm: Optional[Tuple[float, float]] = None,
    v_range_mm: Optional[Tuple[float, float]] = None,
    kind: str = "indirect",
    component_name: Optional[str] = None,
    max_tracks: int = 25,
    max_steps: int = 100,
    use_weights: bool = False,
    seed: int = 0,
) -> List:
    """Deterministically replay 3D ray tracks for selected focal-plane hits via Philox RNG."""
    hits = report.hits
    if hits.photon_indices is None:
        raise ValueError("FocalPlaneHits has no photon_indices for replay.")

    kind_l = kind.lower()
    if kind_l == "direct":
        mask = report.direct_mask.copy()
    elif kind_l == "indirect":
        mask = report.indirect_mask.copy()
    elif kind_l in ("ghost", "optical_ghost"):
        mask = report.ghost_mask.copy()
    elif kind_l in ("mechanical", "mechanical_stray"):
        mask = report.mechanical_mask.copy()
    elif kind_l == "all":
        mask = np.ones(len(report.labels), dtype=bool)
    else:
        raise ValueError(f"Unknown replay kind: {kind!r}")

    if component_name is not None:
        mask &= report.component_mask(component_name)
    if u_range_mm is not None:
        mask &= (hits.u_mm >= u_range_mm[0]) & (hits.u_mm <= u_range_mm[1])
    if v_range_mm is not None:
        mask &= (hits.v_mm >= v_range_mm[0]) & (hits.v_mm <= v_range_mm[1])

    sel = np.nonzero(mask)[0]
    if len(sel) == 0:
        return []

    if len(sel) > max_tracks:
        rng = np.random.default_rng(seed)
        sel = rng.choice(sel, size=max_tracks, replace=False)
        sel.sort()

    orig_indices = hits.photon_indices[sel]
    return sim.replay_tracks(
        photons_beg,
        orig_indices,
        max_steps=max_steps,
        use_weights=use_weights,
        photon_id_offset=hits.photon_id_offset,
    )


def plot_attribution_decomposition(
    report: AttributionReport,
    path: Union[str, Path],
    width_mm: float = 23.5,
    height_mm: float = 15.7,
    shape: Tuple[int, int] = (200, 300),
    top_n_components: int = 3,
    stretch: str = "asinh",
    use_weights: bool = False,
    title: Optional[str] = None,
    dpi: int = 160,
) -> Path:
    """Render side-by-side total, direct, indirect, contrast, and top-component focal-plane maps."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    imgs = decompose_focal_plane(
        report,
        width_mm=width_mm,
        height_mm=height_mm,
        shape=shape,
        top_n_components=top_n_components,
        use_weights=use_weights,
    )

    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.2))
    vmax_shared = max(float(np.max(imgs["total"].data)), 1e-9)

    # Row 0: Total, Direct, Indirect, Log10(Indirect / Direct)
    row0_specs = [
        ("total", f"Total ({report.total_flux:.0f})", vmax_shared, "inferno"),
        (
            "direct",
            f"Direct ({100.0 * report.direct_fraction:.2f}%)",
            vmax_shared,
            "inferno",
        ),
        (
            "indirect",
            f"Indirect ({100.0 * report.indirect_fraction:.2f}%)",
            max(float(np.max(imgs["indirect"].data)), 1e-9),
            "magma",
        ),
    ]
    for idx, (key, ttl, vm, cmap) in enumerate(row0_specs):
        ax = axes[0, idx]
        fp = imgs[key]
        disp = stretch_image(fp.data, mode=stretch, vmin=0.0, vmax=vm, asinh_a=0.02)
        ax.imshow(disp, origin="lower", extent=fp.extent_mm, cmap=cmap, aspect="equal")
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("u (mm)")
        if idx == 0:
            ax.set_ylabel("v (mm)")

    # Contrast map: log10(indirect / direct)
    ax_c = axes[0, 3]
    ratio = imgs["contrast_ratio"].data
    with np.errstate(divide="ignore", invalid="ignore"):
        log_r = np.where(np.isfinite(ratio) & (ratio > 0.0), np.log10(ratio), np.nan)
    im_c = ax_c.imshow(
        log_r,
        origin="lower",
        extent=imgs["contrast_ratio"].extent_mm,
        cmap="viridis",
        vmin=-4.0,
        vmax=0.0,
        aspect="equal",
    )
    ax_c.set_title("log10(Indirect / Direct)", fontsize=10)
    ax_c.set_xlabel("u (mm)")
    fig.colorbar(im_c, ax=ax_c, fraction=0.046, pad=0.04)

    # Row 1: Top-3 individual components + summary bar chart
    top_comps = report.by_component[:3]
    for idx in range(3):
        ax = axes[1, idx]
        if idx < len(top_comps):
            c = top_comps[idx]
            fp = imgs[f"comp:{c.name}"]
            vm = max(float(np.max(fp.data)), 1e-9)
            disp = stretch_image(fp.data, mode=stretch, vmin=0.0, vmax=vm, asinh_a=0.05)
            ax.imshow(disp, origin="lower", extent=fp.extent_mm, cmap="plasma", aspect="equal")
            ax.set_title(
                f"{c.name}\n({100.0 * c.fraction_of_indirect:.1f}% of indirect)",
                fontsize=9.5,
            )
            ax.set_xlabel("u (mm)")
            if idx == 0:
                ax.set_ylabel("v (mm)")
        else:
            ax.axis("off")

    # Component budget bar chart
    ax_bar = axes[1, 3]
    bar_comps = report.by_component[:8]
    if bar_comps:
        names = [c.name for c in bar_comps][::-1]
        pcts = [100.0 * c.fraction_of_indirect for c in bar_comps][::-1]
        colors = [
            CATEGORY_STYLES.get(c.category, ("#64748b", 1.0))[0] for c in bar_comps
        ][::-1]
        ax_bar.barh(names, pcts, color=colors, edgecolor="#1e293b", lw=0.6)
        ax_bar.set_xlabel("% of Indirect Light")
        ax_bar.set_title("Indirect Light Budget", fontsize=10)
        ax_bar.tick_params(axis="y", labelsize=8)
        ax_bar.grid(True, axis="x", alpha=0.25)
    else:
        ax_bar.text(0.5, 0.5, "No indirect light detected", ha="center", va="center")
        ax_bar.axis("off")

    if title:
        fig.suptitle(title, fontsize=12.5, fontweight="bold")
    else:
        fig.suptitle(
            f"Focal-Plane Attribution — Direct {100.0 * report.direct_fraction:.2f}% | "
            f"Ghosts {100.0 * report.ghost_fraction:.2f}% | "
            f"Mechanical Stray {100.0 * report.mechanical_fraction:.2f}%",
            fontsize=12,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_stray_light_origins_3d(
    report: AttributionReport,
    train: OpticalTrain,
    cfg: Quattro200PConfig,
    path: Union[str, Path],
    replay_tracks: Optional[Sequence] = None,
    max_scatter_points: int = 8000,
    seed: int = 0,
    title: Optional[str] = None,
    dpi: int = 160,
) -> Path:
    """Visualize physical 3D origins of indirect light on the OTA & optional replayed ray tracks."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    attr = report.hits.attribution
    ind_mask = report.indirect_mask & (attr.stray_solid >= 0)
    pos = attr.stray_pos[ind_mask]
    sids = attr.stray_solid[ind_mask]

    if len(pos) > max_scatter_points:
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(pos), size=max_scatter_points, replace=False)
        pos_s = pos[keep]
        sids_s = sids[keep]
    else:
        pos_s = pos
        sids_s = sids

    fig = plt.figure(figsize=(17.0, 6.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.15, 0.9])
    ax_xz = fig.add_subplot(gs[0, 0])
    ax_3d = fig.add_subplot(gs[0, 1], projection="3d")
    ax_hist = fig.add_subplot(gs[0, 2])

    # Panel 1: XZ cutaway with stray-light scatter origins + replayed tracks
    for rec in train.components:
        segs = _slice_triangles_plane_y0(train.world_triangles(rec.name))
        if not segs:
            continue
        color, _ = CATEGORY_STYLES.get(rec.category, ("#64748b", 1.0))
        lc = LineCollection(segs, colors=color, linewidths=1.1, alpha=0.55)
        ax_xz.add_collection(lc)

    # Group scatter points by category for clear legend
    cat_of_point = np.array(
        [report.solid_id_to_category.get(int(s), "unknown") for s in sids_s]
    )
    uniq_cats = sorted(set(cat_of_point.tolist()))
    cat_palette = {
        "tube": "#ef4444",
        "hood": "#f43f5e",
        "baffle": "#f59e0b",
        "focuser": "#a855f7",
        "efw": "#8b5cf6",
        "camera": "#dc2626",
        "spider": "#22c55e",
        "mirror": "#38bdf8",
        "lens": "#06b6d4",
        "filter": "#c084fc",
        "window": "#67e8f9",
        "mechanical": "#f97316",
        "detector": "#ec4899",
    }

    for cat in uniq_cats:
        m = cat_of_point == cat
        col = cat_palette.get(cat, "#94a3b8")
        ax_xz.scatter(
            pos_s[m, 2], pos_s[m, 0], s=6, alpha=0.55, color=col, label=cat, zorder=4
        )
        ax_3d.scatter(
            pos_s[m, 2], pos_s[m, 0], pos_s[m, 1], s=5, alpha=0.45, color=col, label=cat
        )

    # Optional replayed 3D stray-light ray tracks
    if replay_tracks:
        for trk in replay_tracks:
            pts = np.asarray(trk.pos, dtype=np.float64)
            if len(pts) >= 2:
                ax_xz.plot(pts[:, 2], pts[:, 0], color="#fde047", lw=0.85, alpha=0.75, zorder=5)
                ax_3d.plot(
                    pts[:, 2], pts[:, 0], pts[:, 1], color="#fde047", lw=0.85, alpha=0.75
                )

    lo, hi = train.bounds()
    ax_xz.set_xlim(lo[2] - 20.0, hi[2] + 20.0)
    ax_xz.set_ylim(lo[0] - 20.0, hi[0] + 25.0)
    ax_xz.set_aspect("equal", adjustable="box")
    ax_xz.set_xlabel("Optical Axis z (mm)")
    ax_xz.set_ylabel("Focuser Axis x (mm)")
    ax_xz.set_title("XZ Cutaway — Physical Stray-Light Origins")
    ax_xz.set_facecolor("#0f172a")
    ax_xz.grid(True, alpha=0.2, color="#94a3b8")
    if uniq_cats:
        ax_xz.legend(loc="upper left", fontsize=8, framealpha=0.85)

    # Panel 2: 3D wireframe of OTA tube + stray origin cloud
    r_tube = 0.5 * cfg.tube_inner_diameter
    phi = np.linspace(0.0, 2.0 * np.pi, 40)
    z_rings = [cfg.tube_z_min, 0.0, cfg.z_secondary, cfg.tube_z_max]
    if cfg.include_tube and cfg.include_lens_hood:
        z_rings.append(cfg.lens_hood_z_max)
    for z_ring in z_rings:
        ax_3d.plot(
            np.full_like(phi, z_ring),
            r_tube * np.cos(phi),
            r_tube * np.sin(phi),
            color="#64748b",
            lw=0.6,
            alpha=0.35,
        )
    ax_3d.set_xlabel("z (mm)")
    ax_3d.set_ylabel("x (mm)")
    ax_3d.set_zlabel("y (mm)")
    ax_3d.set_title("3D Origin Cloud & Replayed Tracks")
    ax_3d.view_init(elev=20, azim=-55)

    # Panel 3: Axial z-distribution stacked by category
    if len(pos) > 0:
        all_cats = np.array(
            [report.solid_id_to_category.get(int(s), "unknown") for s in sids]
        )
        cat_list = sorted(set(all_cats.tolist()))
        z_arrays = [pos[all_cats == c, 2] for c in cat_list]
        cols = [cat_palette.get(c, "#94a3b8") for c in cat_list]
        bins = np.linspace(cfg.tube_z_min - 10.0, cfg.lens_hood_z_max + 10.0, 50)
        ax_hist.hist(z_arrays, bins=bins, stacked=True, color=cols, label=cat_list, alpha=0.85)
        ax_hist.axvline(0.0, color="#38bdf8", ls="--", lw=1.0, label="Primary (z=0)")
        ax_hist.axvline(
            cfg.z_secondary, color="#f97316", ls="--", lw=1.0, label=f"Secondary (z={cfg.z_secondary:.0f})"
        )
        ax_hist.set_xlabel("Axial Position z (mm)")
        ax_hist.set_ylabel("Indirect Hit Count")
        ax_hist.set_title("Axial Stray-Light Origin Profile")
        ax_hist.legend(fontsize=7.5, loc="upper left")
        ax_hist.grid(True, alpha=0.25)
    else:
        ax_hist.text(0.5, 0.5, "No surface-localized\nindirect hits", ha="center", va="center")
        ax_hist.axis("off")

    if title:
        fig.suptitle(title, fontsize=12.5, fontweight="bold")
    else:
        fig.suptitle(
            f"Physical Stray-Light & Ghost Origin Mapping ({len(pos)} localized hits)",
            fontsize=12,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path
