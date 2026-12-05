"""Focal-plane 2D binning, image stretches (linear/log/asinh), and PNG/FITS export."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

from telescope_sim.sources.illumination import FocalPlaneHits


@dataclass
class FocalPlaneImage:
    """2D binned focal-plane image with physical coordinate metadata."""

    data: np.ndarray          # shape (ny, nx) where y=v, x=u
    u_edges_mm: np.ndarray    # length nx + 1
    v_edges_mm: np.ndarray    # length ny + 1
    pixel_size_u_um: float
    pixel_size_v_um: float
    n_hits_in_frame: int

    @property
    def extent_mm(self) -> Tuple[float, float, float, float]:
        return (
            float(self.u_edges_mm[0]),
            float(self.u_edges_mm[-1]),
            float(self.v_edges_mm[0]),
            float(self.v_edges_mm[-1]),
        )


def bin_hits_to_image(
    hits: FocalPlaneHits,
    width_mm: float = 23.5,
    height_mm: float = 15.7,
    shape: Optional[Tuple[int, int]] = None,
    pixel_size_um: Optional[float] = None,
    center_uv_mm: Tuple[float, float] = (0.0, 0.0),
    use_weights: bool = False,
) -> FocalPlaneImage:
    """Bin focal-plane photon hits into a 2D image array ``(ny, nx)``.

    Specify either ``shape=(ny, nx)`` or ``pixel_size_um`` (e.g. ``3.76`` for
    native IMX571 pixels). Defaults to ``shape=(342, 512)`` if neither is set.
    """
    if shape is not None and pixel_size_um is not None:
        raise ValueError("Specify either shape or pixel_size_um, not both")
    if shape is None:
        if pixel_size_um is not None:
            px_mm = float(pixel_size_um) * 1e-3
            nx = max(1, int(round(width_mm / px_mm)))
            ny = max(1, int(round(height_mm / px_mm)))
        else:
            ny, nx = 342, 512
    else:
        ny, nx = int(shape[0]), int(shape[1])

    cu, cv = float(center_uv_mm[0]), float(center_uv_mm[1])
    u_edges = np.linspace(cu - 0.5 * width_mm, cu + 0.5 * width_mm, nx + 1)
    v_edges = np.linspace(cv - 0.5 * height_mm, cv + 0.5 * height_mm, ny + 1)

    w = hits.weights if use_weights else None
    hist, _, _ = np.histogram2d(hits.v_mm, hits.u_mm, bins=[v_edges, u_edges], weights=w)

    in_frame = (
        (hits.u_mm >= u_edges[0])
        & (hits.u_mm <= u_edges[-1])
        & (hits.v_mm >= v_edges[0])
        & (hits.v_mm <= v_edges[-1])
    )
    return FocalPlaneImage(
        data=hist.astype(np.float32),
        u_edges_mm=u_edges,
        v_edges_mm=v_edges,
        pixel_size_u_um=float((u_edges[1] - u_edges[0]) * 1e3),
        pixel_size_v_um=float((v_edges[1] - v_edges[0]) * 1e3),
        n_hits_in_frame=int(np.sum(in_frame)),
    )


def bin_hits_to_sensor(
    hits: FocalPlaneHits,
    camera: Optional[object] = None,
    binning: int = 1,
    use_weights: bool = False,
) -> FocalPlaneImage:
    """Bin detected sensor hits onto the IMX571 pixel array (native 6248x4176 or binned).

    Args:
        hits: ``FocalPlaneHits`` from ``capture_focal_plane``.
        camera: Optional ``ASI2600MMConfig`` (defaults to 23.5x15.7 mm, 6248x4176 px).
        binning: Integer pixel binning factor (``1`` = native 3.76 um 6248x4176,
            ``12`` = ~520x348 fast stray-light/flat map, ``24`` = ~260x174, etc.).
        use_weights: If True, accumulate photon ``weights`` (for Russian-roulette
            weighted ghost/stray runs).
    """
    b = max(1, int(binning))
    width_mm = float(getattr(camera, "sensor_width_mm", 23.5))
    height_mm = float(getattr(camera, "sensor_height_mm", 15.7))
    nx_full = int(getattr(camera, "n_pixels_u", 6248))
    ny_full = int(getattr(camera, "n_pixels_v", 4176))
    nx = max(1, nx_full // b)
    ny = max(1, ny_full // b)
    return bin_hits_to_image(
        hits,
        width_mm=width_mm,
        height_mm=height_mm,
        shape=(ny, nx),
        use_weights=use_weights,
    )


def bin_hits_to_roi(
    hits: FocalPlaneHits,
    center_uv_mm: Tuple[float, float] = (0.0, 0.0),
    roi_pixels: int = 128,
    pixel_size_um: float = 3.76,
    use_weights: bool = False,
) -> FocalPlaneImage:
    """Bin hits into a full-resolution (e.g. 3.76 um) cropped ROI around a star."""
    n_px = max(2, int(roi_pixels))
    span_mm = n_px * float(pixel_size_um) * 1e-3
    return bin_hits_to_image(
        hits,
        width_mm=span_mm,
        height_mm=span_mm,
        shape=(n_px, n_px),
        center_uv_mm=center_uv_mm,
        use_weights=use_weights,
    )


def bin_attribution_to_sensor(
    report: object,
    camera: Optional[object] = None,
    binning: int = 12,
    use_weights: bool = False,
) -> Dict[str, FocalPlaneImage]:
    """Bin an ``AttributionReport`` onto a shared sensor pixel grid by light class.

    Returns a dict with keys ``"total"``, ``"direct"``, ``"indirect"``,
    ``"ghost"``, and ``"mechanical"``.
    """
    hits = report.hits
    return {
        "total": bin_hits_to_sensor(hits, camera=camera, binning=binning, use_weights=use_weights),
        "direct": bin_hits_to_sensor(
            hits.subset(report.direct_mask), camera=camera, binning=binning, use_weights=use_weights
        ),
        "indirect": bin_hits_to_sensor(
            hits.subset(report.indirect_mask), camera=camera, binning=binning, use_weights=use_weights
        ),
        "ghost": bin_hits_to_sensor(
            hits.subset(report.ghost_mask), camera=camera, binning=binning, use_weights=use_weights
        ),
        "mechanical": bin_hits_to_sensor(
            hits.subset(report.mechanical_mask), camera=camera, binning=binning, use_weights=use_weights
        ),
    }


def stretch_image(
    img: np.ndarray,
    mode: str = "asinh",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    asinh_a: float = 0.02,
    log_a: float = 1000.0,
) -> np.ndarray:
    """Apply astronomical image stretch (``linear``, ``log``, ``asinh``, ``sqrt``) -> ``[0, 1]``."""
    arr = np.asarray(img, dtype=np.float64)
    lo = float(np.min(arr)) if vmin is None else float(vmin)
    hi = float(np.max(arr)) if vmax is None else float(vmax)
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)

    x = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    mode_l = mode.lower()
    if mode_l == "linear":
        out = x
    elif mode_l == "sqrt":
        out = np.sqrt(x)
    elif mode_l == "log":
        out = np.log1p(log_a * x) / np.log1p(log_a)
    elif mode_l == "asinh":
        out = np.arcsinh(x / asinh_a) / np.arcsinh(1.0 / asinh_a)
    else:
        raise ValueError(f"Unknown stretch mode: {mode!r}")
    return out.astype(np.float32)


def save_png(
    fp_img: Union[FocalPlaneImage, np.ndarray],
    path: Union[str, Path],
    stretch: str = "asinh",
    cmap: str = "inferno",
    title: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    asinh_a: float = 0.015,
    log_a: float = 1000.0,
    dpi: int = 160,
) -> Path:
    """Render a focal-plane image to PNG with physical axes and stretch."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(fp_img, FocalPlaneImage):
        raw = fp_img.data
        extent = fp_img.extent_mm
        xlabel, ylabel = "Focal Plane u (mm)", "Focal Plane v (mm)"
    else:
        raw = np.asarray(fp_img)
        extent = None
        xlabel, ylabel = "X (px)", "Y (px)"

    disp = stretch_image(raw, mode=stretch, vmin=vmin, vmax=vmax, asinh_a=asinh_a, log_a=log_a)

    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    im = ax.imshow(
        disp,
        origin="lower",
        extent=extent,
        cmap=cmap,
        aspect="equal",
        interpolation="nearest",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"Normalized Intensity ({stretch} stretch)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def save_fits(
    fp_img: FocalPlaneImage,
    path: Union[str, Path],
    metadata: Optional[Dict[str, Union[str, float, int]]] = None,
) -> Path:
    """Export a ``FocalPlaneImage`` as a standard float32 FITS file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    hdu = fits.PrimaryHDU(data=fp_img.data.astype(np.float32))
    hdr = hdu.header
    hdr["PIXSZU"] = (round(fp_img.pixel_size_u_um, 4), "Pixel size along u (um)")
    hdr["PIXSZV"] = (round(fp_img.pixel_size_v_um, 4), "Pixel size along v (um)")
    hdr["NHITS"] = (fp_img.n_hits_in_frame, "Detected photon hits in frame")
    hdr["UMIN"] = (round(float(fp_img.u_edges_mm[0]), 4), "Minimum u (mm)")
    hdr["UMAX"] = (round(float(fp_img.u_edges_mm[-1]), 4), "Maximum u (mm)")
    hdr["VMIN"] = (round(float(fp_img.v_edges_mm[0]), 4), "Minimum v (mm)")
    hdr["VMAX"] = (round(float(fp_img.v_edges_mm[-1]), 4), "Maximum v (mm)")
    if metadata:
        for k, v in metadata.items():
            hdr[k[:8].upper()] = v
    hdu.writeto(out_path, overwrite=True)
    return out_path
