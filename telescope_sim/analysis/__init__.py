"""Focal-plane imaging, optical diagnostics, diffraction PSF, and 3D visualization."""

from telescope_sim.analysis.diagnostics import (
    SpotMetrics,
    ThroughFocusResult,
    VignettingResult,
    analyze_spot,
    flat_field_vignetting,
    plot_spot_diagram_grid,
    plot_through_focus,
    plot_vignetting,
    spot_diagram_sweep,
    through_focus_sweep,
)
from telescope_sim.analysis.imaging import (
    FocalPlaneImage,
    bin_hits_to_image,
    save_fits,
    save_png,
    stretch_image,
)
from telescope_sim.analysis.psf import (
    DiffractionPSF,
    compute_broadband_diffraction_psf,
    compute_diffraction_psf,
    convolve_focal_plane_with_psf,
    convolve_with_seeing,
    plot_diffraction_psf,
)
from telescope_sim.analysis.visualize import (
    export_web_viewer_html,
    launch_chroma_viewer,
    plot_ota_cutaway,
    trace_fan_rays,
)

__all__ = [
    "FocalPlaneImage",
    "bin_hits_to_image",
    "stretch_image",
    "save_png",
    "save_fits",
    "SpotMetrics",
    "ThroughFocusResult",
    "VignettingResult",
    "analyze_spot",
    "spot_diagram_sweep",
    "plot_spot_diagram_grid",
    "through_focus_sweep",
    "plot_through_focus",
    "flat_field_vignetting",
    "plot_vignetting",
    "DiffractionPSF",
    "compute_broadband_diffraction_psf",
    "compute_diffraction_psf",
    "convolve_focal_plane_with_psf",
    "convolve_with_seeing",
    "plot_diffraction_psf",
    "launch_chroma_viewer",
    "trace_fan_rays",
    "plot_ota_cutaway",
    "export_web_viewer_html",
]
