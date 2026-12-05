"""Composable OpticalTrain assembly managing Chroma Solids, Detectors, and attribution."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from chroma.detector import Detector
from chroma.geometry import Material, Solid
from chroma.loader import create_geometry_from_obj

from telescope_sim.geometry.transforms import RigidTransform
from telescope_sim.optics.materials import DEFAULT_WAVELENGTHS, vacuum_lossless


@dataclass
class ComponentRecord:
    """Metadata for a single Solid registered in an OpticalTrain."""

    name: str
    solid_id: int
    category: str
    solid: Solid
    transform: RigidTransform
    nominal_mask: int = 0
    is_detector: bool = False
    channel_index: Optional[int] = None


class OpticalTrain:
    """Composable telescope optical & mechanical assembly backed by Chroma Detector.

    Tracks named components, their rigid transforms, categories (mirror, lens,
    baffle, tube, spider, focuser, detector, ...), and bitmasks for Chroma's
    GPU path/stray-light attribution.
    """

    def __init__(
        self,
        ambient_material: Optional[Material] = None,
        wavelengths: Optional[np.ndarray] = None,
    ):
        self.wavelengths = (
            DEFAULT_WAVELENGTHS
            if wavelengths is None
            else np.asarray(wavelengths, dtype=np.float32)
        )
        self.ambient_material = (
            vacuum_lossless(self.wavelengths)
            if ambient_material is None
            else ambient_material
        )
        self.detector = Detector(self.ambient_material)
        self.components: List[ComponentRecord] = []
        self._by_name: Dict[str, ComponentRecord] = {}
        self._built_geometry: Optional[Detector] = None

    def add_component(
        self,
        name: str,
        solid: Solid,
        transform: Optional[RigidTransform] = None,
        rotation: Optional[np.ndarray] = None,
        displacement: Optional[np.ndarray] = None,
        nominal_mask: int = 0,
        is_detector: bool = False,
        channel_type: Optional[int] = None,
        category: str = "mechanical",
    ) -> ComponentRecord:
        """Add a named Solid (or detector PMT) to the optical train."""
        if name in self._by_name:
            raise ValueError(f"Duplicate component name: {name!r}")

        if transform is None:
            transform = RigidTransform.from_parts(rotation=rotation, translation=displacement)
        rot, disp = transform.as_chroma()

        if is_detector:
            info = self.detector.add_pmt(
                solid, rotation=rot, displacement=disp, channel_type=channel_type
            )
            solid_id = info["solid_id"]
            ch_idx = info["channel_index"]
        else:
            solid_id = self.detector.add_solid(solid, rotation=rot, displacement=disp)
            ch_idx = None

        rec = ComponentRecord(
            name=name,
            solid_id=solid_id,
            category=category,
            solid=solid,
            transform=transform,
            nominal_mask=int(nominal_mask),
            is_detector=is_detector,
            channel_index=ch_idx,
        )
        self.components.append(rec)
        self._by_name[name] = rec
        self._built_geometry = None
        return rec

    def get(self, name: str) -> ComponentRecord:
        return self._by_name[name]

    def get_solid_id(self, name: str) -> int:
        return self._by_name[name].solid_id

    def solid_nominal_masks(self) -> np.ndarray:
        """Return uint32 array of nominal interaction masks per solid_id."""
        masks = np.zeros(len(self.detector.solids), dtype=np.uint32)
        for rec in self.components:
            masks[rec.solid_id] = np.uint32(rec.nominal_mask)
        return masks

    def build(self, update_bvh_cache: bool = False) -> Detector:
        """Flatten the geometry and build the Chroma SAH BVH."""
        if self._built_geometry is None:
            self._built_geometry = create_geometry_from_obj(
                self.detector, update_bvh_cache=update_bvh_cache
            )
        return self._built_geometry

    def world_triangles(self, name: str) -> np.ndarray:
        """Return world-space triangle vertices of shape ``(N, 3, 3)`` for a component."""
        rec = self._by_name[name]
        verts_w = rec.transform.apply_points(rec.solid.mesh.vertices)
        return verts_w[rec.solid.mesh.triangles]

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(min_xyz, max_xyz)`` across all registered components."""
        mins, maxs = [], []
        for rec in self.components:
            vw = rec.transform.apply_points(rec.solid.mesh.vertices)
            mins.append(vw.min(axis=0))
            maxs.append(vw.max(axis=0))
        return np.min(mins, axis=0), np.max(maxs, axis=0)

    def summary(self) -> str:
        lines = ["OpticalTrain summary:"]
        total_tris = 0
        for rec in self.components:
            nt = len(rec.solid.mesh.triangles)
            total_tris += nt
            det_tag = f" [DET ch={rec.channel_index}]" if rec.is_detector else ""
            lines.append(
                f"  [{rec.solid_id:2d}] {rec.name:28s} ({rec.category:10s}) "
                f"{nt:6d} tris{det_tag}"
            )
        lo, hi = self.bounds()
        lines.append(
            f"Total: {len(self.components)} solids, {total_tris} triangles; "
            f"bounds X=[{lo[0]:.1f}, {hi[0]:.1f}], Y=[{lo[1]:.1f}, {hi[1]:.1f}], "
            f"Z=[{lo[2]:.1f}, {hi[2]:.1f}] mm"
        )
        return "\n".join(lines)
