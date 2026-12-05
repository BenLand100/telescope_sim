"""Rigid-body transformation helpers matching Chroma's add_solid conventions.

Chroma applies ``v_world = R @ v_local + t`` (implemented as
``np.inner(vertices, rotation) + displacement`` in ``Geometry.flatten()``).
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np


def rotation_x(angle_rad: float) -> np.ndarray:
    """Right-handed rotation matrix about the +x axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array(
        [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
        dtype=np.float32,
    )


def rotation_y(angle_rad: float) -> np.ndarray:
    """Right-handed rotation matrix about the +y axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        dtype=np.float32,
    )


def rotation_z(angle_rad: float) -> np.ndarray:
    """Right-handed rotation matrix about the +z axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def rotation_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rodrigues rotation matrix about an arbitrary unit axis."""
    ax = np.asarray(axis, dtype=np.float64).reshape(3)
    norm = np.linalg.norm(ax)
    if norm <= 0.0:
        raise ValueError("rotation axis must be non-zero")
    ux, uy, uz = ax / norm
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    oc = 1.0 - c
    return np.array(
        [
            [c + ux * ux * oc, ux * uy * oc - uz * s, ux * uz * oc + uy * s],
            [uy * ux * oc + uz * s, c + uy * uy * oc, uy * uz * oc - ux * s],
            [uz * ux * oc - uy * s, uz * uy * oc + ux * s, c + uz * uz * oc],
        ],
        dtype=np.float32,
    )


@dataclass(frozen=True)
class RigidTransform:
    """Composable rigid-body transform: ``p_world = rotation @ p_local + translation``."""

    rotation: np.ndarray
    translation: np.ndarray

    @classmethod
    def identity(cls) -> "RigidTransform":
        return cls(
            rotation=np.eye(3, dtype=np.float32),
            translation=np.zeros(3, dtype=np.float32),
        )

    @classmethod
    def from_parts(
        cls,
        rotation: np.ndarray = None,
        translation: np.ndarray = None,
    ) -> "RigidTransform":
        rot = np.eye(3, dtype=np.float32) if rotation is None else np.asarray(rotation, dtype=np.float32).reshape(3, 3)
        trans = np.zeros(3, dtype=np.float32) if translation is None else np.asarray(translation, dtype=np.float32).reshape(3)
        return cls(rotation=rot, translation=trans)

    def compose(self, child: "RigidTransform") -> "RigidTransform":
        """Return ``self(child(p))``."""
        rot = (self.rotation @ child.rotation).astype(np.float32)
        trans = (self.rotation @ child.translation + self.translation).astype(np.float32)
        return RigidTransform(rotation=rot, translation=trans)

    def apply_points(self, pts: np.ndarray) -> np.ndarray:
        """Transform point(s) of shape ``(..., 3)``."""
        arr = np.asarray(pts, dtype=np.float64)
        return (arr @ self.rotation.T + self.translation).astype(np.float32)

    def apply_vectors(self, vecs: np.ndarray) -> np.ndarray:
        """Rotate direction vector(s) of shape ``(..., 3)``."""
        arr = np.asarray(vecs, dtype=np.float64)
        return (arr @ self.rotation.T).astype(np.float32)

    def as_chroma(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(rotation, displacement)`` tuple for ``Geometry.add_solid``."""
        return self.rotation, self.translation
