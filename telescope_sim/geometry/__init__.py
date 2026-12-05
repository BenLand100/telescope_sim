"""Parametric smooth-normal mesh generators, rigid transforms, and OpticalTrain."""

from telescope_sim.geometry.meshes import (
    box_mesh,
    cylinder_mesh,
    disk_mesh,
    elliptical_mirror_mesh,
    hollow_cylinder_arc_mesh,
    hollow_cylinder_mesh,
    knife_edge_baffle_mesh,
    paraboloid_mirror_mesh,
    rect_plane_mesh,
    spherical_lens_mesh,
    spider_vanes_mesh,
)
from telescope_sim.geometry.train import ComponentRecord, OpticalTrain
from telescope_sim.geometry.transforms import (
    RigidTransform,
    rotation_axis_angle,
    rotation_x,
    rotation_y,
    rotation_z,
)

__all__ = [
    "RigidTransform",
    "rotation_x",
    "rotation_y",
    "rotation_z",
    "rotation_axis_angle",
    "paraboloid_mirror_mesh",
    "elliptical_mirror_mesh",
    "spherical_lens_mesh",
    "hollow_cylinder_mesh",
    "cylinder_mesh",
    "knife_edge_baffle_mesh",
    "box_mesh",
    "disk_mesh",
    "rect_plane_mesh",
    "spider_vanes_mesh",
    "ComponentRecord",
    "OpticalTrain",
]
