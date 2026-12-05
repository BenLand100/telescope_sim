"""Parametric smooth-normal triangle mesh generators for telescope optics & mechanics.

All dimensions are in millimeters (Chroma native units). Closed solids have
outward-pointing triangle winding (CCW when viewed from outside) so Chroma's
``material1`` is the interior bulk and ``material2`` is the exterior medium.
"""

from typing import Optional, Tuple

import numpy as np
from chroma.geometry import Mesh


def _concat_meshes(meshes):
    """Concatenate a list of Chroma Mesh objects cleanly."""
    if not meshes:
        raise ValueError("meshes must be non-empty")
    out = meshes[0]
    for m in meshes[1:]:
        out = out + m
    return out


def paraboloid_mirror_mesh(
    clear_radius: float,
    focal_length: float,
    outer_radius: Optional[float] = None,
    center_thickness: float = 25.0,
    bevel_drop: float = 1.0,
    n_rad: int = 36,
    n_phi: int = 128,
    smooth: bool = True,
) -> Tuple[Mesh, np.ndarray]:
    """Build a closed parabolic mirror blank with vertex at (0, 0, 0).

    Optical face follows ``z(r) = r^2 / (4 * focal_length)`` for ``r <= clear_radius``,
    with outward smooth vertex normals pointing toward ``+z``. An optional
    bevel transitions from ``clear_radius`` to ``outer_radius``, followed by a
    cylindrical rim and flat back face at ``z = -center_thickness``.

    Returns:
        ``(mesh, region_tags)`` where ``region_tags`` is a 1D array of strings
        (``"face"``, ``"bevel"``, ``"rim"``, ``"back"``) of length
        ``len(mesh.triangles)``.
    """
    if outer_radius is None:
        outer_radius = clear_radius
    if outer_radius < clear_radius:
        raise ValueError("outer_radius must be >= clear_radius")
    if center_thickness <= 0.0:
        raise ValueError("center_thickness must be > 0")

    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    cos_p = np.cos(phis)
    sin_p = np.sin(phis)
    radii = np.linspace(clear_radius / n_rad, clear_radius, n_rad)

    verts = []
    tris = []
    tri_norms = []
    tags = []

    # --- 1. Parabolic optical face (+z outward) ---
    v_center = 0
    verts.append([0.0, 0.0, 0.0])
    face_vnorms = [[0.0, 0.0, 1.0]]
    for r in radii:
        z = (r * r) / (4.0 * focal_length)
        for j in range(n_phi):
            x = r * cos_p[j]
            y = r * sin_p[j]
            verts.append([x, y, z])
            nx = -x / (2.0 * focal_length)
            ny = -y / (2.0 * focal_length)
            nz = 1.0
            inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
            face_vnorms.append([nx * inv, ny * inv, nz * inv])

    def _add_face_tri(i0, i1, i2):
        tris.append([i0, i1, i2])
        if smooth:
            tri_norms.append([face_vnorms[i0], face_vnorms[i1], face_vnorms[i2]])
        else:
            tri_norms.append([[0.0, 0.0, 0.0]] * 3)
        tags.append("face")

    # Center fan
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        _add_face_tri(v_center, 1 + j, 1 + jn)

    # Concentric rings
    for i in range(n_rad - 1):
        b0 = 1 + i * n_phi
        b1 = 1 + (i + 1) * n_phi
        for j in range(n_phi):
            jn = (j + 1) % n_phi
            _add_face_tri(b0 + j, b1 + j, b1 + jn)
            _add_face_tri(b0 + j, b1 + jn, b0 + jn)

    outer_face_ring = 1 + (n_rad - 1) * n_phi
    z_edge = (clear_radius * clear_radius) / (4.0 * focal_length)
    zero_n = [[0.0, 0.0, 0.0]] * 3

    # --- 2. Optional bevel ring ---
    if outer_radius > clear_radius:
        z_bevel = max(z_edge - bevel_drop, -center_thickness + 1.0)
        bevel_ring = len(verts)
        for j in range(n_phi):
            verts.append([outer_radius * cos_p[j], outer_radius * sin_p[j], z_bevel])
        for j in range(n_phi):
            jn = (j + 1) % n_phi
            tris.append([outer_face_ring + j, bevel_ring + j, bevel_ring + jn])
            tri_norms.append(zero_n)
            tags.append("bevel")
            tris.append([outer_face_ring + j, bevel_ring + jn, outer_face_ring + jn])
            tri_norms.append(zero_n)
            tags.append("bevel")
        rim_top_ring = bevel_ring
    else:
        rim_top_ring = outer_face_ring

    # --- 3. Cylindrical rim down to z = -center_thickness ---
    z_back = -float(center_thickness)
    rim_bot_ring = len(verts)
    for j in range(n_phi):
        verts.append([outer_radius * cos_p[j], outer_radius * sin_p[j], z_back])

    for j in range(n_phi):
        jn = (j + 1) % n_phi
        # Outward normal points radially outward (+r)
        tris.append([rim_top_ring + j, rim_bot_ring + j, rim_bot_ring + jn])
        tri_norms.append(zero_n)
        tags.append("rim")
        tris.append([rim_top_ring + j, rim_bot_ring + jn, rim_top_ring + jn])
        tri_norms.append(zero_n)
        tags.append("rim")

    # --- 4. Flat back face (-z outward) ---
    v_back_center = len(verts)
    verts.append([0.0, 0.0, z_back])
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        tris.append([v_back_center, rim_bot_ring + jn, rim_bot_ring + j])
        tri_norms.append(zero_n)
        tags.append("back")

    mesh = Mesh(
        np.asarray(verts, dtype=np.float32),
        np.asarray(tris, dtype=np.int32),
        normals=np.asarray(tri_norms, dtype=np.float32) if smooth else None,
        remove_null_triangles=False,
    )
    return mesh, np.asarray(tags)


def elliptical_mirror_mesh(
    minor_axis: float,
    major_axis: Optional[float] = None,
    thickness: float = 12.0,
    bevel_width: float = 0.5,
    bevel_drop: float = 0.5,
    n_phi: int = 96,
    cylinder_cut_45: bool = True,
    analytic_face_normal: bool = True,
) -> Tuple[Mesh, np.ndarray]:
    """Build a closed elliptical flat mirror blank in local coordinates.

    Reflective face lies in the ``z = 0`` plane with outward normal ``+z``.
    Semi-major axis is along ``x``, semi-minor axis is along ``y``.
    Defaults to ``major_axis = minor_axis * sqrt(2)`` (45 deg Newtonian flat).
    When ``cylinder_cut_45=True``, the rim is extruded along ``(-1, 0, -1)`` so
    that after a 45 deg Newtonian mounting (``R_y(+135 deg)``) the glass blank
    forms a true circular cylinder parallel to the optical axis with exact
    circular shadow diameter ``minor_axis``.

    Returns:
        ``(mesh, region_tags)`` with tags in ``{"face", "bevel", "rim", "back"}``.
    """
    if major_axis is None:
        major_axis = minor_axis * np.sqrt(2.0)

    a_out = 0.5 * major_axis
    b_out = 0.5 * minor_axis
    a_clear = max(a_out - bevel_width, 0.1 * a_out)
    b_clear = max(b_out - bevel_width, 0.1 * b_out)

    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    cos_p = np.cos(phis)
    sin_p = np.sin(phis)

    verts = [[0.0, 0.0, 0.0]]
    tris = []
    tags = []

    # Face ring
    face_ring = 1
    for j in range(n_phi):
        verts.append([a_clear * cos_p[j], b_clear * sin_p[j], 0.0])

    for j in range(n_phi):
        jn = (j + 1) % n_phi
        tris.append([0, face_ring + j, face_ring + jn])
        tags.append("face")

    # Optional bevel
    if bevel_width > 0.0:
        bevel_ring = len(verts)
        z_bev = -min(bevel_drop, 0.25 * thickness)
        x_bev_shift = z_bev if cylinder_cut_45 else 0.0
        for j in range(n_phi):
            verts.append([a_out * cos_p[j] + x_bev_shift, b_out * sin_p[j], z_bev])
        for j in range(n_phi):
            jn = (j + 1) % n_phi
            tris.append([face_ring + j, bevel_ring + j, bevel_ring + jn])
            tags.append("bevel")
            tris.append([face_ring + j, bevel_ring + jn, face_ring + jn])
            tags.append("bevel")
        rim_top_ring = bevel_ring
    else:
        rim_top_ring = face_ring

    # Cylindrical rim (45-deg sheared when cylinder_cut_45=True)
    z_back = -float(thickness)
    x_back_shift = z_back if cylinder_cut_45 else 0.0
    rim_bot_ring = len(verts)
    for j in range(n_phi):
        verts.append([a_out * cos_p[j] + x_back_shift, b_out * sin_p[j], z_back])

    for j in range(n_phi):
        jn = (j + 1) % n_phi
        tris.append([rim_top_ring + j, rim_bot_ring + j, rim_bot_ring + jn])
        tags.append("rim")
        tris.append([rim_top_ring + j, rim_bot_ring + jn, rim_top_ring + jn])
        tags.append("rim")

    # Flat back face (-z outward)
    v_back = len(verts)
    verts.append([x_back_shift, 0.0, z_back])
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        tris.append([v_back, rim_bot_ring + jn, rim_bot_ring + j])
        tags.append("back")

    tags_arr = np.asarray(tags)
    tri_norms = None
    if analytic_face_normal:
        tri_norms = np.zeros((len(tris), 3, 3), dtype=np.float32)
        face_mask = tags_arr == "face"
        tri_norms[face_mask, :, 2] = 1.0

    mesh = Mesh(
        np.asarray(verts, dtype=np.float32),
        np.asarray(tris, dtype=np.int32),
        normals=tri_norms,
        remove_null_triangles=False,
    )
    return mesh, tags_arr


def _conic_sag_and_slope(r: np.ndarray, radius_of_curv: float, conic_k: float = 0.0):
    """Return ``(sag, dsag_dr)`` for a conic surface of revolution."""
    if not np.isfinite(radius_of_curv) or radius_of_curv == 0.0:
        return np.zeros_like(r), np.zeros_like(r)
    c = 1.0 / radius_of_curv
    r2 = r * r
    radicand = 1.0 - (1.0 + conic_k) * c * c * r2
    if np.any(radicand <= 0.0):
        raise ValueError(
            f"Lens aperture exceeds curvature limit (R={radius_of_curv}, k={conic_k})"
        )
    sq = np.sqrt(radicand)
    sag = c * r2 / (1.0 + sq)
    dsag_dr = c * r / sq
    return sag, dsag_dr


def spherical_lens_mesh(
    aperture_radius: float,
    r1: float,
    r2: float,
    center_thickness: float,
    k1: float = 0.0,
    k2: float = 0.0,
    n_rad: int = 28,
    n_phi: int = 96,
    smooth: bool = True,
) -> Tuple[Mesh, np.ndarray]:
    """Build a closed spherical/conic singlet lens with smooth optical normals.

    Standard optical sign convention along ``+z``:
      - Surface 1 (``"front"``): vertex at ``z = 0``, outward normal ``-z``.
        Positive ``r1`` is convex toward ``-z`` (curves into ``+z``).
      - Surface 2 (``"back"``): vertex at ``z = center_thickness``, outward normal ``+z``.
        Negative ``r2`` is convex toward ``+z`` (curves into ``-z``).
      - Use ``np.inf`` (or ``0.0``) for a flat surface.

    Returns:
        ``(mesh, region_tags)`` with tags in ``{"front", "back", "rim"}``.
    """
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    cos_p = np.cos(phis)
    sin_p = np.sin(phis)
    radii = np.linspace(aperture_radius / n_rad, aperture_radius, n_rad)

    sag1, slope1 = _conic_sag_and_slope(radii, r1, k1)
    sag2, slope2 = _conic_sag_and_slope(radii, r2, k2)
    z1_rings = sag1
    z2_rings = center_thickness + sag2
    if z2_rings[-1] <= z1_rings[-1]:
        raise ValueError(
            f"Negative edge thickness ({z2_rings[-1] - z1_rings[-1]:.3f} mm) "
            f"for R={aperture_radius}, r1={r1}, r2={r2}, tc={center_thickness}"
        )

    verts = []
    tris = []
    tri_norms = []
    tags = []
    zero_n = [[0.0, 0.0, 0.0]] * 3

    # --- Surface 1 ("front", outward normal ~ -z) ---
    f_center = len(verts)
    verts.append([0.0, 0.0, 0.0])
    f_vnorms = [[0.0, 0.0, -1.0]]
    for i, r in enumerate(radii):
        z = z1_rings[i]
        sl = slope1[i]
        for j in range(n_phi):
            verts.append([r * cos_p[j], r * sin_p[j], z])
            # f = z - sag(r) = 0, outward is -grad(f) = (+sl*cos, +sl*sin, -1)
            nx = sl * cos_p[j]
            ny = sl * sin_p[j]
            nz = -1.0
            inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
            f_vnorms.append([nx * inv, ny * inv, nz * inv])

    def _add_front_tri(i0, i1, i2):
        tris.append([i0, i1, i2])
        if smooth:
            tri_norms.append([f_vnorms[i0 - f_center], f_vnorms[i1 - f_center], f_vnorms[i2 - f_center]])
        else:
            tri_norms.append(zero_n)
        tags.append("front")

    # CW in XY -> -z outward normal
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        _add_front_tri(f_center, f_center + 1 + jn, f_center + 1 + j)
    for i in range(n_rad - 1):
        b0 = f_center + 1 + i * n_phi
        b1 = f_center + 1 + (i + 1) * n_phi
        for j in range(n_phi):
            jn = (j + 1) % n_phi
            _add_front_tri(b0 + j, b1 + jn, b1 + j)
            _add_front_tri(b0 + j, b0 + jn, b1 + jn)
    f_outer_ring = f_center + 1 + (n_rad - 1) * n_phi

    # --- Surface 2 ("back", outward normal ~ +z) ---
    b_center = len(verts)
    verts.append([0.0, 0.0, float(center_thickness)])
    b_vnorms = [[0.0, 0.0, 1.0]]
    for i, r in enumerate(radii):
        z = z2_rings[i]
        sl = slope2[i]
        for j in range(n_phi):
            verts.append([r * cos_p[j], r * sin_p[j], z])
            # outward is +grad(f) = (-sl*cos, -sl*sin, +1)
            nx = -sl * cos_p[j]
            ny = -sl * sin_p[j]
            nz = 1.0
            inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
            b_vnorms.append([nx * inv, ny * inv, nz * inv])

    def _add_back_tri(i0, i1, i2):
        tris.append([i0, i1, i2])
        if smooth:
            tri_norms.append([b_vnorms[i0 - b_center], b_vnorms[i1 - b_center], b_vnorms[i2 - b_center]])
        else:
            tri_norms.append(zero_n)
        tags.append("back")

    # CCW in XY -> +z outward normal
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        _add_back_tri(b_center, b_center + 1 + j, b_center + 1 + jn)
    for i in range(n_rad - 1):
        b0 = b_center + 1 + i * n_phi
        b1 = b_center + 1 + (i + 1) * n_phi
        for j in range(n_phi):
            jn = (j + 1) % n_phi
            _add_back_tri(b0 + j, b1 + j, b1 + jn)
            _add_back_tri(b0 + j, b1 + jn, b0 + jn)
    b_outer_ring = b_center + 1 + (n_rad - 1) * n_phi

    # --- Cylindrical rim (+r outward) ---
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        tris.append([f_outer_ring + j, f_outer_ring + jn, b_outer_ring + jn])
        tri_norms.append(zero_n)
        tags.append("rim")
        tris.append([f_outer_ring + j, b_outer_ring + jn, b_outer_ring + j])
        tri_norms.append(zero_n)
        tags.append("rim")

    mesh = Mesh(
        np.asarray(verts, dtype=np.float32),
        np.asarray(tris, dtype=np.int32),
        normals=np.asarray(tri_norms, dtype=np.float32) if smooth else None,
        remove_null_triangles=False,
    )
    return mesh, np.asarray(tags)


def hollow_cylinder_mesh(
    inner_radius: float,
    outer_radius: float,
    z_min: float,
    z_max: float,
    n_phi: int = 96,
) -> Mesh:
    """Closed hollow cylinder along the z-axis from ``z_min`` to ``z_max``."""
    if outer_radius <= inner_radius or inner_radius <= 0.0:
        raise ValueError("Require 0 < inner_radius < outer_radius")
    if z_max <= z_min:
        raise ValueError("Require z_max > z_min")

    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    cos_p = np.cos(phis)
    sin_p = np.sin(phis)

    # 4 rings: 0=in_bot, 1=in_top, 2=out_bot, 3=out_top
    verts = np.empty((4 * n_phi, 3), dtype=np.float32)
    for j in range(n_phi):
        verts[0 * n_phi + j] = [inner_radius * cos_p[j], inner_radius * sin_p[j], z_min]
        verts[1 * n_phi + j] = [inner_radius * cos_p[j], inner_radius * sin_p[j], z_max]
        verts[2 * n_phi + j] = [outer_radius * cos_p[j], outer_radius * sin_p[j], z_min]
        verts[3 * n_phi + j] = [outer_radius * cos_p[j], outer_radius * sin_p[j], z_max]

    tris = []
    ib, it, ob, ot = 0, n_phi, 2 * n_phi, 3 * n_phi
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        # Outer wall (+r outward)
        tris.append([ob + j, ob + jn, ot + jn])
        tris.append([ob + j, ot + jn, ot + j])
        # Inner wall (-r outward, pointing into bore)
        tris.append([ib + j, it + jn, ib + jn])
        tris.append([ib + j, it + j, it + jn])
        # Top annulus (+z outward)
        tris.append([it + j, ot + j, ot + jn])
        tris.append([it + j, ot + jn, it + jn])
        # Bottom annulus (-z outward)
        tris.append([ib + j, ob + jn, ob + j])
        tris.append([ib + j, ib + jn, ob + jn])

    return Mesh(verts, np.asarray(tris, dtype=np.int32), remove_null_triangles=False)


def hollow_cylinder_arc_mesh(
    inner_radius: float,
    outer_radius: float,
    z_min: float,
    z_max: float,
    phi_start: float,
    phi_end: float,
    n_phi: int = 80,
) -> Mesh:
    """Closed hollow cylinder arc spanning ``phi in [phi_start, phi_end]`` (radians).

    Useful for OTA tube sections with a side cutout (e.g., focuser port).
    """
    if outer_radius <= inner_radius or inner_radius <= 0.0:
        raise ValueError("Require 0 < inner_radius < outer_radius")
    if z_max <= z_min or phi_end <= phi_start:
        raise ValueError("Require z_max > z_min and phi_end > phi_start")

    phis = np.linspace(phi_start, phi_end, n_phi + 1)
    cos_p = np.cos(phis)
    sin_p = np.sin(phis)
    m = n_phi + 1

    verts = np.empty((4 * m, 3), dtype=np.float32)
    for j in range(m):
        verts[0 * m + j] = [inner_radius * cos_p[j], inner_radius * sin_p[j], z_min]
        verts[1 * m + j] = [inner_radius * cos_p[j], inner_radius * sin_p[j], z_max]
        verts[2 * m + j] = [outer_radius * cos_p[j], outer_radius * sin_p[j], z_min]
        verts[3 * m + j] = [outer_radius * cos_p[j], outer_radius * sin_p[j], z_max]

    tris = []
    ib, it, ob, ot = 0, m, 2 * m, 3 * m
    for j in range(n_phi):
        jn = j + 1
        # Outer wall
        tris.append([ob + j, ob + jn, ot + jn])
        tris.append([ob + j, ot + jn, ot + j])
        # Inner wall
        tris.append([ib + j, it + jn, ib + jn])
        tris.append([ib + j, it + j, it + jn])
        # Top cap
        tris.append([it + j, ot + j, ot + jn])
        tris.append([it + j, ot + jn, it + jn])
        # Bottom cap
        tris.append([ib + j, ob + jn, ob + j])
        tris.append([ib + j, ib + jn, ob + jn])

    # End caps at phi_start (j=0) and phi_end (j=n_phi)
    tris.append([ib, ob, ot])
    tris.append([ib, ot, it])
    tris.append([ib + n_phi, ot + n_phi, ob + n_phi])
    tris.append([ib + n_phi, it + n_phi, ot + n_phi])

    return Mesh(verts, np.asarray(tris, dtype=np.int32), remove_null_triangles=False)


def cylinder_mesh(
    radius: float,
    z_min: float,
    z_max: float,
    n_phi: int = 64,
) -> Mesh:
    """Closed solid cylinder along the z-axis from ``z_min`` to ``z_max``."""
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    cos_p = np.cos(phis)
    sin_p = np.sin(phis)

    verts = []
    # 0 = bottom center, 1 = top center, 2..2+n_phi-1 = bot ring, 2+n_phi.. = top ring
    verts.append([0.0, 0.0, z_min])
    verts.append([0.0, 0.0, z_max])
    for j in range(n_phi):
        verts.append([radius * cos_p[j], radius * sin_p[j], z_min])
    for j in range(n_phi):
        verts.append([radius * cos_p[j], radius * sin_p[j], z_max])

    tris = []
    rb = 2
    rt = 2 + n_phi
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        tris.append([0, rb + jn, rb + j])       # bottom (-z)
        tris.append([1, rt + j, rt + jn])       # top (+z)
        tris.append([rb + j, rb + jn, rt + jn]) # side (+r)
        tris.append([rb + j, rt + jn, rt + j])

    return Mesh(
        np.asarray(verts, dtype=np.float32),
        np.asarray(tris, dtype=np.int32),
        remove_null_triangles=False,
    )


def optical_flat_mesh(
    radius: float,
    z_min: float,
    z_max: float,
    n_phi: int = 96,
) -> Tuple[Mesh, np.ndarray]:
    """Closed flat circular optical plate (window/filter) with per-triangle region tags.

    Returns ``(mesh, tags)`` where ``tags`` has values ``"front"`` (``z = z_min``,
    outward normal ``-z``), ``"back"`` (``z = z_max``, outward normal ``+z``), and
    ``"rim"`` (cylindrical edge at ``r = radius``).
    """
    if radius <= 0.0 or z_max <= z_min:
        raise ValueError("Require radius > 0 and z_max > z_min")

    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    cos_p = np.cos(phis)
    sin_p = np.sin(phis)

    verts = [[0.0, 0.0, z_min], [0.0, 0.0, z_max]]
    for j in range(n_phi):
        verts.append([radius * cos_p[j], radius * sin_p[j], z_min])
    for j in range(n_phi):
        verts.append([radius * cos_p[j], radius * sin_p[j], z_max])

    tris = []
    tags = []
    rb = 2
    rt = 2 + n_phi
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        tris.append([0, rb + jn, rb + j])
        tags.append("front")
        tris.append([1, rt + j, rt + jn])
        tags.append("back")
        tris.append([rb + j, rb + jn, rt + jn])
        tags.append("rim")
        tris.append([rb + j, rt + jn, rt + j])
        tags.append("rim")

    mesh = Mesh(
        np.asarray(verts, dtype=np.float32),
        np.asarray(tris, dtype=np.int32),
        remove_null_triangles=False,
    )
    return mesh, np.asarray(tags)


def eccentric_annulus_mesh(
    inner_radius: float,
    outer_radius: float,
    outer_center_xy: Tuple[float, float],
    z_min: float,
    z_max: float,
    n_phi: int = 96,
) -> Mesh:
    """Closed circular plate centered at ``outer_center_xy`` with an eccentric hole at ``(0, 0)``.

    Useful for filter-wheel front/rear housings whose circular optical port is
    offset from the wheel axis. Requires ``hypot(*outer_center_xy) + inner_radius < outer_radius``.
    """
    cx, cy = float(outer_center_xy[0]), float(outer_center_xy[1])
    dist = float(np.hypot(cx, cy))
    if inner_radius <= 0.0 or dist + inner_radius >= outer_radius:
        raise ValueError(
            f"Require inner_radius > 0 and dist ({dist:.2f}) + inner_radius ({inner_radius:.2f}) "
            f"< outer_radius ({outer_radius:.2f})"
        )
    if z_max <= z_min:
        raise ValueError("Require z_max > z_min")

    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    cos_p = np.cos(phis)
    sin_p = np.sin(phis)
    c2 = cx * cx + cy * cy
    r2 = outer_radius * outer_radius

    # Distance from (0, 0) along (cos_p, sin_p) to outer circle centered at (cx, cy)
    b = cx * cos_p + cy * sin_p
    r_out = b + np.sqrt(np.maximum(b * b + (r2 - c2), 0.0))

    verts = np.empty((4 * n_phi, 3), dtype=np.float32)
    for j in range(n_phi):
        verts[0 * n_phi + j] = [inner_radius * cos_p[j], inner_radius * sin_p[j], z_min]
        verts[1 * n_phi + j] = [inner_radius * cos_p[j], inner_radius * sin_p[j], z_max]
        verts[2 * n_phi + j] = [r_out[j] * cos_p[j], r_out[j] * sin_p[j], z_min]
        verts[3 * n_phi + j] = [r_out[j] * cos_p[j], r_out[j] * sin_p[j], z_max]

    tris = []
    ib, it, ob, ot = 0, n_phi, 2 * n_phi, 3 * n_phi
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        # Outer wall (+r outward)
        tris.append([ob + j, ob + jn, ot + jn])
        tris.append([ob + j, ot + jn, ot + j])
        # Inner hole wall (inward toward hole center)
        tris.append([ib + j, it + jn, ib + jn])
        tris.append([ib + j, it + j, it + jn])
        # Top face (+z outward)
        tris.append([it + j, ot + j, ot + jn])
        tris.append([it + j, ot + jn, it + jn])
        # Bottom face (-z outward)
        tris.append([ib + j, ob + jn, ob + j])
        tris.append([ib + j, ib + jn, ob + jn])

    return Mesh(verts, np.asarray(tris, dtype=np.int32), remove_null_triangles=False)


def filter_carousel_mesh(
    wheel_radius: float,
    pitch_radius: float,
    hole_radius: float,
    n_slots: int,
    z_min: float,
    z_max: float,
    hub_radius: float = 16.0,
    n_phi_per_slot: int = 64,
) -> Mesh:
    """Closed N-slot circular filter carousel centered at ``(0, -pitch_radius)``.

    Slot 0 is centered at ``(0, 0)`` (the optical axis), and slots ``0..n_slots-1``
    are spaced evenly around ``(0, -pitch_radius)`` at radius ``pitch_radius``.
    """
    if n_slots < 3:
        raise ValueError("n_slots must be >= 3")
    alpha = np.pi / float(n_slots)
    min_half_chord = pitch_radius * np.sin(alpha)
    if hole_radius >= min_half_chord - 0.5:
        raise ValueError("hole_radius too large for pitch_radius and n_slots")
    if pitch_radius + hole_radius >= wheel_radius - 0.5:
        raise ValueError("wheel_radius too small for pitch_radius + hole_radius")
    if hub_radius >= pitch_radius - hole_radius - 0.5:
        raise ValueError("hub_radius overlaps filter holes")

    # Build one canonical sector around slot 0 at (0, 0) with wheel center at (0, -P)
    P = float(pitch_radius)
    Rw = float(wheel_radius)
    Rh = float(hub_radius)

    # Exact sector corner angles relative to slot center (0, 0)
    corners = [
        ( Rw * np.sin(alpha),  Rw * np.cos(alpha) - P),
        (-Rw * np.sin(alpha),  Rw * np.cos(alpha) - P),
        ( Rh * np.sin(alpha),  Rh * np.cos(alpha) - P),
        (-Rh * np.sin(alpha),  Rh * np.cos(alpha) - P),
    ]
    corner_phis = [float(np.mod(np.arctan2(cy, cx), 2.0 * np.pi)) for cx, cy in corners]
    base_phis = np.linspace(0.0, 2.0 * np.pi, n_phi_per_slot, endpoint=False)
    phis = np.unique(np.concatenate([base_phis, np.asarray(corner_phis)]))
    n_p = len(phis)
    cos_p = np.cos(phis)
    sin_p = np.sin(phis)

    r_sec = np.empty(n_p, dtype=np.float64)
    for j in range(n_p):
        c, s = float(cos_p[j]), float(sin_p[j])
        cands = []
        # 1. Outer wheel circle centered at (0, -P)
        b = -P * s
        disc_out = b * b + (Rw * Rw - P * P)
        if disc_out >= 0.0:
            t_out = b + np.sqrt(disc_out)
            if t_out > 0.0:
                cands.append(t_out)
        # 2. Inner hub circle centered at (0, -P)
        disc_in = b * b + (Rh * Rh - P * P)
        if disc_in >= 0.0:
            t_in = b - np.sqrt(disc_in)
            if t_in > 0.0:
                cands.append(t_in)
        # 3. Right radial divider: x*cos(a) - (y + P)*sin(a) = 0
        denom_r = c * np.cos(alpha) - s * np.sin(alpha)
        if denom_r > 1e-9:
            t_r = P * np.sin(alpha) / denom_r
            if t_r > 0.0:
                cands.append(t_r)
        # 4. Left radial divider: -x*cos(a) - (y + P)*sin(a) = 0
        denom_l = -c * np.cos(alpha) - s * np.sin(alpha)
        if denom_l > 1e-9:
            t_l = P * np.sin(alpha) / denom_l
            if t_l > 0.0:
                cands.append(t_l)
        r_sec[j] = min(cands)

    # Assemble canonical sector mesh
    verts_0 = np.empty((4 * n_p, 3), dtype=np.float32)
    for j in range(n_p):
        verts_0[0 * n_p + j] = [hole_radius * cos_p[j], hole_radius * sin_p[j], z_min]
        verts_0[1 * n_p + j] = [hole_radius * cos_p[j], hole_radius * sin_p[j], z_max]
        verts_0[2 * n_p + j] = [r_sec[j] * cos_p[j], r_sec[j] * sin_p[j], z_min]
        verts_0[3 * n_p + j] = [r_sec[j] * cos_p[j], r_sec[j] * sin_p[j], z_max]

    tris_0 = []
    ib, it, ob, ot = 0, n_p, 2 * n_p, 3 * n_p
    for j in range(n_p):
        jn = (j + 1) % n_p
        tris_0.append([ob + j, ob + jn, ot + jn])
        tris_0.append([ob + j, ot + jn, ot + j])
        tris_0.append([ib + j, it + jn, ib + jn])
        tris_0.append([ib + j, it + j, it + jn])
        tris_0.append([it + j, ot + j, ot + jn])
        tris_0.append([it + j, ot + jn, it + jn])
        tris_0.append([ib + j, ob + jn, ob + j])
        tris_0.append([ib + j, ib + jn, ob + jn])
    tris_0 = np.asarray(tris_0, dtype=np.int32)

    # Replicate sector n_slots times around the wheel center (0, -P)
    meshes = []
    for k in range(n_slots):
        ang = k * (2.0 * np.pi / float(n_slots))
        ck, sk = np.cos(ang), np.sin(ang)
        v = verts_0.copy()
        dx = v[:, 0].copy()
        dy = v[:, 1] + P
        v[:, 0] = ck * dx - sk * dy
        v[:, 1] = sk * dx + ck * dy - P
        meshes.append(Mesh(v, tris_0.copy(), remove_null_triangles=False))

    # Central solid hub cylinder at (0, -P)
    hub = cylinder_mesh(Rh + 0.05, z_min, z_max, n_phi=48)
    hub.vertices[:, 1] -= P
    meshes.append(hub)

    return _concat_meshes(meshes)


def knife_edge_baffle_mesh(
    inner_radius: float,
    outer_radius: float,
    z_center: float,
    outer_thickness: float = 2.0,
    inner_thickness: float = 0.2,
    n_phi: int = 96,
) -> Mesh:
    """Closed annular knife-edge baffle tapering to a thin inner edge."""
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    cos_p = np.cos(phis)
    sin_p = np.sin(phis)

    zi_b = z_center - 0.5 * inner_thickness
    zi_t = z_center + 0.5 * inner_thickness
    zo_b = z_center - 0.5 * outer_thickness
    zo_t = z_center + 0.5 * outer_thickness

    verts = np.empty((4 * n_phi, 3), dtype=np.float32)
    for j in range(n_phi):
        verts[0 * n_phi + j] = [inner_radius * cos_p[j], inner_radius * sin_p[j], zi_b]
        verts[1 * n_phi + j] = [inner_radius * cos_p[j], inner_radius * sin_p[j], zi_t]
        verts[2 * n_phi + j] = [outer_radius * cos_p[j], outer_radius * sin_p[j], zo_b]
        verts[3 * n_phi + j] = [outer_radius * cos_p[j], outer_radius * sin_p[j], zo_t]

    tris = []
    ib, it, ob, ot = 0, n_phi, 2 * n_phi, 3 * n_phi
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        tris.append([ob + j, ob + jn, ot + jn])
        tris.append([ob + j, ot + jn, ot + j])
        tris.append([ib + j, it + jn, ib + jn])
        tris.append([ib + j, it + j, it + jn])
        tris.append([it + j, ot + j, ot + jn])
        tris.append([it + j, ot + jn, it + jn])
        tris.append([ib + j, ob + jn, ob + j])
        tris.append([ib + j, ib + jn, ob + jn])

    return Mesh(verts, np.asarray(tris, dtype=np.int32), remove_null_triangles=False)


def box_mesh(
    dx: float,
    dy: float,
    dz: float,
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Mesh:
    """Closed axis-aligned box with outward-facing triangles."""
    hx, hy, hz = 0.5 * dx, 0.5 * dy, 0.5 * dz
    cx, cy, cz = center
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],  # 0
            [cx + hx, cy - hy, cz - hz],  # 1
            [cx + hx, cy + hy, cz - hz],  # 2
            [cx - hx, cy + hy, cz - hz],  # 3
            [cx - hx, cy - hy, cz + hz],  # 4
            [cx + hx, cy - hy, cz + hz],  # 5
            [cx + hx, cy + hy, cz + hz],  # 6
            [cx - hx, cy + hy, cz + hz],  # 7
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -z
            [4, 5, 6], [4, 6, 7],  # +z
            [0, 1, 5], [0, 5, 4],  # -y
            [2, 3, 7], [2, 7, 6],  # +y
            [0, 4, 7], [0, 7, 3],  # -x
            [1, 2, 6], [1, 6, 5],  # +x
        ],
        dtype=np.int32,
    )
    return Mesh(verts, tris, remove_null_triangles=False)


def disk_mesh(
    radius: float,
    z: float = 0.0,
    n_phi: int = 64,
    normal_sign: int = 1,
) -> Mesh:
    """Flat circular disk in the ``z`` plane (single-surface aperture/detector)."""
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    verts = [[0.0, 0.0, float(z)]]
    for phi in phis:
        verts.append([radius * np.cos(phi), radius * np.sin(phi), float(z)])
    tris = []
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        if normal_sign >= 0:
            tris.append([0, 1 + j, 1 + jn])
        else:
            tris.append([0, 1 + jn, 1 + j])
    return Mesh(
        np.asarray(verts, dtype=np.float32),
        np.asarray(tris, dtype=np.int32),
        remove_null_triangles=False,
    )


def rect_plane_mesh(
    width_x: float,
    height_y: float,
    z: float = 0.0,
    normal_sign: int = 1,
) -> Mesh:
    """Flat rectangular plane centered at ``(0, 0, z)``."""
    hx, hy = 0.5 * width_x, 0.5 * height_y
    verts = np.array(
        [
            [-hx, -hy, z],
            [ hx, -hy, z],
            [ hx,  hy, z],
            [-hx,  hy, z],
        ],
        dtype=np.float32,
    )
    if normal_sign >= 0:
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    else:
        tris = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int32)
    return Mesh(verts, tris, remove_null_triangles=False)


def spider_vanes_mesh(
    inner_radius: float,
    outer_radius: float,
    thickness: float,
    height: float,
    z_center: float = 0.0,
    n_vanes: int = 4,
    angle_offset_rad: float = 0.0,
) -> Mesh:
    """Build ``n_vanes`` thin rectangular spider vanes radiating from inner to outer radius."""
    length = outer_radius - inner_radius
    if length <= 0.0:
        raise ValueError("outer_radius must be > inner_radius")
    r_mid = 0.5 * (inner_radius + outer_radius)

    vane_meshes = []
    for k in range(n_vanes):
        angle = angle_offset_rad + k * (2.0 * np.pi / n_vanes)
        c, s = np.cos(angle), np.sin(angle)
        m = box_mesh(length, thickness, height, center=(r_mid, 0.0, z_center))
        # Rotate vertices about z by angle
        vx = m.vertices[:, 0].copy()
        vy = m.vertices[:, 1].copy()
        m.vertices[:, 0] = c * vx - s * vy
        m.vertices[:, 1] = s * vx + c * vy
        vane_meshes.append(m)

    return _concat_meshes(vane_meshes)
