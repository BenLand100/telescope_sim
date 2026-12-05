"""Geometry visualization: Chroma GPU viewer, technical cutaway PNGs, and Web 3D HTML."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from chroma.event import Photons
from chroma.sim import Simulation

from telescope_sim.geometry.train import OpticalTrain
from telescope_sim.instruments.quattro200p import Quattro200PConfig
from telescope_sim.sources.illumination import field_angles_to_directions

# Category color palette for engineering plots & web 3D viewer
CATEGORY_STYLES: Dict[str, Tuple[str, float]] = {
    "mirror": ("#60a5fa", 1.0),
    "lens": ("#38bdf8", 0.75),
    "filter": ("#c084fc", 0.8),
    "window": ("#67e8f9", 0.7),
    "detector": ("#f97316", 1.0),
    "tube": ("#475569", 0.25),
    "hood": ("#334155", 0.28),
    "baffle": ("#334155", 0.85),
    "spider": ("#94a3b8", 0.95),
    "focuser": ("#64748b", 0.65),
    "efw": ("#3b4252", 0.75),
    "camera": ("#dc2626", 0.8),
    "mechanical": ("#475569", 0.9),
}


def launch_chroma_viewer(
    train: OpticalTrain,
    size: Tuple[int, int] = (1280, 900),
    background: int = 0x0010141C,
) -> None:
    """Launch Chroma's interactive GPU ray-traced 3D viewer on ``train``."""
    from chroma.camera import view

    train.build(update_bvh_cache=False)
    view(train.detector, size=size, background=background)


def trace_fan_rays(
    train: OpticalTrain,
    cfg: Quattro200PConfig,
    field_angles_deg: Sequence[Tuple[float, float]] = ((0.0, 0.0), (0.65, 0.0)),
    n_rays_per_angle: int = 11,
    wavelength_nm: float = 550.0,
    seed: int = 7,
) -> List[Tuple[Tuple[float, float], List[np.ndarray]]]:
    """Trace a clean meridional fan of rays in the XZ plane using Chroma photon_tracking."""
    train.build(update_bvh_cache=False)
    r_max = 0.48 * cfg.primary_clear_diameter
    xs = np.linspace(-r_max, r_max, n_rays_per_angle)
    # Exclude central ray blocked by secondary if too close to 0
    xs = xs[np.abs(xs) > 0.52 * cfg.secondary_minor_axis]

    pos_list = []
    dir_list = []
    angle_slices = []
    start_idx = 0
    for tx, ty in field_angles_deg:
        d = field_angles_to_directions([(tx, ty)])[0].astype(np.float64)
        z0 = cfg.entrance_pupil_z
        t_back = -z0 / d[2]
        # Offset y slightly (+2 mm) so meridional rays clear the y=0 spider vane
        y_clear = 2.0
        for x in xs:
            pos_list.append([x - t_back * d[0], y_clear - t_back * d[1], z0])
            dir_list.append(d)
        angle_slices.append(((float(tx), float(ty)), start_idx, start_idx + len(xs)))
        start_idx += len(xs)

    n = len(pos_list)
    pos = np.asarray(pos_list, dtype=np.float32)
    dirs = np.asarray(dir_list, dtype=np.float32)
    pols = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (n, 1))
    wls = np.full(n, float(wavelength_nm), dtype=np.float32)

    with Simulation(
        train.detector, seed=seed, photon_tracking=True, wavelengths=train.wavelengths
    ) as sim:
        ev = next(
            sim.simulate(
                [Photons(pos, dirs, pols, wls)],
                keep_photons_end=True,
                keep_flat_hits=False,
                run_daq=False,
                max_steps=40,
            )
        )

    tracks = ev.photon_tracks  # list of length n of Photons step snapshots or (steps, 3)
    grouped: List[Tuple[Tuple[float, float], List[np.ndarray]]] = []
    for ang, s0, s1 in angle_slices:
        ray_polylines = []
        for idx in range(s0, s1):
            tr = tracks[idx]
            pts = np.asarray(tr.pos, dtype=np.float64)
            if len(pts) >= 2:
                ray_polylines.append(pts)
        grouped.append((ang, ray_polylines))
    return grouped


def _slice_triangles_plane_y0(tris: np.ndarray) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Intersect 3D triangles ``(N, 3, 3)`` with the ``y = 0`` plane -> list of ``((z0,x0),(z1,x1))`` segments."""
    y = tris[:, :, 1]
    # Keep triangles that straddle y = 0
    has_pos = np.any(y >= 0.0, axis=1)
    has_neg = np.any(y <= 0.0, axis=1)
    cross_tris = tris[has_pos & has_neg]
    segs = []
    for tri in cross_tris:
        pts = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            ya, yb = float(tri[a, 1]), float(tri[b, 1])
            if ya == 0.0 and yb == 0.0:
                pts.append((float(tri[a, 2]), float(tri[a, 0])))
                pts.append((float(tri[b, 2]), float(tri[b, 0])))
            elif (ya <= 0.0 <= yb) or (yb <= 0.0 <= ya):
                if abs(yb - ya) > 1e-12:
                    t = -ya / (yb - ya)
                    p = tri[a] + t * (tri[b] - tri[a])
                    pts.append((float(p[2]), float(p[0])))
        if len(pts) >= 2:
            # Take the two farthest points
            p0 = pts[0]
            p1 = max(pts[1:], key=lambda q: (q[0] - p0[0]) ** 2 + (q[1] - p0[1]) ** 2)
            if (p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 > 1e-8:
                segs.append((p0, p1))
    return segs


def plot_ota_cutaway(
    train: OpticalTrain,
    cfg: Quattro200PConfig,
    path: Union[str, Path],
    ray_groups: Optional[List[Tuple[Tuple[float, float], List[np.ndarray]]]] = None,
    title: str = "Sky-Watcher Quattro 200P (8\" f/4) — Engineering Cutaway & Ray Trace",
    dpi: int = 180,
) -> Path:
    """Render a multi-panel technical cutaway (XZ cross-section, XY aperture, focuser zoom)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(15.0, 9.2), facecolor="#0b1120")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], width_ratios=[1.15, 1.0], hspace=0.28, wspace=0.22)
    ax_xz = fig.add_subplot(gs[0, :])
    ax_xy = fig.add_subplot(gs[1, 0])
    ax_zoom = fig.add_subplot(gs[1, 1])

    for ax in (ax_xz, ax_xy, ax_zoom):
        ax.set_facecolor("#0f172a")
        ax.tick_params(colors="#cbd5e1")
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(True, color="#1e293b", lw=0.6)

    # --- Slice every solid at y = 0 for XZ cross-section & focuser zoom ---
    for rec in train.components:
        tris = train.world_triangles(rec.name)
        segs = _slice_triangles_plane_y0(tris)
        if not segs:
            continue
        color, _ = CATEGORY_STYLES.get(rec.category, ("#94a3b8", 0.8))
        lw = 2.2 if rec.category in ("mirror", "detector") else 1.2
        lc1 = LineCollection(segs, colors=color, linewidths=lw, alpha=0.95)
        lc2 = LineCollection(segs, colors=color, linewidths=lw + 0.4, alpha=0.95)
        ax_xz.add_collection(lc1)
        ax_zoom.add_collection(lc2)

    # --- Overlay traced Chroma rays ---
    ray_colors = ["#38bdf8", "#fbbf24", "#f472b6", "#34d399"]
    if ray_groups:
        for gi, (ang, polylines) in enumerate(ray_groups):
            rc = ray_colors[gi % len(ray_colors)]
            lbl = f"θ=({ang[0]:.2f}°, {ang[1]:.2f}°)"
            for ri, pts in enumerate(polylines):
                ax_xz.plot(pts[:, 2], pts[:, 0], color=rc, lw=0.9, alpha=0.8, label=lbl if ri == 0 else None)
                ax_zoom.plot(pts[:, 2], pts[:, 0], color=rc, lw=1.0, alpha=0.85, label=lbl if ri == 0 else None)

    cam_margin = 95.0 if getattr(cfg, "camera", None) is not None else 35.0
    ax_xz.set_xlim(cfg.tube_z_min - 30.0, cfg.entrance_pupil_z + 25.0)
    ax_xz.set_ylim(-155.0, cfg.detector_x + cam_margin)
    ax_xz.set_aspect("equal")
    ax_xz.set_xlabel("Optical Axis z (mm)")
    ax_xz.set_ylabel("Focuser Axis x (mm)")
    ax_xz.set_title("XZ Optical Cross-Section (y = 0 Cutaway)")
    if ray_groups:
        ax_xz.legend(loc="upper left", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=9)

    # Annotate key components on XZ plot
    ax_xz.annotate("Primary Mirror\n200mm f/4 Paraboloid", xy=(0, -100), xytext=(35, -142),
                   color="#93c5fd", fontsize=8.5, arrowprops=dict(arrowstyle="->", color="#93c5fd", lw=0.9))
    ax_xz.annotate("70mm Secondary\n(45°, offset 4.4mm)", xy=(cfg.z_secondary, 0), xytext=(cfg.z_secondary - 155, -95),
                   color="#93c5fd", fontsize=8.5, arrowprops=dict(arrowstyle="->", color="#93c5fd", lw=0.9))
    ax_xz.annotate(f"Focal Plane\n(x={cfg.detector_x:.0f} mm)", xy=(cfg.z_secondary, cfg.detector_x),
                   xytext=(cfg.z_secondary - 140, cfg.detector_x + 8),
                   color="#fb923c", fontsize=8.5, arrowprops=dict(arrowstyle="->", color="#fb923c", lw=0.9))

    # --- Zoomed Focuser & Secondary View ---
    zoom_margin = 95.0 if getattr(cfg, "camera", None) is not None else 25.0
    ax_zoom.set_xlim(cfg.z_secondary - 95.0, cfg.z_secondary + 95.0)
    ax_zoom.set_ylim(-65.0, cfg.detector_x + zoom_margin)
    ax_zoom.set_aspect("equal")
    ax_zoom.set_xlabel("Optical Axis z (mm)")
    ax_zoom.set_ylabel("Focuser Axis x (mm)")
    ax_zoom.set_title(f"Zoom: Secondary, 2\" Focuser (travel={cfg.focuser_travel_mm:.0f} mm) & Focal Plane")

    # --- XY Front Aperture View (looking down tube from +z) ---
    # Draw key circular/projected silhouettes
    phi = np.linspace(0.0, 2.0 * np.pi, 200)
    r_in = 0.5 * cfg.tube_inner_diameter
    r_out = r_in + cfg.tube_wall_thickness
    r_prim = 0.5 * cfg.primary_clear_diameter
    r_sec = 0.5 * cfg.secondary_minor_axis

    ax_xy.fill(r_out * np.cos(phi), r_out * np.sin(phi), color="#334155", alpha=0.5, label="OTA Tube")
    ax_xy.fill(r_in * np.cos(phi), r_in * np.sin(phi), color="#0b1120")
    ax_xy.fill(r_prim * np.cos(phi), r_prim * np.sin(phi), color="#1d4ed8", alpha=0.35, edgecolor="#60a5fa", lw=1.4, label="Primary Mirror")

    # Draw actual spider, mirror clips, secondary, and drawtube XY projections
    for rec in train.components:
        if rec.category in ("spider", "mechanical", "focuser") or rec.name == "secondary_mirror":
            if rec.name in ("rear_light_seal", "rear_cell_ring", "focuser_housing"):
                continue
            tris = train.world_triangles(rec.name)
            color, _ = CATEGORY_STYLES.get(rec.category, ("#94a3b8", 0.8))
            if rec.name == "secondary_mirror":
                color = "#1e293b"
            # Plot triangle edges in XY (downsample large meshes)
            step = max(1, len(tris) // 300)
            for tri in tris[::step]:
                xs_t = [tri[0, 0], tri[1, 0], tri[2, 0], tri[0, 0]]
                ys_t = [tri[0, 1], tri[1, 1], tri[2, 1], tri[0, 1]]
                ax_xy.fill(xs_t, ys_t, color=color, alpha=0.7, edgecolor=color, lw=0.4)

    # Secondary circle outline
    ax_xy.plot(
        -cfg.secondary_offset_mm + r_sec * np.cos(phi),
        r_sec * np.sin(phi),
        color="#93c5fd", lw=1.4, label="70mm Secondary",
    )
    ax_xy.set_xlim(-r_out - 20.0, r_out + 45.0)
    ax_xy.set_ylim(-r_out - 20.0, r_out + 20.0)
    ax_xy.set_aspect("equal")
    ax_xy.set_xlabel("x toward Focuser (mm)")
    ax_xy.set_ylabel("y (mm)")
    ax_xy.set_title("XY Front Aperture View (from +z)")
    ax_xy.legend(loc="upper right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

    fig.suptitle(title, fontsize=14, fontweight="bold", color="#f8fafc", y=0.98)
    fig.savefig(out_path, dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return out_path


def export_web_viewer_html(
    train: OpticalTrain,
    path: Union[str, Path],
    ray_groups: Optional[List[Tuple[Tuple[float, float], List[np.ndarray]]]] = None,
    title: str = "Sky-Watcher Quattro 200P — Interactive 3D Viewer",
) -> Path:
    """Export a self-contained Three.js interactive 3D HTML viewer with cutaway slider."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Pack each component's world-space vertices & triangle indices (rounded to 0.05 mm for compact HTML)
    meshes_payload = []
    for rec in train.components:
        verts_w = np.round(rec.transform.apply_points(rec.solid.mesh.vertices), 2)
        tris = rec.solid.mesh.triangles.astype(np.int32)
        color, opacity = CATEGORY_STYLES.get(rec.category, ("#94a3b8", 0.85))
        meshes_payload.append(
            {
                "name": rec.name,
                "category": rec.category,
                "color": color,
                "opacity": opacity,
                "vertices": verts_w.ravel().tolist(),
                "indices": tris.ravel().tolist(),
            }
        )

    rays_payload = []
    ray_colors = ["#38bdf8", "#fbbf24", "#f472b6", "#34d399"]
    if ray_groups:
        for gi, (ang, polylines) in enumerate(ray_groups):
            rays_payload.append(
                {
                    "label": f"theta=({ang[0]:.2f} deg, {ang[1]:.2f} deg)",
                    "color": ray_colors[gi % len(ray_colors)],
                    "lines": [np.round(p, 2).ravel().tolist() for p in polylines],
                }
            )

    lo, hi = train.bounds()
    center = (0.5 * (lo + hi)).tolist()
    scene_json = json.dumps({"meshes": meshes_payload, "rays": rays_payload, "center": center})

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{title}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #0b1120; color: #e2e8f0; font-family: system-ui, -apple-system, sans-serif; overflow: hidden; }}
  #canvas-wrap {{ width: 100vw; height: 100vh; }}
  #panel {{
    position: fixed; top: 14px; left: 14px; width: 270px; max-height: calc(100vh - 28px);
    overflow-y: auto; background: rgba(15, 23, 42, 0.88); backdrop-filter: blur(8px);
    border: 1px solid #334155; border-radius: 10px; padding: 14px; font-size: 13px;
  }}
  h1 {{ font-size: 14px; margin-bottom: 10px; color: #f8fafc; }}
  .ctrl {{ margin-bottom: 10px; }}
  .ctrl label {{ display: flex; justify-content: space-between; margin-bottom: 4px; color: #cbd5e1; }}
  input[type=range] {{ width: 100%; accent-color: #38bdf8; }}
  .cats {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 8px; }}
  .cat-btn {{
    display: flex; align-items: center; gap: 6px; background: #1e293b; border: 1px solid #334155;
    border-radius: 6px; padding: 4px 7px; cursor: pointer; color: #e2e8f0; font-size: 12px;
  }}
  .swatch {{ width: 10px; height: 10px; border-radius: 2px; display: inline-block; }}
  .hint {{ font-size: 11px; color: #94a3b8; margin-top: 10px; line-height: 1.4; }}
</style>
<script type="importmap">
{{
  "imports": {{
    "three": "https://unpkg.com/three@0.164.1/build/three.module.js",
    "three/addons/": "https://unpkg.com/three@0.164.1/examples/jsm/"
  }}
}}
</script>
</head>
<body>
<div id="canvas-wrap"></div>
<div id="panel">
  <h1>{title}</h1>
  <div class="ctrl">
    <label><span>Y Cutaway Clip</span><span id="clip-val">+150 mm</span></label>
    <input id="clip-slider" type="range" min="-140" max="150" value="0" step="2" />
  </div>
  <div class="ctrl">
    <label><span>Tube Opacity</span><span id="alpha-val">25%</span></label>
    <input id="alpha-slider" type="range" min="0" max="100" value="25" step="5" />
  </div>
  <div class="ctrl">
    <label><input id="rays-toggle" type="checkbox" checked /> Show Traced Rays</label>
  </div>
  <div class="cats" id="cat-toggles"></div>
  <div class="hint">Left-drag: orbit &middot; Right-drag: pan &middot; Scroll: zoom.<br/>Slide Y Cutaway to slice the OTA open live.</div>
</div>

<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';

const DATA = {scene_json};

const wrap = document.getElementById('canvas-wrap');
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b1120);

const camera = new THREE.PerspectiveCamera(40, window.innerWidth / window.innerHeight, 1, 8000);
const cx = DATA.center[0], cy = DATA.center[1], cz = DATA.center[2];
camera.position.set(cx + 520, cy - 820, cz + 260);
camera.up.set(1, 0, 0);

const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.localClippingEnabled = true;
wrap.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(cx, cy, cz);
controls.enableDamping = true;

scene.add(new THREE.AmbientLight(0xffffff, 0.55));
const dir1 = new THREE.DirectionalLight(0xffffff, 0.85);
dir1.position.set(600, -500, 900);
scene.add(dir1);
const dir2 = new THREE.DirectionalLight(0x93c5fd, 0.45);
dir2.position.set(-500, 600, -400);
scene.add(dir2);

const clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 0.0);
const categoryGroups = {{}};
const tubeMaterials = [];

for (const m of DATA.meshes) {{
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(m.vertices, 3));
  geom.setIndex(m.indices);
  geom.computeVertexNormals();

  const isClipped = (m.category === 'tube' || m.category === 'baffle' || m.category === 'focuser');
  const mat = new THREE.MeshStandardMaterial({{
    color: m.color,
    metalness: m.category === 'mirror' ? 0.65 : 0.25,
    roughness: m.category === 'mirror' ? 0.15 : 0.65,
    transparent: m.opacity < 0.99,
    opacity: m.opacity,
    side: THREE.DoubleSide,
    clippingPlanes: isClipped ? [clipPlane] : [],
  }});
  if (m.category === 'tube') tubeMaterials.push(mat);

  const mesh = new THREE.Mesh(geom, mat);
  mesh.name = m.name;
  if (!categoryGroups[m.category]) {{
    categoryGroups[m.category] = new THREE.Group();
    scene.add(categoryGroups[m.category]);
  }}
  categoryGroups[m.category].add(mesh);
}}

const rayGroup = new THREE.Group();
for (const rg of DATA.rays) {{
  const mat = new THREE.LineBasicMaterial({{ color: rg.color, transparent: true, opacity: 0.9 }});
  for (const flat of rg.lines) {{
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(flat, 3));
    rayGroup.add(new THREE.Line(g, mat));
  }}
}}
scene.add(rayGroup);

// Build category checkboxes
const catBox = document.getElementById('cat-toggles');
const catColors = {{ mirror:'#60a5fa', detector:'#f97316', tube:'#475569', baffle:'#334155', spider:'#94a3b8', focuser:'#64748b', mechanical:'#475569' }};
for (const cat of Object.keys(categoryGroups)) {{
  const btn = document.createElement('label');
  btn.className = 'cat-btn';
  btn.innerHTML = `<input type="checkbox" checked /> <span class="swatch" style="background:${{catColors[cat] || '#94a3b8'}}"></span>${{cat}}`;
  btn.querySelector('input').addEventListener('change', (e) => {{ categoryGroups[cat].visible = e.target.checked; }});
  catBox.appendChild(btn);
}}

const clipSlider = document.getElementById('clip-slider');
const clipVal = document.getElementById('clip-val');
function updateClip() {{
  const v = parseFloat(clipSlider.value);
  clipPlane.constant = v;
  clipVal.textContent = (v >= 0 ? '+' : '') + v + ' mm';
}}
clipSlider.addEventListener('input', updateClip);
updateClip();

const alphaSlider = document.getElementById('alpha-slider');
const alphaVal = document.getElementById('alpha-val');
alphaSlider.addEventListener('input', () => {{
  const a = parseFloat(alphaSlider.value) / 100.0;
  alphaVal.textContent = alphaSlider.value + '%';
  for (const mat of tubeMaterials) {{
    mat.opacity = a;
    mat.transparent = a < 0.99;
    mat.visible = a > 0.01;
  }}
}});

document.getElementById('rays-toggle').addEventListener('change', (e) => {{
  rayGroup.visible = e.target.checked;
}});

window.addEventListener('resize', () => {{
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
}});

function animate() {{
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}}
animate();
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path
