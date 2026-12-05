# Project Board & Roadmap

Living project board for building a GPU-accelerated optical **telescope analyzer** in `telescope_sim` powered by our CUDA Chroma 0.7 fork.

---

## Phase 0 — Chroma Engine Enablers (`chroma/`) *(Completed)*

General-purpose optical transport features implemented in Chroma to simulate an imaging telescope accurately and attribute focal-plane light to physical origins.

### [x] Smooth Surface Normals for Curved Optics
- **Implemented**: Optional per-vertex or per-triangle-corner `normals` on `Mesh` (`chroma/geometry.py`), rotated in `Geometry.flatten()`, uploaded in `GPUGeometry` (`chroma/gpu/geometry.py`), and barycentrically interpolated in `fill_state` (`chroma/cuda/photon.h`) with grazing-angle safety and zero-normal flat fallback. Verified in `chroma/test/test_smooth_normals.py` (paraboloid focus, rotated/displaced optics, and mixed smooth+flat spherical lens refraction).

### [x] Lightweight GPU Path / Stray-Light Attribution
- **Implemented**: `PathAttribution` (`chroma/event.py`), per-step GPU bounce/stray/FNV-1a path-hash recording in `propagate` & `propagate_persistent` (`chroma/cuda/propagate.cu`, `chroma/gpu/photon.py`, `chroma/sim.py`) driven by `solid_nominal_masks` + `gpu_geometry.solid_id_map`, GPU `gather_attribution`, and deterministic sparse 3D track replay (`Simulation.replay_tracks`) via `rng_photon_ids`. Verified in `chroma/test/test_attribution.py`.

### [x] Extended GPU Photon Sources (Star Fields & Flat Fields)
- **Implemented**: `collimated_star_field`, `flat_field_aperture` (Lambertian & uniform solid-angle, with annular `min_half_angle` stray-light support), and tabulated polychromatic `spectrum` CDF sampling in `chroma/cuda/sources.cu` and `chroma/gpu/sources.py`. Verified in `chroma/test/test_gpu_sources_and_pipeline.py`.

### [x] Fine Wavelength Grids & Interference Filter Optics
- **Implemented**: Configurable `wavelengths` grid on `Simulation.__init__` (`chroma/sim.py`) and pure Snell refraction (`refract_at_boundary`) for `SURFACE_DICHROIC` with `transmissive=1` (`chroma/cuda/photon.h`) so AR coatings and angle-shifted narrowband interference filters do not double-count uncoated Fresnel reflection. Verified in `chroma/test/test_filter_optics.py`.

---

## Phase 1 — Telescope Analyzer Core (`telescope_sim/`) *(Completed)*

### [x] Package Scaffolding & Material / Surface Library
- **Implemented**:
  - [x] Package layout (`telescope_sim/`): `optics/`, `geometry/`, `instruments/`, `sources/`, `analysis/` (`pyproject.toml`, editable `.pth` in `chroma_venv`).
  - [x] Optical glass catalog (`telescope_sim/optics/materials.py`): 3-term Sellmeier dispersion for `borosilicate`, `fused_silica`, `n_bk7`, `fpl51`, `n_sf2`, `n_sf5`, `n_lak9`, `n_sk16`, plus `air`, `vacuum_lossless`, and `opaque_metal`.
  - [x] Surface / coating library (`telescope_sim/optics/surfaces.py`): `raq_mirror_coating`, `ideal_mirror`, transmissive `broadband_ar_coating` / `ideal_ar_coating` (`SURFACE_DICHROIC`), `matte_black_paint`, `velvet_flocking`, `black_anodized_aluminum`, `bare_glass_edge`, `blackened_glass_edge`, `ideal_absorber`, `ideal_detector`, and `silicon_sensor`.
  - [x] Parametric smooth-normal mesh generators (`telescope_sim/geometry/meshes.py`, `transforms.py`): `paraboloid_mirror_mesh`, `elliptical_mirror_mesh` (45° cylinder-cut + analytic face normal), `spherical_lens_mesh`, `hollow_cylinder_mesh`, `hollow_cylinder_arc_mesh`, `knife_edge_baffle_mesh`, `spider_vanes_mesh`, `box_mesh`, `disk_mesh`, `rect_plane_mesh`.
  - [x] Composable `OpticalTrain` assembly (`telescope_sim/geometry/train.py`) tracking named solids, transforms, categories, and `solid_nominal_masks()` for GPU path attribution.

---

## Phase 2 — Sky-Watcher Quattro 200P OTA Model *(Completed)*

### [x] 8" (200 mm) f/4 Imaging Newtonian (OTA Only)
Implemented in `telescope_sim/instruments/quattro200p.py` (`Quattro200PConfig`, `build_quattro200p`):
- **Primary mirror**: 200 mm clear / 205 mm OD, 800 mm FL (f/4.0) smooth-normal paraboloid, borosilicate blank, RAQ ~94% coating, bevel/edge, 3 toggleable mirror clips, toggleable rear light-seal cap.
- **Secondary mirror**: 70 mm minor-axis 45°-cylinder-cut elliptical flat with 4.375 mm geometric offset, analytic face normal, secondary holder, and 4-vane spider.
- **OTA & baffling**: 235 mm ID × 745 mm tube with focuser side port, 6 internal knife-edge baffles, front aperture ring, and configurable interior coating (`matte_black`, `flocking`, `ideal_absorber`).
- **2" Focuser**: Movable 50.8 mm ID drawtube (`focuser_travel_mm`) and adjustable focal-plane defocus (`focal_plane_offset_mm`).
- **Verification** (`tests/test_phase1_phase2.py`):
  - [x] On-axis geometric focus matches 800 mm focal length to sub-micron precision (`RMS = 0.09 µm`).
  - [x] Off-axis coma profile matches analytical Newtonian coma ($L_t = 3\theta f / 16 F^2$).
  - [x] Central obstruction (~12.25% area), drawtube protrusion vignetting, and APS-C off-axis vignetting verified.

---

## Phase 3 — Illumination Sources & Focal-Plane Imaging *(Completed)*

### [x] Star-Field & Flat-Field Simulation Drivers
- **Implemented** (`telescope_sim/sources/illumination.py`):
  - [x] `single_star` (on-axis or arbitrary `(theta_x_deg, theta_y_deg)`).
  - [x] `star_field`, `radial_star_fan`, `synthetic_star_catalog`, and `blackbody_spectrum`.
  - [x] `flat_field` (sky/panel Lambertian flat + annular `min_half_angle_deg` stray-light illumination).
  - [x] `capture_focal_plane` returning `FocalPlaneHits` in local `(u, v) = (z - z_sec, y)` coordinates with optional GPU `PathAttribution`.

### [x] Focal-Plane Image Viewer & Optical Diagnostics
- **Implemented** (`telescope_sim/analysis/imaging.py`, `diagnostics.py`, `psf.py`, `visualize.py`, verified in `tests/test_phase3.py` and `scripts/demo_quattro_showcase.py`):
  - [x] 2D focal-plane binning (`bin_hits_to_image`), stretches (`linear`, `sqrt`, `log`, `asinh`), and PNG / FITS export (`save_png`, `save_fits`).
  - [x] Optical diagnostics: `spot_diagram_sweep` + `plot_spot_diagram_grid`, RMS/geo radius & EE50/EE80/EE95, `through_focus_sweep` + `plot_through_focus`, and `flat_field_vignetting` + `plot_vignetting`.
  - [x] Wave-optics diffraction PSF (`compute_diffraction_psf`, `convolve_with_seeing`, `plot_diffraction_psf`): extracts exact 3D Chroma transmitted pupil mask $A(x,y)$ and wavefront OPD $W(x,y)$ via masked sparse least-squares slope integration, then 2D FFT for Airy rings, spider diffraction spikes, and clip flares.
  - [x] Geometry visualization: Chroma GPU interactive viewer (`scripts/view_quattro.py`, `launch_chroma_viewer`), technical XZ/XY/zoom cutaway PNG with Chroma-traced rays (`plot_ota_cutaway`), and self-contained Three.js interactive web 3D viewer with live cutaway slider (`export_web_viewer_html`).

---

## Phase 4 — Direct vs. Indirect Light Attribution & Physical Origin Mapping *(Completed)*

### [x] Focal-Plane Component Decomposition & 3D Stray-Light Visualizer
- **Implemented** (`telescope_sim/analysis/attribution.py`, `telescope_sim/sources/illumination.py`, `telescope_sim/analysis/diagnostics.py`, verified in `tests/test_phase4_phase5.py` and `scripts/demo_phase4_phase5.py`):
  - [x] `classify_hits` & `AttributionReport`: classifies every detected focal-plane photon into **Direct (nominal)**, **Optical ghosts** (specular reflections on lenses/filters/windows/detector or extra mirror bounces), and **Mechanical stray light** (OTA wall, baffles, focuser drawtube/housing, spider, secondary holder, clips, corrector spacers/barrel, mirror diffuse scatter, or direct sky bypass), with automatic expected nominal bounce inference (`infer_expected_direct_bounces`) and per-component / per-category flux budgets.
  - [x] `decompose_focal_plane` & `plot_attribution_decomposition`: generates total, direct-only, indirect-only, optical-ghost, mechanical-stray, per-component focal-plane images, `log10(Indirect / Direct)` contrast maps, and an indirect-light budget bar chart.
  - [x] `plot_stray_light_origins_3d` & `replay_focal_plane_roi`: maps 3D physical scatter/reflection origins (`stray_pos`) onto the XZ OTA cutaway, 3D origin cloud, and axial $z$-distribution histogram, with deterministic Philox-4x32-10 3D ray-track replay for any focal-plane ROI, light class, or component.
  - [x] Added `direct_only=True` filtering to `spot_diagram_sweep` and `FocalPlaneHits.subset()` / `photon_indices` / `photon_id_offset` support in `capture_focal_plane`.

---

## Phase 5 — Sky-Watcher Quattro 4-Element Coma Corrector *(Completed)*

### [x] Adjustable 2" Aplanatic f/4 Coma Corrector
- **Implemented** (`telescope_sim/instruments/coma_corrector.py`, integrated in `telescope_sim/instruments/quattro200p.py`, verified in `tests/test_phase4_phase5.py` and `scripts/demo_phase4_phase5.py`):
  - [x] Optimized 4-element GPU-style spherical prescription (`QUATTRO_GPU_ELEMENTS`: `N-BK7` / Ohara `S-FPL51` ED / `N-SF2` / `N-SK16`, 44 mm clear aperture, ~1.00× magnification, **55.0 mm** nominal M48-shoulder backfocus, 95.39 mm barrel) achieving 1.17 µm on-axis RMS and 5.91 µm RMS at 0.95° APS-C corner (~6–7× coma reduction vs. bare f/4 Newtonian) with polychromatic correction across 450–656 nm.
  - [x] Fine tessellation (`n_rad=36, n_phi=144`, ~0.6–0.96 mm edges) + smooth vertex normals across all 8 air–glass interfaces, configurable AR coatings (`broadband`, `ideal`, `uncoated`), blackened/bare lens edges, internal blackened spacer rings, 2" barrel housing, front retaining lip, and M48 flange.
  - [x] Independently adjustable `insertion_offset_mm` (inside the 2" focuser drawtube) and `backfocus_offset_mm` (M48 shoulder to focal plane), plus `Quattro200PConfig.with_coma_corrector(...)` convenience constructor.
  - [x] Verified coma/astigmatism reduction, ~1.0× scale, ±2 mm backfocus sensitivity, and inter-lens optical ghost attribution + 3D multi-bounce track replay.

---

## Phase 6 — Mono ZWO APS-C Camera Body & Active Sensor *(Completed)*

### [x] ZWO ASI2600MM Pro + Ogma Z'Tilter Camera Model
- **Implemented** (`telescope_sim/instruments/camera.py`, `telescope_sim/analysis/imaging.py`, integrated in `telescope_sim/instruments/quattro200p.py`, verified in `tests/test_phase6_phase7.py` and `scripts/demo_phase6_phase7.py`):
  - [x] **Sony IMX571 mono APS-C active sensor**: 23.5 × 15.7 mm (28.3 mm diagonal), 6248 × 4176 pixels (3.76 µm pitch), wavelength-dependent QE (~91% peak) and realistic 8% specular + 1% diffuse silicon reflectivity (`silicon_sensor`) for sensor-to-window/filter ghosting.
  - [x] **Protective AR window**: D60 × 2.0 mm AR-coated fused-silica window (`optical_flat_mesh`, `broadband_ar_coating`, blackened rim) with ~0.63 mm paraxial glass focus shift.
  - [x] **Ogma Z'Tilter + camera body**: Zero-added-backfocus replacement for the stock 5 mm ZWO tilt plate (maintaining 17.5 mm flange focal distance) with configurable `tilt_u_arcmin` / `tilt_v_arcmin`, 90 mm OD camera body, and anodized internal sensor chamber.
  - [x] **Native, binned & ROI imaging**: `bin_hits_to_sensor` (native 6248 × 4176 or configurable fast-iteration binning), `bin_hits_to_roi` (full-resolution 3.76 µm cropped star ROIs), `bin_attribution_to_sensor` (per-pixel direct/ghost/mechanical maps), and verified `use_weights=True` faint ghost resolution.

---

## Phase 7 — Filter Wheel with LRGBSHO Filters & 12" Flocked Lens Hood *(Completed)*

### [x] ZWO 7×2" EFW + Antlia LRGB Dark & 4.5 nm EDGE SHO + Flocked M48 Spacer + 12" Flocked Lens Hood
- **Implemented** (`telescope_sim/instruments/filter_wheel.py`, `telescope_sim/optics/surfaces.py`, `telescope_sim/instruments/quattro200p.py`, verified in `tests/test_phase6_phase7.py` and `scripts/demo_phase6_phase7.py`):
  - [x] **ZWO 7×2" EFW & flocked adjustable M48 spacer**: 17.5 mm velvet-flocked adjustable M48 spacer + 20.0 mm ZWO 7×2" EFW (M54 ports, 2" M48×0.75 filter cell with 45 mm clear aperture, external wheel housing lobe) + 17.5 mm ASI2600MM/Ogma Z'Tilter = exact 55.0 mm mechanical backfocus, with `Quattro200PConfig.with_imaging_train(..., auto_focus=True)` automatically compensating the ~1.26 mm combined glass focus shift.
  - [x] **Antlia 7-filter set + open slot** (`ANTLIA_FILTER_SET`, switchable per simulation):
    - **Antlia LRGB Dark series** (2.0 mm quartz, OD4.5 blocking, ≥96–97.5% peak T): `L` (390–710 nm), `R` (595–705 nm), `G` (495–605 nm), `B` (410–505 nm).
    - **Antlia 4.5 nm EDGE narrowband** (2.0 mm quartz, OD5 blocking, ~90% peak T): `SII` (671.6 nm), `Ha` (656.3 nm), `OIII` (500.7 nm), with `recommended_wavelengths_for_filter` (0.5 nm fine grid).
  - [x] **Dielectric interference filter physics** (`interference_filter_surface`, `bandpass_transmission_curve`): `SURFACE_DICHROIC` (`transmissive=1`) with pure Snell refraction, out-of-band dielectric reflection (for filter halos/ghosts), and angle-of-incidence blue-shift ($\lambda_{\text{eff}}(\theta) = \lambda_0 \sqrt{1 - \sin^2\theta / n_{\text{eff}}^2}$) verified in the f/4 beam.
  - [x] **Optional default-on 12" flocked lens hood** (`include_lens_hood: bool = True`): 304.8 mm (12") length, inner diameter equal to OTA tube outer diameter (238.0 mm), velvet-flocked interior (`velvet_flocking`), eliminating the 15°–45° Newtonian direct sky leak without vignetting APS-C.

---

## Engine Scaling Backlog (`chroma/`)

### [ ] Support Complex Instanced Geometries
- **Goal**: Scale cleanly to scenes with large repeated arrays (e.g., segmented primary mirrors, lenslet arrays, dense PMT/SiPM arrays) and large enclosing structures (tubes, baffles, housings) without blowing up VRAM, L2 cache, or warp divergence.
- **When to prioritize**: Only when target geometries actually demand high instance counts or large enclosing volumes; minimal benefit for scenes with a small number of unique optics.
- **Effort**: High.
- **Where in Chroma**: `chroma/geometry.py`, `chroma/bvh/`, `chroma/cuda/intersect.h`, `chroma/cuda/mesh.h`, `chroma/cuda/propagate.cu`, `chroma/gpu/geometry.py`, `chroma/gpu/photon.py`.
- **Components**:
  - [ ] **Two-Level BVH Mesh Instancing (TLAS / BLAS)**: Deduplicate identical `Solid` meshes by content hash, build one local-space bottom-level BVH (BLAS) per unique mesh, and trace rays through a top-level instance BVH (TLAS) with per-instance transforms and material/surface bindings.
  - [ ] **Compact / Stackless Traversal for Two-Level Descent**: Eliminate or drastically shrink the per-thread BVH traversal stack (e.g., restart-trail or stackless skip-link traversal) so TLAS→BLAS transitions and wavefront state switching do not spill registers/local memory.
  - [ ] **In-Warp Mode-Sorted Wavefront Scheduling**: Maintain per-warp work queues (`FULL` / `DESCENT` / `READY` / `BULK`) so all 32 lanes execute the same traversal or physics mode together instead of diverging across top-level traversal, instanced-mesh descent, and empty-space bulk steps.
  - [ ] **Analytic Primitives & Enclosing-Volume Empty-Core Skip**: Intersect simple analytic shapes (e.g., axis-aligned boxes) directly without triangle meshes, and skip traversing an enclosing baffle/tube/housing instance whenever a ray remains inside its certified empty interior.
