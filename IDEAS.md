# Project Board & Roadmap

Living project board for building a GPU-accelerated optical **telescope analyzer** in `telescope_sim` powered by our CUDA Chroma 0.6 fork.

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

## Phase 1 — Telescope Analyzer Core (`telescope_sim/`)

### [ ] Package Scaffolding & Material / Surface Library
- **Plan**:
  - [ ] Create `telescope_sim/` package layout: `optics/`, `geometry/`, `instruments/`, `sources/`, `analysis/`.
  - [ ] Optical glass catalog with Sellmeier dispersion curves: Borosilicate (primary), N-BK7, FPL-51, Schott flint/crown glasses (for coma corrector), fused silica (AR window / filter substrates).
  - [ ] Surface / coating library: RAQ ~94% Al+SiO$_2$ mirror coating, broadband AR coatings, factory matte-black tube paint (specular + diffuse), velvet flocking, black anodized aluminum, bare/beveled glass edges, silicon sensor reflectivity.
  - [ ] Parametric smooth-normal mesh generators: paraboloid mirror, elliptical flat mirror, spherical/aspheric singlet & doublet lenses, baffled cylinders, thin spider vanes, circular/rectangular apertures.
  - [ ] Composable `OpticalTrain` assembly placing OTA, focuser, optional coma corrector, optional filter wheel, and focal plane / camera with explicit per-run parameters.

---

## Phase 2 — Sky-Watcher Quattro 200P OTA Model

### [ ] 8" (200 mm) f/4 Imaging Newtonian (OTA Only)
Modeled after the **Sky-Watcher Quattro 200P** with realistic internal optics and stray-light mechanics:
- **Target reference specs**:
  - **Primary mirror**: ~200–205 mm clear aperture, 800 mm focal length (~f/3.9–f/4.0), parabolic figure ($z = r^2 / 4f$), borosilicate glass, ~94% RAQ reflective coating, modeled edge bevel, optional mirror clips, and toggleable rear primary-cell opening vs. light-seal cap (for rear light-leak diagnosis).
  - **Secondary mirror**: 70 mm minor-axis elliptical flat at 45° with geometric offset away from focuser and toward primary, 94% reflective face, bevel edge, secondary holder/stalk, and 4-vane spider.
  - **OTA & baffling**: ~235–240 mm ID, ~740–800 mm length tube with internal knife-edge baffles, front aperture ring, and configurable interior coating (factory matte-black paint with realistic grazing-incidence specular sheen vs. velvet flocking).
  - **2" Focuser**: Low-profile 2" drawtube (50.8 mm ID) with configurable drawtube travel so focus adjustment physically moves the drawtube (and any mounted corrector/camera) and accurately models drawtube protrusion into the OTA light cone (asymmetric vignetting + grazing lip reflections).
- **Verification**:
  - [ ] On-axis geometric focus matches 800 mm focal length to sub-micron precision with smooth normals.
  - [ ] Off-axis coma profile matches analytical Newtonian coma ($\propto \theta / F^2$).
  - [ ] Central obstruction (~34% linear / ~12% area) and off-axis vignetting match analytical expectations.

---

## Phase 3 — Illumination Sources & Focal-Plane Imaging

### [ ] Star-Field & Flat-Field Simulation Drivers
- **Plan**:
  - [ ] Single collimated star (on-axis or arbitrary field angle `(theta_x, theta_y)`).
  - [ ] Star-field generator (radial field-angle fan, uniform grid, or synthetic catalog across the ~2° APS-C field).
  - [ ] Flat-field generator (sky flat / flat-panel illumination over entrance pupil, plus wide-angle off-axis stray-light illumination).
  - [ ] Capture all photons reaching the focus tube / adjustable focal plane.

### [ ] Focal-Plane Image Viewer & Optical Diagnostics
- **Plan**:
  - [ ] Render 2D focal-plane images (configurable pixel grid or native sensor pixels) with linear, log, and asinh stretches; export PNG / FITS.
  - [ ] Optical diagnostics: spot diagrams vs. field angle, RMS & geometric spot radius, encircled energy (EE50 / EE80), through-focus sweep to locate best focus, and 2D / radial flat-field vignetting maps.
  - [ ] **PSF convolution (wave-optics diffraction)**: sample the Chroma 3D model on a pupil grid per field position to extract the true transmitted pupil mask $A(u, v)$ (secondary, 4-vane spider, mirror clips, drawtube protrusion, vignetting) and wavefront OPD $W(u, v)$, compute the diffraction PSF via 2D FFT ($|\mathcal{F}\{A\,e^{i 2\pi W/\lambda}\}|^2$), and convolve (with optional atmospheric seeing) to render realistic Airy rings, spider diffraction spikes, and clip/drawtube flares alongside Monte Carlo stray light and ghosts.

---

## Phase 4 — Direct vs. Indirect Light Attribution & Physical Origin Mapping

### [ ] Focal-Plane Component Decomposition & 3D Stray-Light Visualizer
- **Plan**:
  - [ ] Classify every detected focal-plane photon into:
    - **Direct (nominal)**: Primary → Secondary → (Corrector) → (Filter) → (Window) → Focal plane / Sensor.
    - **Optical ghosts**: Multi-bounce specular reflections between corrector lenses, filter, AR window, and sensor.
    - **Mechanical stray light**: Reflections/scattering from OTA wall, knife-edge baffles, focuser drawtube interior/lip, spider vanes, secondary holder/bevel, primary clips/edge, or rear light leaks.
  - [ ] Generate side-by-side focal-plane images for total, direct-only, indirect-only, and per-component contributions, plus indirect-to-direct contrast maps.
  - [ ] Map **physical origins** of indirect light: 3D surface heatmaps / scatter plots on the OTA & optical train showing where indirect photons scattered/reflected, plus deterministic 3D ray-track replay for selected focal-plane regions.

---

## Phase 5 — Sky-Watcher Quattro 4-Element Coma Corrector

### [ ] Adjustable 2" Aplanatic f/4 Coma Corrector
- **Target reference specs** (modeled after the Sky-Watcher Quattro / GPU 4-element 1.0× design):
  - 4-element aplanatic GPU-style spherical design (FPL-51 ED + Schott glass elements), ~1.0× magnification, **55 mm** nominal backfocus from M48 camera-side shoulder, housed in a 2" barrel.
  - Optimize an open 4-element GPU-style spherical prescription specifically for our 200 mm f/4 (800 mm FL) paraboloid (e.g., via SciPy damped least-squares ray optimization) to achieve realistic diffraction-limited correction across the 28.3 mm APS-C image circle.
- **Plan**:
  - [ ] Implement the 4-element lens stack with fine tessellation (~0.5–1 mm triangle edges on tight-radius surfaces) + smooth vertex normals so chord sagitta error stays negligible across all 8 air–glass interfaces, with AR-coated surfaces, blackened lens edges, internal spacers, and 2" barrel housing.
  - [ ] Make corrector insertion depth inside the 2" focuser drawtube and corrector-to-sensor backfocus spacing independently adjustable per simulation.
  - [ ] Verify coma/astigmatism reduction across the APS-C field vs. bare Newtonian, plus backfocus-spacing sensitivity and ghosting behavior.

---

## Phase 6 — Mono ZWO APS-C Camera Body & Active Sensor

### [ ] ZWO ASI2600MM Pro-Style Camera Model
- **Target reference specs**:
  - **Sensor**: Sony IMX571 mono APS-C active surface — **23.5 × 15.7 mm** (28.3 mm diagonal), **6248 × 4176** pixels (**3.76 µm** pitch), wavelength-dependent QE (~91% peak), and realistic silicon reflectivity (for sensor-to-window/filter ghosting).
  - **Protective window**: D60 × 2 mm AR-coated clear window.
  - **Camera body**: 17.5 mm flange focal distance, M54/M48/M42 adapter geometry, anodized internal sensor chamber.
- **Plan**:
  - [ ] Model the camera body, AR window, and active sensor plane as a Chroma `Detector` surface.
  - [ ] Bin detected sensor hits directly into the 6248 × 4176 pixel array, preserving full direct/indirect attribution per pixel.
  - [ ] Support fast-iteration photon budgets alongside full-resolution renders: configurable pixel binning (e.g., 256×170 or 512×342) for flat fields and stray-light maps, full-resolution (3.76 µm) cropped ROIs around stars for PSF/spot analysis, and `use_weights=True` + Russian roulette for resolving faint ($10^{-4}$–$10^{-6}$) optical ghosts and multi-bounce stray light.

---

## Phase 7 — Filter Wheel with LRGBSHO Filters

### [ ] ZWO EFW (7×36 mm) + LRGBSHO Filter Set
- **Target reference specs**:
  - **Filter wheel**: ZWO EFW 7×36 mm geometry (**20 mm** optical path thickness, 36 mm unmounted filters, ~2 mm fused-silica substrate, carousel aperture/baffle), fitting the 55 mm coma-corrector backfocus budget (`17.5 mm camera + 20 mm EFW + 17.5 mm spacers`, adjusted for ~0.67 mm glass focus shift).
  - **Filters**:
    - Broadband: **L** (UV/IR cut ~400–690 nm), **R**, **G**, **B**.
    - Narrowband: **SII** (672.4 nm), **H$\alpha$** (656.3 nm), **OIII** (500.7 nm) with configurable bandpass (e.g., 3 nm or 7 nm FWHM).
- **Plan**:
  - [ ] Implement switchable filter-wheel slot selection (7 filters + open/empty slot) per simulation.
  - [ ] Model dielectric transmission + out-of-band reflection on the filter substrate so realistic filter halos, focus shift, and angle-of-incidence effects in the f/4 cone are captured.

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
