# AGENTS.md — Telescope Sim & Chroma Workspace

This file bootstraps agent sessions working in the `telescope_sim` repository.

## Repository Layout

- Root git repo: `.` (`telescope_sim`)
- `IDEAS.md`: project board and phased roadmap for the telescope analyzer and supporting Chroma enhancements.
- `telescope_sim/`: telescope optical/mechanical models (`optics/`, `geometry/`, `instruments/`, `sources/`, `analysis/`), Sky-Watcher Quattro 200P OTA + default-on 12" flocked lens hood + 4-element GPU-style coma corrector + 17.5 mm flocked M48 spacer + ZWO 7×2" EFW (Antlia LRGB Dark & 4.5 nm EDGE SHO) + ZWO ASI2600MM Pro / Ogma Z'Tilter, GPU illumination drivers, focal-plane/sensor imaging & diagnostics, direct/indirect stray-light & ghost attribution, 3D origin mapping, wave-optics diffraction PSF, and geometry visualizers.
- `scripts/`: runnable CLI tools (`scripts/view_quattro.py` for Chroma's interactive GPU 3D viewer with `--coma-corrector`, `--imaging-train`, `--filter`, `--no-hood`, `scripts/demo_quattro_showcase.py` for Phase 1–3, `scripts/demo_phase4_phase5.py` for Phase 4–5, `scripts/demo_phase6_phase7.py` for Phase 6–7 full imaging train & lens hood showcase).
- `tests/`: unit & physics verification tests for `telescope_sim/` (`tests/test_phase1_phase2.py`, `tests/test_phase3.py`, `tests/test_phase4_phase5.py`, `tests/test_phase6_phase7.py`).
- `chroma/`: git submodule containing **Chroma 0.7** (GPU-accelerated optical photon Monte Carlo), installed in editable mode into `chroma_venv/`. Modifying `chroma/` is expected and encouraged as needed; commit changes inside `chroma/` before updating the submodule pointer in the root repo. Legacy container recipes live in `chroma/containers/`.
- `chroma_venv/`: local Python 3.14 virtual environment (untracked; do not commit).
- `test_optical_transport.py`: fast end-to-end optical transport verification script (Fresnel transmission/reflection through a glass slab, transit times, and detector channel hits).

## Environment & Tooling

- **Python**: `./chroma_venv/bin/python` (Python 3.14, NumPy 2.5+, SciPy, Matplotlib, Astropy, Pillow, PyCUDA 2026+, pytools 2026+).
- **GPU / CUDA**: NVIDIA GeForce RTX 3090 (`sm_86`), CUDA 13.4 toolkit installed at `/opt/cuda` (`/opt/cuda/bin/nvcc`, `/opt/cuda/lib64/libcurand.so.10`).
- **Command execution**:
  - CUDA/PyCUDA commands need access to `/opt/cuda` and GPU device nodes (outside the default sandbox).
  - Always invoke `./chroma_venv/bin/python ...` directly (avoid wrapping in shell `for` loops, pipes, or `$VAR` expansions) so prefix-based command approval works smoothly.
- **Optional dependencies NOT installed**:
  - **Geant4** (`chroma.generator._g4chroma`, `chroma.generator.mute`) is not built. `Simulation(geo)` defaults to `geant4_processes=0` and raises a clear `RuntimeError` if Geant4 generation is requested without it.
  - **CERN ROOT** (`ROOT`) is not installed. `chroma.io.root` and `chroma.histogram.root` remain optional; core Chroma, `chroma.histogram`, `chroma.parabola`, and the physics test suite do not require ROOT.

## Chroma Architecture & Conventions

- **Units**: length in **mm**, time in **ns**, wavelength in **nm**, `SPEED_OF_LIGHT = 299.792458 mm/ns` (see `chroma/chroma/cuda/physical_constants.h`).
- **Optical physics**:
  - Dielectric boundaries (`chroma/chroma/cuda/photon.h`) use algebraic Fresnel reflection/transmission with explicit TIR and **coherent linear $s$/$p$ polarization projection** (matching Geant4).
  - Transit times in dispersive media use **group velocity** $v_g = c / (n - \lambda\,\mathrm{d}n/\mathrm{d}\lambda)$ computed from the material's refractive index table.
  - Up to 256 unique materials (`0..255`) and 255 unique surfaces (`0..254`, with `0xFF` = no surface).
- **Typical simulation workflow**:
  1. Define `Material` and `Surface` optics (`chroma/chroma/geometry.py`). Note that the built-in `chroma.geometry.vacuum` has finite `absorption_length = 1e6` mm and `scattering_length = 1e6` mm; define a custom material if you need lossless propagation.
  2. Build triangle meshes (`chroma/chroma/make.py`, `chroma/chroma/stl.py`, or custom `Mesh(vertices, triangles)`), wrap in `Solid`, and add to a `Geometry` or `Detector` (`chroma/chroma/detector.py`).
  3. Build the BVH with `create_geometry_from_obj(det, update_bvh_cache=False)` (`chroma/chroma/loader.py`).
  4. Use `with Simulation(geo, seed=...) as sim:` (`chroma/chroma/sim.py`; defaults to `geant4_processes=0`) and call `sim.simulate([photons], ...)`:
     - `keep_photons_end=True`: retain final `Photons` positions, directions, times, and bitmask `flags` (`chroma/chroma/event.py`).
     - `keep_flat_hits=True`: retain per-channel detected photon hits (`ev.flat_hits`).
     - `run_daq=True`: run `GPUDaq` to populate `ev.channels` (defaults to `False`).
     - `photon_tracking=True` (on `Simulation.__init__`): record step-by-step photon tracks in `ev.photon_tracks`.
- **CUDA kernels**: `chroma/chroma/cuda/` (`propagate.cu`, `photon.h`, `bvh.cu`, `daq.cu`, `pdf.cu`, `mesh.h`, `intersect.h`, `geometry.h`, `interpolate.h`, `random.h`, `linalg.h`, `matrix.h`, `rotate.h`, etc.), JIT-compiled via `pycuda.compiler.SourceModule` in `chroma/chroma/gpu/tools.py`.

## Verification Commands

Run from the repository root:

- **Telescope Sim unit & physics verification suite** (~30s; Sellmeier glass catalog, parametric smooth-normal meshes, Quattro 200P sub-micron focus, analytical Newtonian coma, central obstruction, drawtube vignetting, imaging/FITS/PNG, through-focus, diffraction PSF, cutaway/web export, Phase 4 stray-light attribution/replay, and Phase 5 4-element coma corrector & optical ghosts):
  ```bash
  ./chroma_venv/bin/python -m unittest discover -s tests
  ```
- **Interactive Chroma GPU 3D viewer for Quattro 200P**:
  ```bash
  ./chroma_venv/bin/python scripts/view_quattro.py
  ```
- **Full Phase 1–3 Quattro 200P showcase** (~25s; outputs under `outputs/quattro200p_showcase/`):
  ```bash
  ./chroma_venv/bin/python scripts/demo_quattro_showcase.py
  ```
- **Phase 4–5 stray-light attribution & coma corrector showcase** (~12s; outputs under `outputs/phase4_phase5_showcase/`):
  ```bash
  ./chroma_venv/bin/python scripts/demo_phase4_phase5.py
  ```
- **Phase 6–7 full imaging train & 12" flocked lens hood showcase** (~12s; outputs under `outputs/phase6_phase7_showcase/`):
  ```bash
  ./chroma_venv/bin/python scripts/demo_phase6_phase7.py
  ```
- **End-to-end optical transport smoke test** (~2s):
  ```bash
  ./chroma_venv/bin/python test_optical_transport.py
  ```
- **Full Chroma unittest suite** (~50s, 86 active tests + 4 skips for Geant4/ROOT/upstream; includes CUDA math, optics, reemission/WLS, BVH/SAH, smooth normals, path attribution/replay, GPU sources/pipelining, fine-grid filter optics, detector, PDF, and core Python tests):
  ```bash
  ./chroma_venv/bin/python -m unittest discover -s chroma/test -t chroma
  ```
- **Targeted optical physics tests** (~4s; specular normal incidence, Brewster + coherent polarization, TIR, dispersive group velocity, diffuse Lambertian, dichroic, thin-film complex, bulk absorption/weighted scattering, axis-aligned culling, negative DAQ times, `ncopies > 1`):
  ```bash
  ./chroma_venv/bin/python -m unittest test.test_optics test.test_reemission
  ```

## Telescope Modeling & Design Guidelines

- **Separation of concerns**:
  - Put **general-purpose engine capabilities** in `chroma/` (e.g., smooth vertex-normal interpolation, GPU source kernels, lightweight bounce/surface attribution, configurable wavelength-table grids, interference/AR surface physics) with unit tests in `chroma/test/`.
  - Put **telescope-specific code** in `telescope_sim/` (optical prescriptions, glass/coating libraries, parametric OTA/corrector/EFW/camera meshes, focal-plane imaging, PSF & stray-light analyzers).
- **Coordinate & unit conventions**:
  - Use Chroma's native units everywhere: **mm**, **ns**, **nm**.
  - Standard OTA frame: primary mirror optical axis along **$+z$** (light entering from $+z$ toward $-z$), primary mirror vertex at **$(0, 0, 0)$**, and focuser drawtube axis along **$+x$** (secondary reflects $-z \to +x$). Keep component builders defined in local coordinates and placed via explicit rigid transforms.
- **Optical & mechanical fidelity**:
  - Curved optical surfaces (parabolic primary, spherical/aspheric corrector lenses) must use **smooth normals** (interpolated vertex normals or analytic normals), not flat triangle facets, so spot diagrams and PSFs are free of tessellation artifacts.
  - Use dispersive refractive-index tables (Sellmeier / Schott glass formulas) and fine enough wavelength sampling to resolve narrowband filters (e.g., 3 nm H$\alpha$/OIII/SII cannot be resolved on Chroma's default 5 nm `standard_wavelengths` grid).
  - Model mechanical/interior surfaces (OTA walls, knife-edge baffles, focuser drawtube, spider vanes, lens/mirror edges, camera chamber) with realistic non-zero specular + diffuse reflectivity rather than ideal 100% black absorbers so indirect/stray light and ghosting are physically captured.
- **Parameterized per-simulation configuration**:
  - Focuser drawtube position, coma corrector insertion & backfocus spacing, active filter-wheel slot, and focal-plane/camera placement must be adjustable per simulation without hardcoding geometry.
- **Stray-light & path attribution pattern**:
  - Combine lightweight GPU surface/bounce tagging during high-statistics runs ($10^7+$ photons) with `Photons.index` and deterministic Philox-4x32-10 RNG so any subset of indirect/ghost hits can be re-simulated with `photon_tracking=True` to inspect exact 3D trajectories on demand.
- **Git commit cadence**:
  - Make a clean git commit after each substantial change — at least once per completed phase in `IDEAS.md` (committing changes inside `chroma/` first before updating the submodule pointer in the root `telescope_sim` repo).

## Session Workflow & Handoff

- **Start of session**: Read `IDEAS.md` and run `git log -n 5` to see what phases are completed, what APIs exist, and what is next.
- **End of phase / handoff**:
  - Check off completed items in `IDEAS.md` with brief implementation summaries and file paths so the next session does not have to rediscover them.
  - Update `AGENTS.md` whenever new verification commands, top-level packages, or component coordinate/interface conventions are established.
- **Generated outputs**: Write rendered focal-plane PNGs, FITS files, and diagnostic plots to `outputs/` (gitignored) rather than cluttering the repository root.

## Modernization Pitfalls to Watch For

Chroma was originally written for older Python 3 / NumPy 1.x / CUDA 9–10. When touching untouched code, watch for:

- **NumPy 2.x breaking changes**:
  - Removed scalar aliases (`np.float`, `np.bool`, `np.int`), `np.asfarray`, `np.fromstring` on bytes, and `np.linalg.linalg`.
  - Strict unsigned integer bounds (`np.uint32(0xFFFF << 28)` raises `OverflowError`; mask with `& 0xFFFFFFFF`).
  - `np.unique(arr, return_inverse=True)` preserves input array shape instead of flattening `inverse`.
  - `np.ediff1d` enforces `same_kind` casting on `to_begin`/`to_end`.
  - `np.cross` no longer accepts mixed 2D and 3D vectors.
- **`uncertainties` 3.x**: use 2-arg `ufloat(val, err)` / `uarray(vals, errs)` and property `.std_dev` (not `.std_dev()`).
- **CUDA 13+**:
  - Built-in math symbols (such as `norm`) can collide with `extern "C"` kernel names.
  - Keep all device literals single-precision (`1.0f`, `1e-6f`, `sqrtf`, `expf`) to avoid accidental FP64 promotion on Ampere (`sm_86`).
- **Dependencies**:
  - Do not re-pin `pytools==2022.1.2` in `chroma/setup.py`; `pycuda 2026+` requires modern `pytools` and `typing_extensions`.
