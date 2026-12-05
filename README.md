# telescope_sim

A GPU-accelerated optical photon Monte Carlo **telescope analyzer** built on a modernized CUDA **Chroma 0.7** fork (`chroma/`). Designed for end-to-end physical simulation of astronomical imaging telescopes — from geometric aberrations, coma correction, and wave-optics diffraction PSFs to APS-C vignetting, inter-lens optical ghosts, and 3D mechanical stray-light origin mapping.

The flagship reference instrument is a fully modeled **Sky-Watcher Quattro 200P** (8" / 200 mm, f/4 imaging Newtonian) complete with a 12" velvet-flocked lens hood, 4-element GPU-style coma corrector, 17.5 mm flocked M48 spacer, **ZWO 7×2" EFW** (Antlia LRGB Dark & 4.5 nm EDGE SHO filters), and **ZWO ASI2600MM Pro** (Sony IMX571 mono APS-C sensor) on an **Ogma Z'Tilter**.

Whether you are an **astrophotographer or ATM (amateur telescope maker)** wondering whether flocking your tube or adding a dew shield is worth the effort, or a **scientific programmer / optical engineer** building custom GPU-accelerated ray-tracing pipelines, `telescope_sim` traces millions of physical photons per second on an NVIDIA GPU through exact 3D mechanical and optical geometry.

---

## Capabilities Showcase

All figures below were generated directly by `telescope_sim` on an NVIDIA RTX 3090 in under a minute via [`scripts/generate_readme_assets.py`](scripts/generate_readme_assets.py).

### 0. Geometry Design & Visualization

Every optical and mechanical part is constructed parametrically in local coordinates and assembled into a composable `OpticalTrain` — 51 distinct solids and 134,138 triangles in the full Quattro 200P imaging train. Curved optical surfaces (the f/4 parabolic primary mirror and all 8 spherical air–glass interfaces of the 4-element coma corrector) carry **smooth interpolated vertex normals** so ray reflections and refractions are free of triangle tessellation artifacts.

![Quattro 200P Full Imaging Train Cutaway](docs/images/00_geometry_cutaway.png)

- **For telescope enthusiasts**: Inspect exact clearances, secondary mirror offset (4.375 mm away from the focuser), drawtube protrusion into the light path, 55.0 mm mechanical backfocus spacing (`17.5 mm` flocked M48 spacer + `20.0 mm` ZWO 7×2" EFW + `17.5 mm` ASI2600MM/Ogma Z'Tilter), and the 12" flocked lens hood.
- **For programmers**: Build and swap configurations in one line, then inspect them via engineering XZ/XY cutaways (`plot_ota_cutaway`), a self-contained Three.js interactive web viewer (`export_web_viewer_html`), or Chroma's real-time CUDA ray-traced 3D viewer (`scripts/view_quattro.py --imaging-train`).

```python
from telescope_sim.instruments import Quattro200PConfig, build_quattro200p

cfg = Quattro200PConfig.with_imaging_train(
    active_filter="Ha",          # Switchable: L, R, G, B, SII, Ha, OIII, open
    include_lens_hood=True,      # 12" velvet-flocked lens hood
    tube_interior="flocking",    # matte_black, flocking, or ideal_absorber
)
train = build_quattro200p(cfg, build_bvh=True)
```

---

### 1. Vignetting & Geometric Optics

Fast f/4 Newtonians have a steep light cone, so every aperture along the optical path — the 70 mm minor-axis secondary mirror (12.25% central obstruction by area), the 2" focuser drawtube, the 44 mm clear aperture of the coma corrector, and the 2" filter cell — shapes illumination across an APS-C sensor (`23.5 × 15.7 mm`, `28.3 mm` diagonal).

![Vignetting and Geometric Optics](docs/images/01_vignetting_geometric_optics.png)

- **Flat-field illumination (40M GPU photons)**: The bare Quattro 200P OTA illuminates the APS-C corner (`r = 14.15 mm`) to **87.3%** of center; adding the 4-element coma corrector and ZWO 7×2" EFW trims corner illumination to **74.4%** — right in line with real-world APS-C flats on an 8" f/4 imaging Newtonian.
- **Sub-micron geometric focus**: Smooth vertex normals on the parabolic primary achieve an on-axis best-focus RMS spot radius of **0.09 µm** at exact nominal focus (`Δx = 0.000 mm`, `f = 800.0 mm`), and `with_imaging_train(..., auto_focus=True)` automatically compensates the `~1.26 mm` paraxial glass focus shift from the 2.0 mm Antlia filter and 2.0 mm ASI2600MM AR window.

---

### 2. Coma Corrector Spot Diagrams

An uncorrected f/4 parabolic mirror is razor-sharp on-axis, but off-axis stars rapidly flare into classic "seagull" coma ($L_t = 3\theta f / 16 F^2$). At the corner of an APS-C sensor (`θ = 0.95°`, `r = 13.3 mm`), bare Newtonian coma reaches **40.4 µm RMS** — more than 10× the `3.76 µm` pixel pitch of the IMX571 sensor.

`telescope_sim` models a 4-element GPU-style aplanatic f/4 coma corrector (`N-BK7`, Ohara `S-FPL51` ED, `N-SF2`, `N-SK16`) with 3-term Sellmeier glass dispersion across the visible spectrum (`486 nm` F-line, `550 nm` V-line, `656 nm` C-line):

![Polychromatic Coma Corrector Spot Diagrams](docs/images/02_coma_corrector_spots.png)

| Field Angle $\theta$ | Field Radius $r$ | Bare f/4 RMS | 4-Element Corrector RMS | Improvement |
|---:|---:|---:|---:|---:|
| `0.00°` (center) | `0.0 mm` | `0.09 µm` | `1.19 µm` | Diffraction-limited |
| `0.25°` | `3.5 mm` | `10.13 µm` | `1.86 µm` | **5.4×** |
| `0.50°` | `7.0 mm` | `19.81 µm` | `3.57 µm` | **5.5×** |
| `0.75°` | `10.5 mm` | `30.65 µm` | `4.60 µm` | **6.7×** |
| `0.95°` (APS-C corner) | `13.3 mm` | `40.38 µm` | `5.72 µm` | **7.1×** |

Both `insertion_offset_mm` (corrector depth inside the 2" drawtube) and `backfocus_offset_mm` (deviation from nominal `55.0 mm` M48 backfocus) are configurable per simulation so you can test backfocus spacing tolerance or sensor tilt (`tilt_u_arcmin`, `tilt_v_arcmin` on the Ogma Z'Tilter).

---

### 3. Wave-Optics PSF & Airy Diffraction

Pure geometric ray tracing cannot produce Airy rings or spider diffraction spikes. `telescope_sim` bridges geometric and physical optics by tracing a dense pupil grid through the exact 3D Chroma geometry to extract the transmitted exit-pupil mask $A(x,y)$ (capturing the offset secondary shadow, 4-vane spider, and 3 primary mirror clips) and integrating the wavefront optical path difference $W(x,y)$ via sparse least squares before taking a padded 2D FFT:

![Wave-Optics Diffraction PSF](docs/images/03_wave_optics_psf.png)

- **On-axis (`Strehl ≈ 1.00`)**: Resolves the Airy disk (`r = 2.68 µm` at 550 nm, f/4), concentric diffraction rings brightened by the 35% linear central obstruction, crisp 4-vane spider spikes, and subtle 6-fold flares from the 3 primary mirror clips.
- **Seeing & off-axis aberrations**: Convolving with `1.5"` atmospheric seeing blurs the Airy core while preserving the long spider spikes; off-axis (`0.45°`, bare f/4, `Strehl ≈ 0.04`) reveals the diffraction-modulated comatic fan.

---

### 4. Simulated Starfield with Bright Star & Diffraction Spikes

Combining GPU Monte Carlo star-field ray tracing (`5,000,000` photons across 78 polychromatic stars through the coma-corrected Quattro 200P) with a broadband (`450–650 nm`) 3D wave-optics diffraction kernel produces realistic deep-sky focal-plane imagery exportable as stretched PNGs or 32-bit astronomical **FITS** files:

![Simulated APS-C Starfield and Bright Star Diffraction Spikes](docs/images/04_starfield_diffraction_spikes.png)

- **Left**: Full `23.5 × 15.7 mm` APS-C field with tight coma-corrected stars corner-to-corner and prominent diffraction spikes on the bright foreground stars.
- **Right**: Zoomed `5 × 5 mm` ROI (`8 µm/px`) centered on the brightest star, showing fine 4-vane spider spikes, mirror-clip flares, and faint neighboring field stars. Native `3.76 µm` IMX571 pixel binning (`6248 × 4176` or cropped ROIs via `bin_hits_to_roi`) is also built in.

---

### 5. Stray-Light Attribution & Mitigation

One of the hardest problems in real telescope imaging is diagnosing *where* unwanted background gradients, off-axis sky leaks, and bright-star halos actually come from.

`telescope_sim` uses lightweight GPU **path attribution** (`PathAttribution` in Chroma 0.7) to tag every detected photon with its bounce count, first and last non-nominal scatter/reflection surface, and 3D physical scatter coordinates (`stray_pos`). Because Chroma uses a deterministic **Philox-4x32-10** counter-based RNG, any subset of stray or ghost hits can be re-simulated with `photon_tracking=True` (`replay_focal_plane_roi`) to inspect exact 3D trajectories on demand — without slowing down multi-million-photon runs.

#### 3D Physical Origin Mapping & Ray-Track Replay

Illuminating an unmitigated baseline OTA (no lens hood, no knife-edge baffles, matte-black paint) with an off-axis `3°–35°` sky ring immediately pinpoints the culprits — photons reflecting off the matte-black OTA wall directly opposite the focuser (`z ≈ 500–570 mm`) and sneaking past the secondary into the imaging train:

![3D Stray-Light Origins and Replayed Ray Tracks](docs/images/05a_stray_light_origins_3d.png)

#### Mitigation by Changing Physical Properties

Once attributed, you can test hardware upgrades in software by toggling optical and mechanical properties in `Quattro200PConfig`:

![Stray-Light and Optical Ghost Mitigation](docs/images/05b_stray_light_mitigation.png)

| Mitigation Test | Baseline Configuration | Mitigated Configuration | Measured Result |
|---|---|---|---|
| **Off-axis sky stray light** (`3°–35°` annular sky, 3M photons) | No lens hood, no baffles, `matte_black` OTA interior | 12" velvet-flocked lens hood + 6 knife-edge baffles + `flocking` OTA interior | **23.2× lower stray flux** (`0.63` → `0.03`) |
| **Bright-star optical ghosts** (`0.30°` off-axis star, 1.5M photons) | `ar_coating="uncoated"`, `lens_edges="bare"` | `ar_coating="broadband"` (BBAR), `lens_edges="blackened"` | **26.6× lower ghost flux** (`1.56%` → `0.059%` of star) |

Even after adding broadband AR coatings, first→last ghost-pair attribution identifies the exact residual ghost cavities (`efw_filter_L -> corrector_l4_nsk16` at 27.8% of remaining ghosts, `camera_window -> efw_filter_L` at 27.1%), making it easy to evaluate filter placement, anti-reflection coatings, and narrowband halo risk.

---

## Architecture & Key Features

- **GPU-Accelerated Physical Optics (`chroma/` submodule — Chroma 0.7)**
  - Smooth interpolated vertex normals on curved optical surfaces (`Mesh.normals`).
  - Coherent linear $s$/$p$ polarization, algebraic Fresnel reflection/transmission, TIR, dispersive group velocity, and pure-Snell `SURFACE_DICHROIC` (`transmissive=1`) interference coatings with angle-of-incidence blue-shift ($\lambda_{\text{eff}}(\theta) = \lambda_0 \sqrt{1 - \sin^2\theta / n_{\text{eff}}^2}$).
  - Configurable fine wavelength grids (`0.5–1 nm`) to resolve `4.5 nm` narrowband Hα / OIII / SII filters.
  - GPU `PathAttribution` with weighted photon transport (`use_weights=True`), first→last optical ghost-pair tagging, and deterministic Philox-4x32-10 sparse 3D ray-track replay.

- **Optical & Mechanical Libraries (`telescope_sim/`)**
  - **Sellmeier glass catalog (`optics/materials.py`)**: `borosilicate`, `fused_silica`, `n_bk7`, `fpl51`, `n_sf2`, `n_sf5`, `n_lak9`, `n_sk16`, plus `air`, `vacuum_lossless`, and `opaque_metal`.
  - **Surface & coating library (`optics/surfaces.py`)**: `raq_mirror_coating`, `broadband_ar_coating`, `interference_filter_surface`, `silicon_sensor` (IMX571 QE + 8% specular / 1% diffuse reflectivity), `matte_black_paint`, `velvet_flocking`, `black_anodized_aluminum`, `bare_glass_edge`, and `blackened_glass_edge`.
  - **Instruments (`instruments/`)**: Sky-Watcher Quattro 200P OTA + 12" flocked lens hood, 4-element GPU coma corrector, ZWO 7×2" EFW with Antlia LRGB Dark & 4.5 nm EDGE SHO filters, and ZWO ASI2600MM Pro + Ogma Z'Tilter.
  - **Illumination (`sources/`)**: GPU-generated collimated single stars, radial star fans, synthetic multi-star fields, Planck blackbody spectra, and Lambertian / annular wide-angle flat fields.
  - **Analysis (`analysis/`)**: Native/binned/ROI focal-plane imaging (PNG & FITS), spot diagrams, through-focus sweeps, flat-field vignetting, 3D-pupil wave-optics diffraction PSF, direct/ghost/mechanical attribution & 3D origin replay, engineering cutaways, and Chroma GPU / Three.js 3D viewers.

---

## Repository Layout

```text
telescope_sim/
├── telescope_sim/
│   ├── optics/          # Sellmeier glass catalog & surface/coating/filter library
│   ├── geometry/        # Parametric smooth-normal meshes, transforms, OpticalTrain
│   ├── instruments/     # Quattro 200P OTA, 4-el coma corrector, ZWO EFW, ASI2600MM
│   ├── sources/         # GPU star-field & flat-field illumination drivers
│   └── analysis/        # Imaging (PNG/FITS), spot/focus/vignetting, wave-optics PSF,
│                        # stray-light & ghost attribution, 3D cutaway & web viewers
├── scripts/
│   ├── generate_readme_assets.py  # Reproduces all README figures in docs/images/
│   ├── view_quattro.py            # Interactive Chroma GPU 3D viewer CLI
│   ├── demo_quattro_showcase.py   # Phase 1–3 OTA showcase
│   ├── demo_phase4_phase5.py      # Phase 4–5 stray-light & coma corrector showcase
│   └── demo_phase6_phase7.py      # Phase 6–7 full imaging train & lens hood showcase
├── docs/images/         # README showcase figures
├── tests/               # Unit & optical physics verification suites (Phases 1–7)
├── chroma/              # Git submodule: modernized Chroma 0.7 GPU engine
├── IDEAS.md             # Project board & completed Phase 0–7 roadmap
└── AGENTS.md            # Workspace conventions & verification commands
```

---

## Requirements

- **GPU**: NVIDIA CUDA-capable GPU with the CUDA toolkit installed (`nvcc` and `libcurand`; developed and tested on RTX 3090 / `sm_86`, CUDA 13.4).
- **Python**: Python 3.10+ (tested on Python 3.14 with NumPy 2.5+, SciPy, Matplotlib, Astropy, Pillow, PyCUDA 2026+, and Pygame for the interactive GPU viewer).
  - Geant4 and CERN ROOT are optional in Chroma and are not required for `telescope_sim`.

---

## Quick Start

### 0. Clone, Create `chroma_venv`, and Install

Clone the repository **with the `chroma/` submodule**, create the local virtual environment, and install both `chroma/` and `telescope_sim` in editable mode:

```bash
# 1. Clone with the Chroma 0.7 submodule
git clone --recursive <repo-url>
cd telescope_sim
# (If already cloned without --recursive: git submodule update --init --recursive)

# 2. Create and activate the virtual environment
python3 -m venv chroma_venv
source chroma_venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

# 3. Ensure CUDA (nvcc) is on PATH so PyCUDA can build against your toolkit
#    (adjust /opt/cuda to /usr/local/cuda if needed)
export PATH="/opt/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/opt/cuda/lib64:${LD_LIBRARY_PATH:-}"

# 4. Install Chroma 0.7 (from the submodule) and telescope_sim (+ viewer extras)
python -m pip install -e "./chroma[camera,analysis]"
python -m pip install -e ".[viewer]"

# 5. Verify GPU optical transport (~2s)
./chroma_venv/bin/python test_optical_transport.py
```

All commands below assume you are in the repository root using `./chroma_venv/bin/python` (or with `chroma_venv` activated).

### 1. Reproduce the README Showcase Figures
```bash
./chroma_venv/bin/python scripts/generate_readme_assets.py
# Or regenerate specific sections (0..5):
./chroma_venv/bin/python scripts/generate_readme_assets.py --only 2 5
```

### 2. Launch the Interactive GPU 3D Viewer
Inspect the full imaging train live in Chroma's CUDA ray-traced viewer (or export a standalone Three.js HTML viewer):

```bash
# Full imaging train (12" hood + 200P + 4-el CC + ZWO 7x2" EFW + ASI2600MM)
./chroma_venv/bin/python scripts/view_quattro.py --imaging-train --filter Ha

# Export interactive Three.js 3D HTML viewer instead of opening a CUDA window
./chroma_venv/bin/python scripts/view_quattro.py --imaging-train --export-html outputs/quattro_3d.html
```

Useful flags: `--coma-corrector`, `--cc-only`, `--no-hood`, `--no-tube`, `--no-barrel`, `--focuser-travel 15.0`, `--backfocus-offset 0.0`.

### 3. Run the Verification Suites
```bash
# Telescope Sim unit & optical physics tests (~30s)
./chroma_venv/bin/python -m unittest discover -s tests

# Fast end-to-end Chroma optical transport smoke test (~2s)
./chroma_venv/bin/python test_optical_transport.py

# Full Chroma 0.7 CUDA & Python test suite (~50s)
./chroma_venv/bin/python -m unittest discover -s chroma/test -t chroma
```

---

## Minimal Python Example

Trace a bright star through the full Quattro 200P imaging train, classify direct light vs. optical ghosts vs. mechanical stray light, and export both a native `3.76 µm` IMX571 star ROI and a FITS image:

```python
from chroma.sim import Simulation
from telescope_sim.instruments import Quattro200PConfig, build_quattro200p
from telescope_sim.sources import capture_focal_plane, single_star
from telescope_sim.analysis import classify_hits, save_fits, save_png
from telescope_sim.analysis.imaging import bin_hits_to_roi

# 1. Build full imaging train (12" hood + 200P + 4-el CC + ZWO 7x2" EFW + ASI2600MM)
cfg = Quattro200PConfig.with_imaging_train(active_filter="L", include_lens_hood=True)
train = build_quattro200p(cfg, build_bvh=True)

# 2. Trace 500,000 photons on the GPU with path attribution & weighted transport
with Simulation(train.detector, seed=42, wavelengths=train.wavelengths) as sim:
    photons = single_star(500_000, cfg, theta_x_deg=0.30, theta_y_deg=0.0, wavelength=550.0, seed=42)
    hits = capture_focal_plane(
        sim,
        photons,
        cfg,
        record_attribution=True,
        solid_nominal_masks=train.solid_nominal_masks(),
        use_weights=True,
    )

# 3. Inspect direct / ghost / stray-light budget & save native 3.76 um sensor ROI
report = classify_hits(hits, train, use_weights=True)
print(report.summary())

roi = bin_hits_to_roi(hits, center_uv_mm=(4.2, 0.0), roi_pixels=96, pixel_size_um=3.76, use_weights=True)
save_png(roi, "outputs/star_roi.png", stretch="asinh")
save_fits(roi, "outputs/star_roi.fits")
```

---

## Coordinate & Unit Conventions

- **Units**: millimeters (`mm`), nanoseconds (`ns`), nanometers (`nm`) — matching Chroma natively.
- **OTA Frame**:
  - Primary mirror vertex at `(0, 0, 0)` with optical axis along **`+z`** (starlight enters from `+z` traveling toward `-z`).
  - Secondary mirror at `z = focal_length - focal_plane_x`, reflecting the converging beam along **`+x`** through the 2" focuser, 4-element coma corrector, filter wheel, and camera.
  - Local focal-plane coordinates `(u, v) = (z - z_secondary, y)`.

---

## Project Status

All core phases in [IDEAS.md](IDEAS.md) are implemented and verified:

- **Phase 0** *(Completed)*: Chroma 0.7 engine enablers (smooth normals, GPU path attribution & ghost-pair tagging, deterministic Philox track replay, GPU star/flat sources, fine wavelength grids & transmissive interference coatings).
- **Phase 1–3** *(Completed)*: `telescope_sim` core, Quattro 200P OTA model, illumination drivers, focal-plane PNG/FITS imaging, optical diagnostics, 3D-pupil wave-optics diffraction PSF, and 3D viewers.
- **Phase 4** *(Completed)*: Direct vs. indirect light attribution, per-component & ghost-pair decomposition, and 3D physical stray-light origin mapping with ray-track replay.
- **Phase 5** *(Completed)*: Adjustable 2" 4-element GPU-style aplanatic f/4 coma corrector (`N-BK7` / `S-FPL51` ED / `N-SF2` / `N-SK16`).
- **Phase 6** *(Completed)*: ZWO ASI2600MM Pro + Ogma Z'Tilter camera model with active Sony IMX571 mono APS-C sensor (3.76 µm pitch, QE curve, silicon reflectivity, and D60 AR window).
- **Phase 7** *(Completed)*: ZWO 7×2" EFW with switchable Antlia LRGB Dark & 4.5 nm EDGE SHO interference filters, 17.5 mm flocked M48 spacer, and default-on 12" velvet-flocked lens hood.
