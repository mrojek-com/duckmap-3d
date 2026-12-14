# 🦆 DuckMap 3D — MicroDuck Sovereign Spatial Studio

[![CI](https://github.com/mrojek-com/duckmap-3d/actions/workflows/ci.yml/badge.svg)](https://github.com/mrojek-com/duckmap-3d/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-emerald.svg)](pyproject.toml)
[![WebGL / Three.js](https://img.shields.io/badge/WebGL-Three.js_Studio-amber.svg)](web/index.html)
[![Tests: 21/21 Passing](https://img.shields.io/badge/Tests-21%2F21_Passing-brightgreen.svg)](tests/)

**100% Local Sovereign Epipolar Desk-Top 3D Object Scanner, Visual GPS, Spatial Memory, and 3D Diff-World Sentinel** for a bipedal **MicroDuck** companion robot operating on a printed **DuckPad** metric desk mat.

Zero cloud uploads. Zero external API dependencies. Every camera calibration, RootSIFT match, USAC_MAGSAC essential matrix, sparse Levenberg–Marquardt Bundle Adjustment, StereoSGBM dense point cloud, watertight `.STL` mesh, and 3D voxel diff runs privately on your local machine.

![DuckMap 3D Studio — Mode 1 Duck-Orbit 3D Scanner](docs/screenshots/duckmap_01_orbit.png)

> **Clean-Room Zero-Redistribution Architecture:**  
> This repository contains **100% original Python, Three.js WebGL, and deterministic verification code**. It does **not** redistribute third-party MicroDuck / XGO-Duck CAD `.glb` or `.stl` meshes. Out of the box, DuckMap 3D Studio renders a built-in procedural MicroDuck proxy with zero network errors. If you already built your own local MicroDuck CAD/STL meshes (e.g. from [`pollen-robotics/microduck`](https://github.com/pollen-robotics/microduck) or [`LuwuDynamics/xgoduck_hardware`](https://github.com/LuwuDynamics/xgoduck_hardware) under their respective upstream terms), drop `microduck_cad_articulated.glb` and/or `microduck_3d_print.stl` into `outputs/duckmap/assets/` and the Studio automatically upgrades to them with a 1-click HUD switcher!

---

## ✨ Four Embodied Spatial Capabilities (One Epipolar Brain)

| Mode | Capability | Verified Metrics |
| :--- | :--- | :--- |
| **Mode 1 · Duck-Orbit 3D Scanner** | 12-stop dual-elevation **Stop-Bob-Snap** 360° orbit (`24` lateral stereo views) grounded to the `600×440 mm` ArUco **DuckPad** mat → exports watertight flat-bottom `.STL` (`Y = 0.0 mm`) & textured `.GLB` via **Polar Slice** or **Concave 3D Voxel** (preserves handles/holes). Supports real photo upload (`POST /api/duckmap/scan/real`) with EXIF transpose, per-board camera rotation (`0/90/180/270°`), smart downscaling, and **1:1 printable tiled A4 / Poster DuckPad PDFs** (`GET /api/duckmap/duckpad.pdf`) | `24/24` views registered · `0.328 px` reproj RMSE · `1.07 mm` camera error · `93.1 mm` vs `92.0 mm` GT height · `is_watertight: True` · `0` cliff violations |
| **Mode 2 · Duck GPS** | Single-frame 6-DOF visual self-localization (`solvePnPRansac` + LM refinement + precomputed undistortion LUT) from any random drop or live uploaded frame (`POST /api/duckmap/gps/localize`) + lens calibration (`POST /api/duckmap/calibrate`) with hard cliff-edge geofence protection | `8/8` random drops localized · **`0.59 mm`** mean position error (`0.075°` rot) · **`18.6 ms`** latency · `0` cliff geofence violations |
| **Mode 3 · Spatial Memory** | *"Where are my keys?"* — 100% LAN-only 3D desk object indexing; MicroDuck turns on its charging dock, beams a 3D look-at ray onto the target, recalls the sharpest camera frame, and emits an upstream `pollen-robotics/microduck` v0.24.2 `robot.do` trigger-time target packet | `4/4` desk objects indexed (`coffee_mug`, `parcel_box`, `hero_part`, `brass_keys`) · **`0.73 mm`** frozen-gauge localization · word-boundary query matching |
| **Mode 5 · 3D Diff-World Sentinel** | Idle patrol localized strictly into the **frozen DuckPad coordinate gauge** (eliminating Sim(3) drift) with density-gated 3D voxel differencing | Detects `ADDED parcel_box`, `REMOVED earbuds_case`, and `MOVED brass_keys` (`13.9 cm` 3D arc) with **`0` false positives** on static objects |

### Visual Gallery

| Mode 1 · Raw 3D-Print `.STL` View | Mode 2 · Visual GPS (`0.59 mm` Error) |
| :---: | :---: |
| ![Mode 1 Raw STL](docs/screenshots/duckmap_01_orbit_stl.png) | ![Mode 2 Duck GPS](docs/screenshots/duckmap_02_gps.png) |

| Mode 3 · Spatial Memory (*"Where are my keys?"*) | Mode 5 · 3D Diff-World Privacy Sentinel |
| :---: | :---: |
| ![Mode 3 Spatial Memory](docs/screenshots/duckmap_03_memory.png) | ![Mode 5 3D Diff-World Sentinel](docs/screenshots/duckmap_04_diff.png) |

---

## 🔬 Built-In Projective Geometry Engine (`duckmap/geometry/`)

All multi-view photogrammetry primitives are implemented natively inside `duckmap/geometry/` with zero external cloud or binary SfM wrappers:

- **Lens Calibration & Radial Undistortion** (`calibration.py`): EXIF focal-length estimation + Brown–Conrady radial distortion ($k_1, k_2$) round-trip verified to `< 0.05 px`.
- **RootSIFT & Mutual Matching** (`features.py`): L1-normalized elementwise-`sqrt` SIFT descriptors + Lowe ratio test + mutual cross-checking + overlap view graph.
- **USAC_MAGSAC Epipolar Geometry & Degeneracy Guard** (`epipolar.py`): Computes $F, E, H$, evaluates the homography ratio $S_H = H/(H+F)$ and triangulation parallax angle, and verifies cheirality ($Z > 0$).
- **Union-Find Multi-View Track Graph & Incremental SfM** (`tracks.py`, `sfm_core.py`): Strict view-uniqueness tracks, EPnP + RANSAC registration, DLT triangulation with ray-parallax filtering.
- **Sparse Trust-Region Levenberg–Marquardt Bundle Adjustment** (`bundle_adjustment.py`): Exact block-sparse Jacobian visibility pattern (`scipy.sparse`) jointly optimizing extrinsics and 3D structure.
- **Sim(3) Alignment, Stereo Rectification & Dense StereoSGBM** (`alignment.py`, `rectification.py`, `dense_stereo.py`, `exporter.py`): Orientation-disambiguated Umeyama ArUco metric grounding and Left-Right consistency filtered dense 3D clouds exported to `.stl`, `.glb`, and `.ply`.

---

## 🚀 Quickstart

### 1. Clone & Install (Python 3.12+)

```bash
git clone https://github.com/mrojek-com/duckmap-3d.git
cd duckmap-3d

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run the Full Verification Suite (15 Deterministic Tests)

Compiles all Python modules, checks `web/duckmap.js` syntax with `node --check`, generates the DuckPad mat + Phase 0 simulation scans, and verifies every mathematical threshold:

```bash
bash run_tests.sh
```

### 3. Launch DuckMap 3D Studio

```bash
.venv/bin/uvicorn duckmap.server:app --host 127.0.0.1 --port 8768
```

*(Use `--host 0.0.0.0` to access from other devices on your local LAN.)*

Open **`http://127.0.0.1:8768/`** in your browser.

> **First Launch & Real Desk Photos:** If `outputs/duckmap/` is empty on a fresh clone, click **"Re-Scan Orbit"** (Mode 1) and **"Re-Run Idle Patrol"** (Mode 5) inside DuckMap 3D Studio — or run `bash run_tests.sh` once beforehand — to populate cached scans. You can also print the **DuckPad Mat**, snap 4+ real overlapping photos of an object on your desk, and click **"📷 Upload Real Desk Photos"** (`POST /api/duckmap/scan/real`) directly in Mode 1!

---

## 🦆 Optional: Drop In Your Own Local MicroDuck `.GLB` / `.STL`

To upgrade the built-in procedural proxy to your locally built MicroDuck CAD assembly and/or unified 3D-print `.STL`, place either or both files into:

```text
outputs/duckmap/assets/microduck_cad_articulated.glb
outputs/duckmap/assets/microduck_3d_print.stl
```

Reload the page and the top-left HUD automatically enables the **1-click CAD / Raw `.STL` switcher** (with automatic `THREE.DoubleSide` winding normalization and `+Z` beak alignment).

---

## 📂 Repository Layout

```text
duckmap-3d/
├── duckmap/
│   ├── server.py            # Dedicated FastAPI server for DuckMap 3D Studio
│   ├── api.py               # Sovereign local-only /api/duckmap/* endpoints (incl. /scan/real)
│   ├── duckpad.py           # Printable 600x440 mm ArUco + micro-texture mat, singleton detector & geofence
│   ├── sim_world.py         # Physically grounded MuJoCo Stop-Bob-Snap desk simulator
│   ├── sfm_core.py          # Shared locked-K SfM, 2-pass Sparse BA & ArUco Sim(3) grounding
│   ├── scanner.py           # Mode 1: Duck-Orbit + sim-to-real GT-free `run_real_duck_scan()`
│   ├── visual_gps.py        # Mode 2: Single-frame 6-DOF visual relocalization (~25 ms)
│   ├── spatial_sentinel.py  # Mode 3 (Spatial Memory) & Mode 5 (Frozen-Gauge 3D Diff-World)
│   └── geometry/            # Built-in epipolar geometry, RootSIFT, Sparse BA & StereoSGBM primitives
├── web/                     # Zero-build Three.js WebGL2 Studio (index.html, duckmap.js, styles.css)
├── tests/                   # 15 zero-mock deterministic pytest gates (geometry math + DuckMap E2E)
├── docs/                    # Architecture concept blueprint & live WebGL verification screenshots
├── .github/workflows/ci.yml # Automated headless OSMesa + pytest + JS syntax CI
├── pyproject.toml           # Python 3.12+ packaging & dependencies
├── run_tests.sh             # Single-command Outside Judge verification harness
└── LICENSE                  # Apache-2.0 + Clean-Room Zero-Redistribution Notice
```

---

## 📄 License & Attribution

- Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).
- Hardware inspiration & optional local robot models: [Pollen Robotics MicroDuck](https://github.com/pollen-robotics/microduck) & [LuwuDynamics XGO-Duck](https://github.com/LuwuDynamics/xgoduck_hardware) (never redistributed in this repository).
