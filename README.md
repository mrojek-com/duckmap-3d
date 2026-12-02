# 🦆 DuckMap 3D — MicroDuck × EpipolarWorld3D Studio

[![CI](https://github.com/mrojek-com/duckmap-3d/actions/workflows/ci.yml/badge.svg)](https://github.com/mrojek-com/duckmap-3d/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-emerald.svg)](pyproject.toml)
[![WebGL / Three.js](https://img.shields.io/badge/WebGL-Three.js_Studio-amber.svg)](web/duckmap.html)
[![Tests: 19/19 Passing](https://img.shields.io/badge/Tests-19%2F19_Passing-brightgreen.svg)](tests/)

**100% Local Sovereign Epipolar Photogrammetry, Desk-Top 3D Object Scanner, Visual GPS, Spatial Memory, and 3D Diff-World Sentinel** — uniting classical projective multi-view geometry (**EpipolarWorld3D**) with a bipedal **MicroDuck** companion robot on a printed **DuckPad** metric desk mat.

Zero cloud uploads. Zero external API dependencies. Every camera calibration, RootSIFT match, USAC_MAGSAC essential matrix, sparse Levenberg–Marquardt Bundle Adjustment, StereoSGBM dense point cloud, watertight `.STL` mesh, and 3D voxel diff runs privately on your local machine.

![DuckMap 3D Studio — Mode 1 Duck-Orbit 3D Scanner](docs/screenshots/duckmap_01_orbit.png)

> **Clean-Room Zero-Redistribution Architecture:**  
> This repository contains **100% original Python, Three.js WebGL, and deterministic verification code**. It does **not** redistribute third-party MicroDuck / XGO-Duck CAD `.glb` or `.stl` meshes. Out of the box, DuckMap 3D Studio renders a built-in procedural MicroDuck proxy with zero network errors. If you already built your own local MicroDuck CAD/STL meshes (e.g. from [`pollen-robotics/microduck`](https://github.com/pollen-robotics/microduck) or [`LuwuDynamics/xgoduck_hardware`](https://github.com/LuwuDynamics/xgoduck_hardware) under their respective upstream terms), drop `microduck_cad_articulated.glb` and/or `microduck_3d_print.stl` into `outputs/duckmap/assets/` and the Studio automatically upgrades to them with a 1-click HUD switcher!

---

## ✨ Four Embodied Spatial Capabilities (One Epipolar Brain)

| Mode | Capability | Verified Phase 0 Metrics |
| :--- | :--- | :--- |
| **Mode 1 · Duck-Orbit 3D Scanner** | 12-stop dual-elevation **Stop-Bob-Snap** 360° orbit (`24` lateral stereo views) grounded to the `600×440 mm` ArUco **DuckPad** mat → exports watertight flat-bottom `.STL` (`Y = 0.0 mm`) & textured `.GLB` | `24/24` views registered · `0.774 px` reproj RMSE · `4.01 mm` camera error · `92.86 mm` vs `92.00 mm` GT height · `is_watertight: True` · `0` cliff violations |
| **Mode 2 · Duck GPS** | Single-frame 6-DOF visual self-localization (`solvePnPRansac` + LM refinement) from any random drop onto the DuckPad with hard cliff-edge geofence protection | `8/8` random drops localized · `4.39 mm` mean position error · `24.7 ms` latency · `0` cliff geofence violations |
| **Mode 3 · Spatial Memory** | *"Where are my keys?"* — 100% LAN-only 3D desk object indexing; MicroDuck turns on its charging dock, beams a 3D look-at ray onto the target, and recalls the sharpest StreetView frame | `4/4` desk objects indexed (`coffee_mug`, `parcel_box`, `hero_part`, `brass_keys`) · exact centroid & dock look-at yaw/pitch |
| **Mode 5 · 3D Diff-World Sentinel** | Mac-Lock idle patrol localized strictly into the **frozen DuckPad coordinate gauge** (eliminating Sim(3) drift) with multi-view density-gated 3D voxel differencing | Detects `ADDED parcel_box`, `REMOVED earbuds_case`, and `MOVED brass_keys` (`14.0 cm` 3D arc) with **`0` false positives** on static objects |

### Visual Gallery

| Mode 2 · Visual GPS (`4.39 mm` Error) | Mode 3 · Spatial Memory (*"Where are my keys?"*) |
| :---: | :---: |
| ![Mode 2 Duck GPS](docs/screenshots/duckmap_02_gps.png) | ![Mode 3 Spatial Memory](docs/screenshots/duckmap_03_memory.png) |

| Mode 5 · 3D Diff-World Privacy Sentinel | EpipolarWorld3D · Real NYC Flatiron Benchmark |
| :---: | :---: |
| ![Mode 5 3D Diff-World Sentinel](docs/screenshots/duckmap_04_diff.png) | ![EpipolarWorld3D NYC Flatiron](docs/screenshots/01_nyc_3d_world.png) |

---

## 🔬 Built on **EpipolarWorld3D** (StreetView-Class Photogrammetry Core)

Alongside **DuckMap 3D** (`/duckmap.html`), the repository includes the complete **EpipolarWorld3D** multi-view photogrammetry engine & interactive StreetView Studio (`/`):

- **Lens Calibration & Radial Undistortion** (`epipolar_world/calibration.py`): EXIF focal-length parser + Brown–Conrady radial distortion ($k_1, k_2$) round-trip verified to `< 0.05 px`.
- **RootSIFT & Mutual Matching** (`epipolar_world/features.py`): L1-normalized elementwise-`sqrt` SIFT descriptors + Lowe ratio test + mutual cross-checking + overlap view graph.
- **USAC_MAGSAC Epipolar Geometry & Degeneracy Guard** (`epipolar_world/epipolar.py`): Computes $F, E, H$, evaluates the homography ratio $S_H = H/(H+F)$ and triangulation parallax angle, and verifies cheirality ($Z > 0$).
- **Union-Find Multi-View Track Graph & Incremental SfM** (`epipolar_world/tracks.py`, `epipolar_world/pipeline.py`): Strict view-uniqueness tracks, EPnP + RANSAC registration, DLT triangulation.
- **Sparse Trust-Region Levenberg–Marquardt Bundle Adjustment** (`epipolar_world/bundle_adjustment.py`): Exact block-sparse Jacobian visibility pattern (`scipy.sparse`) jointly optimizing extrinsics, focal length, radial distortion, and 3D structure.
- **Gravity / Manhattan-World Alignment, Epipolar Rectification & Dense StereoSGBM** (`epipolar_world/alignment.py`, `epipolar_world/rectification.py`, `epipolar_world/dense_stereo.py`): Metric upright alignment, orthographic facade unwarping, and dense LRC-filtered 3D point clouds exported to `.ply`, `.glb`, and `world_scene.json`.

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

### 2. Run the Full Verification Suite (19 Deterministic Tests)

This compiles all Python modules, checks all frontend JavaScript syntax with `node --check`, generates the DuckPad mat + Phase 0 simulation datasets, and verifies every mathematical threshold (T01–T09 + DuckMap Phase 0):

```bash
bash run_tests.sh
```

### 3. Launch the Interactive WebGL Studios

```bash
.venv/bin/uvicorn epipolar_world.server:app --host 127.0.0.1 --port 8768
```

*(Use `--host 0.0.0.0` to access from other devices on your local LAN.)*

- **DuckMap 3D Studio**: `http://127.0.0.1:8768/duckmap.html`
- **EpipolarWorld3D StreetView Studio**: `http://127.0.0.1:8768/`

> **First Launch & Real Desk Photos:** If `outputs/duckmap/` is empty on a fresh clone, click **"Re-Scan Orbit"** (Mode 1) and **"Re-Run Idle Patrol"** (Mode 5) inside DuckMap 3D Studio — or run `bash run_tests.sh` once beforehand — to populate cached scans. You can also print the **DuckPad Mat**, snap 4+ real overlapping photos of an object on your desk, and click **"📷 Upload Real Desk Photos"** (`POST /api/duckmap/scan/real`) directly in Mode 1!

---

## 🦆 Optional: Drop In Your Own Local MicroDuck `.GLB` / `.STL`

To upgrade the built-in procedural proxy to your locally built MicroDuck CAD assembly and/or unified 3D-print `.STL`, place either or both files into:

```text
outputs/duckmap/assets/microduck_cad_articulated.glb
outputs/duckmap/assets/microduck_3d_print.stl
```

Reload `duckmap.html` and the top-left HUD automatically enables the **1-click CAD / Raw `.STL` switcher** (with automatic `THREE.DoubleSide` winding normalization and `+Z` beak alignment).

---

## 📂 Repository Layout

```text
duckmap-3d/
├── epipolar_world/          # Classical & modern SfM photogrammetry core + FastAPI server
│   ├── calibration.py       # EXIF parsing & Brown-Conrady radial undistortion
│   ├── features.py          # RootSIFT extraction & mutual ratio matching
│   ├── epipolar.py          # USAC_MAGSAC F/E/H estimation & cheirality pose recovery
│   ├── tracks.py            # Union-Find multi-view tracks & DLT triangulation
│   ├── bundle_adjustment.py # Sparse LM Bundle Adjustment (exact block-sparse Jacobian)
│   ├── alignment.py         # Umeyama Sim(3) & gravity/Manhattan alignment
│   ├── rectification.py     # Epipolar stereo rectification & orthographic facade unwarping
│   ├── dense_stereo.py      # Dense StereoSGBM with Left-Right consistency filtering
│   ├── exporter.py          # Binary .PLY, .GLB, and world_scene.json exporter
│   ├── pipeline.py          # End-to-end EpipolarWorld3D reconstruction pipeline
│   └── server.py            # Hardened FastAPI studio server (CORS, bomb/size guards)
├── duckmap/                 # MicroDuck Desk-Top 3D Scanner, GPS, Memory & Diff-World
│   ├── duckpad.py           # Printable 600x440 mm ArUco + micro-texture DuckPad mat & geofence
│   ├── sim_world.py         # Physically grounded Stop-Bob-Snap synthetic desk renderer
│   ├── sfm_core.py          # Shared locked-K SfM, 2-pass Sparse BA & ArUco Sim(3) grounding
│   ├── scanner.py           # Mode 1: Duck-Orbit + sim-to-real GT-free `run_real_duck_scan()`
│   ├── visual_gps.py        # Mode 2: Single-frame 6-DOF visual relocalization (< 25 ms)
│   ├── spatial_sentinel.py  # Mode 3 (Spatial Memory) & Mode 5 (Frozen-Gauge 3D Diff-World)
│   └── api.py               # FastAPI /api/duckmap/* sovereign local-only router
├── web/                     # Zero-build Three.js WebGL2 studios (index.html + duckmap.html)
├── datasets/                # Built-in Flatiron NYC (CC BY-SA) & Synthetic 25° benchmarks
├── tests/                   # 17 zero-mock deterministic pytest gates (T01-T09 + DuckMap)
├── docs/                    # Concept blueprints & live WebGL verification screenshots
├── CONCEPT.md               # EpipolarWorld3D architectural specification & test matrix
├── pyproject.toml           # Python 3.12+ dependencies & pytest config
├── run_tests.sh             # Single-command Outside Judge verification harness
└── LICENSE                  # Apache-2.0 + Clean-Room & Wikimedia CC BY-SA Attribution Notice
```

---

## 📄 License & Attribution

- Original code is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).
- Real NYC Flatiron benchmark photographs in `datasets/flatiron_nyc/` are from Wikimedia Commons under **CC BY-SA 3.0 / CC BY-SA 4.0** (full per-image attribution in [datasets/flatiron_nyc/dataset.json](datasets/flatiron_nyc/dataset.json)).
- Hardware inspiration & optional local robot models: [Pollen Robotics MicroDuck](https://github.com/pollen-robotics/microduck) & [LuwuDynamics XGO-Duck](https://github.com/LuwuDynamics/xgoduck_hardware) (never redistributed in this repository).
