# EpipolarWorld3D — StreetView-Class Multi-View Photogrammetry & 3D World Reconstruction Engine

> **Architecture Blueprint & Mathematical Verification Contract**  
> **Primary Benchmark Subject:** The Flatiron Building (175 Fifth Ave, New York City — 25° acute wedge, 86.9 m tall, 27 m base, 2 m rounded prow)

---

## 1. Executive Vision & Core Concept

**EpipolarWorld3D** transforms arbitrary collections of overlapping photographs captured from many different viewpoints, focal lengths, and camera lenses into a **geometrically calibrated, distortion-free, perspective-aligned 3D world** navigable in a Google Street View–style interactive WebGL viewer.

Unlike opaque black-box neural guesswork, EpipolarWorld3D implements the **exact classical + modern projective geometry pipeline** that powers Google Street View, COLMAP, and OpenMVG:

1. **Lens Calibration & Radial Undistortion**: Parses EXIF intrinsics (`FocalLengthIn35mmFilm`, `FocalLength`, sensor geometry), initializes pinhole intrinsics $K$, and jointly solves Brown–Conrady radial distortion ($k_1, k_2$) during Bundle Adjustment so bent architectural lines become strictly straight.
2. **Multi-Angle Tracking & Scene View Graph**: Extracts affine-resilient **RootSIFT** features (L1-normalized + elementwise square-root SIFT descriptors), matches every image pair with Lowe's ratio test + mutual cross-checking, and constructs an overlap **View Graph** weighted by geometrically verified epipolar inliers.
3. **Epipolar Geometry & Degeneracy Guard**: Computes the Fundamental matrix $F$ and Essential matrix $E = K_2^T F K_1$ using **USAC_MAGSAC** (state-of-the-art marginalizing sample consensus). Evaluates the **Homography-vs-Fundamental Score Ratio ($H/(H+F)$)** and median triangulation parallax angle so pure-rotation or planar-degenerate pairs are rejected for initialization.
4. **Incremental Structure-from-Motion (SfM) & Multi-View Track Graph**:
   - Selects the optimal wide-baseline seed pair, decomposes $E = U \Sigma V^T$ with **cheirality verification** ($Z_1 > 0, Z_2 > 0$ in both cameras).
   - Merges pairwise matches into multi-view **Feature Tracks** via Union-Find with strict view-uniqueness (never merging two keypoints from the same photo into one track).
   - Iteratively registers remaining angles via **EPnP + RANSAC** (`solvePnPRansac`) + LM pose refinement, triangulates new tracks across all registered neighbor views, and filters outliers by reprojection residual & parallax angle.
5. **Global Sparse Non-Linear Bundle Adjustment**:
   - Jointly optimizes camera extrinsics $(\mathbf{r}_i, \mathbf{t}_i)$, focal length & radial distortion $(f_i, k_{1,i}, k_{2,i})$, and 3D world coordinates $\mathbf{X}_j$ via **Sparse Trust-Region Reflective Levenberg–Marquardt** (`scipy.optimize.least_squares` with exact block-sparse Jacobian structure and Huber/Cauchy robust loss).
6. **Gravity / Manhattan-World Alignment & Perspective Rectification**:
   - Aligns the reconstructed 3D world to a canonical upright metric frame ($+Y$ up, camera baselines roughly horizontal, principal architectural axis aligned) so the 3D scene never floats tilted or upside-down.
   - Fits dominant **3D Architectural Planes** via iterative multi-plane RANSAC (e.g., the Fifth Avenue and Broadway facades of the Flatiron Building meeting at ~25°).
   - Projects undistorted photos onto each fitted plane via metric planar homographies to produce **perspective-free orthographic facade textures** (eliminating upward keystoning and lens distortion) AND builds **epipolar-rectified stereo pairs** ($H_1, H_2$ aligning epipolar lines to horizontal scanlines $y_1 = y_2$).
7. **Dense Multi-View Epipolar Stereo Fusion & 3D World Export**:
   - Computes dense stereo disparity on epipolar-rectified image pairs via **Semi-Global Block Matching (`StereoSGBM`)** with Left-Right / WLS consistency filtering, unprojects confident depth pixels into a colored dense 3D point cloud, and fuses textured architectural planes + dense points + calibrated camera frustums into exportable `.ply`, `.glb`, and `world_scene.json`.
8. **Interactive Street View 3D World Studio (FastAPI + Three.js WebGL)**:
   - Upload your own multi-angle photos OR load built-in benchmarks (**Flatiron Building NYC — Real Multi-Angle Photos** and **Flatiron Ground-Truth Synthetic Benchmark**).
   - **3D World Explorer**: Orbit, fly, or enter **Street View Pose-Warp Mode** (click any camera frustum to smoothly interpolate the 3D camera into that exact viewpoint and crossfade the undistorted photograph aligned onto the 3D geometry!).
   - **Epipolar & Distortion Inspector**: Interactive pair selector rendering live matched tracking points, computed **epipolar lines** ($l' = F x$) with live Sampson pixel error readouts, side-by-side **Distorted vs. Undistorted** toggle, and **Perspective-Rectified Orthographic Facades**.

---

## 2. Felix Rieseberg 4-Pillar Depth Interrogation ("Deeper, Not Bigger")

### Pillar 1: Unasked Professional Best Practices (Principal Photogrammetry Engineer Standards)
- **RootSIFT over raw SIFT**: L1-normalize SIFT descriptors and take elementwise `sqrt` (Hellinger kernel) — boosts real-world architectural matching recall on repetitive stone facades like Flatiron by 15–30% at zero extra cost.
- **USAC_MAGSAC + GRIC/H-Ratio Degeneracy Rejection**: Raw 8-point RANSAC fails on planar facades or pure camera pans. We compute both $F$ (USAC_MAGSAC) and $H$ (homography) and compute $S_H = \text{inliers}_H / (\text{inliers}_H + \text{inliers}_F)$ plus median triangulation angle $\theta_{\text{med}}$ so initialization ALWAYS picks a true parallax pair ($S_H < 0.75, \theta_{\text{med}} \in [3^\circ, 60^\circ]$).
- **Exact Sparse Jacobian Sparsity in Bundle Adjustment**: Dense BA scales as $O((6N + 3M)^3)$ and explodes past 300 points. Constructing the exact `scipy.sparse.lil_matrix` visibility sparsity pattern scales smoothly to thousands of 3D tracks in seconds.
- **Cheirality + Reprojection + Parallax Triple Filter**: Every triangulated point MUST satisfy: (a) positive depth in all observing cameras ($Z > 0$), (b) reprojection error $< \tau_{\text{px}}$ (e.g., 4.0 px before BA, 2.0 px after BA), and (c) maximum triangulation ray angle $> 1.5^\circ$ to eliminate noisy points at infinity.
- **Multi-View Color Blending & Anti-Ghosting on Rectified Facades**: When unwarping multiple angles onto an architectural plane, score each camera by viewing-angle obliquity ($\cos \alpha = \mathbf{n} \cdot (-\mathbf{v})$) and distance, selecting the sharpest frontal-most pixels with smooth feathering instead of blurry naive averaging.
- **Sim(3) Umeyama Evaluation Harness**: Because monocular SfM is defined up to a global similarity transform $(s, R, t) \in \text{Sim}(3)$, ground-truth validation MUST compute optimal Umeyama alignment before measuring camera rotation error (deg), translation error (%), and 3D structure RMSE.

### Pillar 2: Rawest Ground-Truth Material
- Real multi-angle street-level photographs of the **Flatiron Building (NYC)** sourced from Wikimedia Commons (preserving original EXIF headers, real lens distortion, perspective convergence, changing lighting, and urban foreground clutter).
- A mathematically exact **Synthetic Flatiron 3D Ground-Truth Generator** projecting a procedural 25°-wedge textured Beaux-Arts Flatiron Building (22 stories of limestone rustication, windows, cornice, pilasters, ground plaza) through a **exact pinhole + Brown–Conrady radial distortion ($k_1 = -0.18, k_2 = 0.05$) ray-caster / rasterizer** across 10–12 known camera poses, giving ground-truth $K, k_1, k_2, \{R_i, t_i\}, \{\mathbf{X}_j\}$, and exact 25° facade plane normals.

### Pillar 3: Specific Computational Tools & Frameworks
- **Python 3.12** (`uv` managed `.venv` inside `apps/EpipolarWorld3D/.venv`)
- **OpenCV (`opencv-python-headless`)**: SIFT/RootSIFT, FLANN/BF matching, `USAC_MAGSAC` `findFundamentalMat`/`findEssentialMat`/`findHomography`, `recoverPose`, `triangulatePoints`, `solvePnPRansac`, `undistort`, `stereoRectify`, `StereoSGBM`, `warpPerspective`.
- **NumPy + SciPy (`scipy.optimize.least_squares`, `scipy.sparse`)**: Exact sparse Bundle Adjustment with Rodrigues parameterization, Brown–Conrady distortion model, SVD plane fitting, Umeyama Sim(3) alignment.
- **Pillow (`PIL`) + Trimesh**: EXIF extraction, texture baking, binary `.ply` & `.glb` 3D world export.
- **FastAPI + Uvicorn**: Clean async REST API serving reconstruction jobs, epipolar visualizations, undistorted/rectified images, and 3D scene bundles.
- **Three.js (WebGL2) Vanilla ES Module Frontend**: High-craftsmanship dark studio UI with OrbitControls, Street View smooth camera pose-warping, 3D camera frustums, textured orthographic facade meshes, dense point cloud renderer, and interactive Epipolar Line & Distortion Inspector.

### Pillar 4: Independent Outside Judge Contract (Zero Self-Grading)
A standalone deterministic `pytest` suite (`tests/`) + CLI verification runner (`run_tests.sh`) that proves mathematical and visual correctness WITHOUT any LLM grading itself:

| Test ID | Target Module | Exact Mathematical Assertion & Threshold |
| :--- | :--- | :--- |
| `T01` | `calibration.py` | Brown–Conrady distort $\leftrightarrow$ undistort round-trip error $< 0.05$ px across image corners for $k_1=-0.20, k_2=0.06$; EXIF focal-length parser correctly converts 35mm equivalent to pixel $f$. |
| `T02` | `features.py` | RootSIFT descriptors are strictly L2-normalized ($\|\mathbf{d}\|_2 = 1 \pm 10^{-5}$) and non-negative; mutual ratio-test matcher rejects synthetic random noise pairs ($< 5$ matches) and finds $> 100$ true matches on transformed textured pairs. |
| `T03` | `epipolar.py` | On synthetic calibrated stereo pair, estimated $E$ satisfies $\det(E) \approx 0$ and singular value ratio $\sigma_1 / \sigma_2 \in [0.99, 1.01]$; mean Sampson epipolar error $< 0.5$ px; recovered relative rotation error $< 0.5^\circ$ and translation direction error $< 1.0^\circ$; cheirality yields $100\%$ positive depths. |
| `T04` | `bundle_adjustment.py` | Perturbing a known 8-camera, 120-point 3D scene by Gaussian noise ($\sigma_{\text{rot}} = 2^\circ, \sigma_t = 0.05, \sigma_X = 0.05, \sigma_{k_1} = 0.05$) and running Sparse LM Bundle Adjustment reduces reprojection RMSE by $> 90\%$ down to $< 0.25$ px and recovers $k_1$ within $\pm 0.02$. |
| `T05` | `sfm_pipeline.py` (Synthetic Flatiron Ground-Truth) | Full end-to-end reconstruction from 10 distorted synthetic Flatiron photos (no ground-truth poses given to pipeline): registers $\ge 9/10$ cameras, triangulates $\ge 250$ 3D points, post-BA reprojection RMSE $< 1.0$ px, Umeyama-aligned mean camera rotation error $< 1.5^\circ$, camera position error $< 3\%$ of scene radius, recovered Flatiron wedge dihedral angle within $25^\circ \pm 3^\circ$. |
| `T06` | `rectification.py` & `dense_stereo.py` | Epipolar stereo rectification aligns matched points to same scanline ($|y_1' - y_2'| < 1.5$ px); Dense SGBM produces $\ge 2,000$ valid 3D world points; orthographic facade unwarping removes perspective keystoning (vertical building edges align within $< 1.5^\circ$ of vertical). |
| `T07` | `exporter.py` & `server.py` | Exports valid non-empty `.ply`, `.glb`, and `world_scene.json` conforming to strict schema; FastAPI endpoints (`/api/health`, `/api/datasets`, `/api/reconstruct`, `/api/scenes/{id}`, `/api/scenes/{id}/epipolar`) return HTTP 200 with valid JSON/PNG payloads; zero JS syntax errors (`node --check`). |
| `T08` | Real NYC Flatiron Dataset Integration Test | Runs the full pipeline on real multi-angle photographs of the **Flatiron Building (NYC)** in `datasets/flatiron_nyc/`: registers $\ge 4$ real views, achieves mean epipolar Sampson error $< 2.5$ px and post-BA reprojection RMSE $< 2.5$ px, produces undistorted views, rectified facade(s), dense 3D point cloud, and valid `.glb` + `world_scene.json`. |

---

## 3. Canonical Architecture & File Plan

All modules are encapsulated cleanly in the repository root:

```text
.
├── CONCEPT.md                        # Architectural Blueprint & Test Matrix
├── pyproject.toml                    # uv/Python 3.12 dependencies & pytest config
├── run_tests.sh                      # Outside Judge single-command verification runner
├── epipolar_world/
│   ├── __init__.py
│   ├── schemas.py                    # Strict dataclasses/Pydantic contracts (CameraIntrinsics, CameraPose, Track3D, PlaneMesh, WorldScene)
│   ├── calibration.py                # EXIF focal length extraction, Brown-Conrady distortion/undistortion, camera matrix K
│   ├── features.py                   # RootSIFT extractor, mutual Lowe ratio matcher, view-graph builder
│   ├── epipolar.py                   # USAC_MAGSAC F/E/H estimation, Sampson error, GRIC/H-ratio degeneracy check, pose recovery + cheirality
│   ├── tracks.py                     # Union-Find multi-view track graph with strict view-uniqueness & DLT triangulation
│   ├── bundle_adjustment.py          # Sparse LM Bundle Adjustment (extrinsics + f + k1,k2 + 3D points) with Cauchy/Huber loss
│   ├── alignment.py                  # Manhattan/gravity world alignment, Umeyama Sim(3) alignment & metrics
│   ├── rectification.py              # Epipolar stereo rectification (H1, H2), multi-plane RANSAC, perspective-free orthographic facade unwarping
│   ├── dense_stereo.py               # Multi-view StereoSGBM depth maps, photometric consistency filter & dense colored point cloud fusion
│   ├── exporter.py                   # PLY point cloud, textured GLB (trimesh), epipolar visual overlays, world_scene.json
│   ├── pipeline.py                   # Master EpipolarWorldPipeline orchestrating Stage 1 -> Stage 7 with progress callbacks
│   ├── synthetic_flatiron.py         # Exact 25° Flatiron 3D ground-truth renderer with configurable lens distortion for T05
│   └── server.py                     # FastAPI server hosting REST API + static Three.js 3D World Studio
├── web/
│   ├── index.html                    # StreetView 3D World Studio UI (3D Explorer, Epipolar Inspector, Rectified Facades, Upload)
│   ├── styles.css                    # Precision dark geospatial/photogrammetry studio styling
│   └── app.js                        # Three.js WebGL2 engine (dense cloud, textured facades, frustums, StreetView pose-warp, epipolar canvas)
├── datasets/
│   ├── flatiron_nyc/                 # Real multi-angle NYC Flatiron Building photographs + attribution manifest
│   └── flatiron_synthetic/           # Generated ground-truth synthetic Flatiron benchmark + ground_truth.json
├── outputs/                          # Reconstructed 3D worlds (.glb, .ply, rectified textures, world_scene.json)
├── tests/
│   ├── test_calibration_features.py  # T01, T02
│   ├── test_epipolar_ba.py           # T03, T04
│   ├── test_pipeline_flatiron.py     # T05, T06, T07, T08
└── swarm_logs/                       # Live local Tri-Council + Claude Endgegner transcripts & scorecards
```

---

## 4. Multi-Iteration Sovereign Execution Plan

1. **Iteration Cycle 1 (Core Build — Local LLM Swarm)**:
   - **Gemma 4 Turbo (`gemma4:26b`, `think: false`)**: Structural contracts, `schemas.py`, module signatures, JSON schemas.
   - **Mistral Small 3.1 (`mistral-small:24b`)**: Exact projective geometry, Sampson error, Brown–Conrady & sparse Jacobian math verification.
   - **Qwen 3 MoE (`qwen3:30b-a3b`, `num_predict: 8192`)**: High-throughput bulk scaffolding of core Python modules & Three.js studio skeleton.
   - **Inkling 2 Mini (`inkling-2-mini:latest`)**: Precision implementation of incremental SfM, Sparse BA, Dense SGBM, Facade Unwarping, FastAPI server, Three.js viewer, and comprehensive `pytest` suite.
   - **Outside Judge**: Runs `bash run_tests.sh` (`pytest` + `py_compile` + `node --check`).
2. **Iteration Cycle 2 (Adversarial Red-Team & Hardening — Local LLM Swarm)**:
   - **DeepSeek-R1 (`deepseek-r1:14b`) & Mistral Small (`mistral-small:24b`)**: Deep adversarial audit of math stability, degenerate view pairs, real-world Flatiron image matching failures, coordinate-system handedness (OpenCV Y-down vs Three.js Y-up), and memory safety.
   - **Inkling 2 Mini**: Applies surgical upgrades & tuning until ALL synthetic AND real NYC Flatiron tests pass cleanly with high reconstruction quality.
3. **Iteration Cycle 3 (Real Flatiron NYC End-to-End Polish & Visual Upgrade)**:
   - Reconstructs BOTH the real NYC Flatiron dataset and the synthetic ground-truth Flatiron benchmark, inspects actual metrics (inliers, reprojection RMSE, wedge angle, dense point count, rectified facade sharpness), and refines until results look genuinely compelling!
4. **Phase 3 (Anthropic Claude Endgegner Verification)**:
   - Dispatches full codebase + real Flatiron reconstruction telemetry to **Claude Opus 5.5 / Sonnet 5.5** via `tools/claude_bridge.py` for uncompromising final-boss audit, then implements every valid finding and re-runs the Outside Judge!
5. **Phase 4 (Gemini 4 Neon Final QA & Live Browser Visual Inspection)**:
   - Launches the FastAPI + Three.js server, inspects the live 3D Flatiron World, Street View pose transitions, epipolar line overlays, and rectified facades inside Chrome via headless/live browser inspection, checks zero console errors, writes the 20% innovation tangent RFC, and commits Sovereign VCS snapshots!
