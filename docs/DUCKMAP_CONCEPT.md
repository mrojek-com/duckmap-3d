# 🦆 DuckMap 3D — MicroDuck × EpipolarWorld3D Concept & Adversarial Challenge

> **Date:** December 1, 2026  
> **System Fusion:** **MicroDuck Sovereign Edge** × **Built-In Epipolar Geometry Core (`duckmap/geometry/`)**  
> **Target Hardware:** 15-DOF MicroDuck (14× Dynamixel XL330-M288-T, IMU, VL53L5CX 8×8 ToF, Ankle Roller-Skate Wheels, Head NFC) + Mac Mini M6 (32 GB Unified Memory)  
> **Core Scope:** Mode 1 (Duck-Orbit 3D Scanner) · Mode 2 (Visual GPS / Self-Localization) · Mode 3 (Spatial Memory) · Mode 5 (3D Diff-World Privacy Sentinel)

---

## 1. Executive Concept: One Epipolar Brain, Four Home Superpowers

Instead of building four unrelated robotics apps, **DuckMap 3D** unites all four requested capabilities on top of a **single persistent, metric, gravity-aligned Epipolar 3D World** computed privately on your Mac Mini M6:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                     MICRODUCK (Embodied Sensor Node)                    │
│  • "Stop-Bob-Snap" Capture Gait (zero motion blur + known 5cm baseline) │
│  • Locked Camera Lens + IMU Gravity + VL53L5CX 8x8 ToF Metric Depth     │
│  • Ankle Skate Mode (low-power smooth patrol) + NFC Dock Anchors        │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ Wi-Fi (Keyframe JPEG + IMU + ToF 8x8 + Joint Angles)
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                MAC MINI M6 (Sovereign Edge Spatial Core)                │
│  ┌──────────────────────────┐    ┌───────────────────────────────────┐  │
│  │   EpipolarWorld3D Core   │───▶│  Persistent Metric 3D World DB    │  │
│  │ • Locked Brown-Conrady K │    │ • Sparse RootSIFT 3D Map (PnP)    │  │
│  │ • RootSIFT + MAGSAC E/F  │    │ • Dense Warped-LRC Point Cloud    │  │
│  │ • True-Gauge Sparse BA   │    │ • Pose-Indexed StreetView Frames  │  │
│  │ • ToF + Kinematic Scale  │    │ • Semantic Object 3D Index        │  │
│  └──────────────────────────┘    └───────────────────────────────────┘  │
│               │                  │                  │                   │
│       ┌───────┴───────┐  ┌───────┴───────┐  ┌───────┴────────┐          │
│       ▼               ▼  ▼               ▼  ▼                ▼          │
│  [1. Duck-Orbit]  [2. Duck GPS]   [3. Spatial Mem]   [5. 3D Diff-World] │
│  360° Metric GLB  <80ms PnP Pose  "Where are keys?"  Private 3D Alerts  │
└─────────────────────────────────────────────────────────────────────────┘
```

### Why MicroDuck + EpipolarWorld3D Is Geometrically Special
Standard photo-to-3D fails or drifts on three things that MicroDuck eliminates by design:
1. **Locked Single-Sensor Calibration**: Calibrate MicroDuck's lens *once* with a checkerboard (`fx, fy, cx, cy, k1, k2`). Bundle Adjustment no longer suffers from the multi-camera/focal-length ambiguity we fought on wild Wikimedia photos.
2. **Free Exact Metric Scale (No Scale Drift)**: Monocular epipolar geometry only recovers structure up to an arbitrary scale factor $s$. MicroDuck has **two independent metric rulers**:
   - **VL53L5CX 8×8 ToF sensor**: 64 real millimeter distance readings per keyframe → solves exact metric scale $s = \text{median}(d_{\text{ToF}} / d_{\text{SfM}})$.
   - **Dynamixel Head-Bob Kinematics**: MicroDuck's 14 encoders know the exact millimeter lateral shift of its head ($\Delta b \approx 4\text{–}6\text{ cm}$), giving an Owl/Pigeon-style calibrated stereo baseline at every stop!
3. **IMU Gravity Lock**: The onboard IMU measures the true gravity vector $\mathbf{g}$ directly, aligning every 3D scan upright ($+Y$ up) with zero heuristic plane guessing.

---

## 2. The Capture Primitive: "Stop-Bob-Snap" (Zero Motion Blur)

Continuous video from a walking biped suffers from heavy rolling-shutter wobble and motion blur. DuckMap 3D solves this with a biologically inspired **Stop-Bob-Snap** capture gait:

1. **Move**: Walk (or skate via ankle wheels) `20–30 cm` to the next viewpoint.
2. **Stabilize**: Enter `PAUSE_POSE` until IMU angular velocity $|\boldsymbol{\omega}| < 2^\circ/\text{s}$ for `150 ms`.
3. **Bob-Snap (Stereo Burst)**:
   - Snap Frame A + record `(IMU_quat, ToF_8x8, head_joints)`.
   - Shift body/head laterally `+5 cm` via smooth inverse kinematics (zero foot lift!).
   - Snap Frame B + record telemetry.
4. **Live Coverage Feedback**: Mac Mini extracts RootSIFT features in `< 60 ms`, verifies epipolar inliers against the previous keyframe, and sends back either `ADVANCE` or `RESHOOT_ANGLE` if overlap drops below 40%.

---

## 3. Detailed Specification of the 4 Selected Modes

### Mode 1: **Duck-Orbit** — Private Home 3D Object Scanner
- **Workflow**: Place an object on a desk or floor (e.g., 3D-printer part, shoe, figurine, mug). Say *"Duck, scan this."*
- **Motion Policy**:
  1. MicroDuck walks toward the object until the center VL53L5CX ToF zone reads `45 cm`.
  2. Executes a closed-loop **360° circular orbit** (`16–24` stops every `15°–22.5°`), using ToF distance to hold constant radius and keeping the object centered in frame.
  3. At each stop, snaps a **two-elevation pair** (neutral pitch + elevated pitch) to eliminate top-surface blind spots.
- **Output**:
  - Mac Mini runs EpipolarWorld3D with locked `K` + ToF metric scale → produces a **millimeter-calibrated `.ply` / textured `.glb`** (and optionally warm-starts our **MLX 3D Gaussian Splatting tangent**).
  - Ready to drop straight into Blender, Bambu Studio / PrusaSlicer (for reverse-engineering parts), or Three.js.

### Mode 2: **Duck GPS** — Visual Self-Localization & Autonomous Dock Return
- **Workflow**: One-time room mapping patrol creates a persistent `room_map.json` (sparse 3D RootSIFT descriptors + 3D points + camera graph).
- **Runtime Localization Loop (`< 80 ms` on Mac Mini)**:
  1. MicroDuck pauses and sends 1 keyframe (`640×480` or `1024×768`).
  2. Mac Mini matches RootSIFT descriptors against the saved 3D map descriptors (using a vocabulary/FLANN index).
  3. Runs `cv2.solvePnPRansac` + `solvePnPRefineLM` using locked `K` → recovers MicroDuck's exact 6-DOF pose `(X, Y, Z, yaw, pitch, roll)` in the room to within **~1–3 cm**.
- **Closed-Loop Applications**:
  - Zero-drift navigation across rooms (*"Go to the desk"*, *"Wait by the door"*).
  - **Autonomous Charging Return**: Visual GPS guides MicroDuck within `30 cm` of the charging dock, where the **Head NFC reader** / dock AprilTag takes over for final millimeter docking.

### Mode 3: **Spatial Memory** — *"Duck, Where Did I Leave My Keys?"*
- **Workflow**:
  1. During scheduled or voice-triggered patrols (or desk sweeps), every localized keyframe `(pose, depth_map, ToF, timestamp)` is passed through a **100% local Vision-Language Model** on the Mac Mini (e.g., `gemma4:26b` / `qwen3-vl` or lightweight open-vocabulary detector like YOLO-World / GroundingDINO).
  2. Detected 2D bounding boxes `(u, v)` are ray-cast through the solved camera pose `(R, t, K)` and intersected with the Epipolar dense depth map / ToF reading to store a **3D semantic memory record**:
     ```json
     {"label": "headphones", "xyz_m": [1.42, 0.76, -2.18], "last_seen": "2026-12-01T18:10:00", "frame_id": 47, "room": "office_desk"}
     ```
  3. **Query**: Ask *"Where are my glasses?"* → Mac Mini shows the exact StreetView pose-warped frame + 3D highlight on screen, AND MicroDuck can physically walk/turn its head to point straight at `(1.42, 0.76, -2.18)`.

### Mode 5: **3D Diff-World** — Privacy-First Home Sentinel
- **Workflow**:
  1. **Baseline Freeze**: Capture and lock a clean 3D baseline map of your room (`baseline_voxels`, `3 cm` voxel grid).
  2. **Patrol Relocalization (Critical Design Rule)**: On subsequent patrols, **NEVER** rebuild a fresh SfM world from scratch (which introduces Sim(3) gauge drift). Instead, localize every patrol frame into the **frozen baseline coordinate frame** via Mode 2 (`solvePnPRansac`), then run dense stereo between consecutive patrol frames.
  3. **3D Geometric Change Detection**:
     - Project new patrol 3D points into the `3 cm` baseline voxel grid.
     - Flag a voxel cluster as **"NEW OBJECT"** (e.g., parcel, bag, clutter) or **"MISSING OBJECT"** (e.g., laptop taken from desk, door opened) ONLY if:
       - Deviation exceeds `4 cm` in 3D space (ignores shadows, sunbeams, and white-balance shifts!), AND
       - Confirmed consistently from **≥ 2 distinct patrol viewpoints** (epipolar multi-view verification kills single-frame stereo noise).
  4. **100% Local Privacy Guarantee**: Raw home frames never leave your LAN; alerts render directly inside your local EpipolarWorld3D StreetView UI.

---

## 4. Adversarial Red-Team Challenge: 8 Hard Truths That Can Break This

Before writing a line of code, here is an **unfiltered engineering stress test** of every assumption above — what will break in a real home, and whether each risk is solvable or a genuine boundary.

### Challenge #1: **The OV2640 Camera Trap (CRITICAL — Hardware Gate)**
- **The Challenge**: Your current ESP32-S3 blueprint uses an **OV2640** (\$2 sensor). In real indoor lighting, OV2640 suffers from harsh JPEG compression artifacts, low dynamic range, strong rolling shutter, fixed-focus softness, and slow ~1–2 fps full-res readout over DVP.
  - **Impact**: Mode 2 (coarse room GPS) can barely work at `800×600`, **but Mode 1 (3D object scanning) and dense stereo in Mode 5 will look muddy and noisy.**
- **Verdict / Fix**: Treat the camera as a **two-tier gate**:
  - *Tier A (OV2640)*: Good enough for Mode 2 (Duck GPS) and coarse Mode 3 (Spatial Memory) in bright light.
  - *Tier B (Pi Zero 2W + Pi Camera Module 3 Wide / Autofocus, ~€45 total)*: Required if you want genuinely sharp Mode 1 (3D object scanning) and Mode 5 (clean dense 3D diffs).

### Challenge #2: **The 25 cm Floor-Height Blind Spot (CRITICAL — Physics)**
- **The Challenge**: MicroDuck is roughly **25–30 cm tall**. Walking on the living room floor, its camera sees chair legs, baseboards, cables, and the *underside* of tables — **it physically cannot see keys, glasses, or wallets sitting on a 75 cm table or kitchen counter!**
- **Verdict / Fix**: Don't pretend a floor-walking duck has X-ray vision over tables. Split the concept honestly into **two physical zones**:
  - **Desk-Top Zone** (*MicroDuck lives on your desk*): Unlocks Mode 1 (Duck-Orbit 3D scanning on the desk mat!), Mode 3 (desk clutter/glasses/airpods/coffee tracking), and Mode 5 (desk sentinel while you're away).
  - **Floor Zone** (*MicroDuck patrols the room*): Unlocks Mode 2 (room GPS + charging dock return), Mode 5 (open doors, packages at the front door, floor clutter, pets), and Mode 3 for floor/low-shelf items (shoes, backpacks, packages).

### Challenge #3: **Blank White Walls & Shiny Surfaces (The Epipolar Feature Desert)**
- **The Challenge**: Epipolar RootSIFT + StereoSGBM thrives on textured architecture (like NYC's Flatiron Building), **but modern apartments have smooth white drywall, glass tables, mirrors, and glossy floors** with almost zero corners!
  - On a blank white wall, RootSIFT finds `< 10` matches → Mode 2 loses GPS lock, and Mode 1 fails on shiny black/white plastic objects (like an AirPods case or black glossy mug).
- **Verdict / Fix**:
  - **Room Mapping (Mode 2/5)**: Always keep **head pitch slightly varied** to include wall art, doorframes, bookshelves, and furniture edges; add **2–3 subtle miniature AprilTags** near low-texture corridors/charging dock as fail-safe 6-DOF anchors; fuse **VL53L5CX ToF** so obstacle avoidance never depends on visual features.
  - **Object Scanning (Mode 1)**: Place objects on a **printed high-texture scanning mat** (like a subtle geometric/newspaper coaster) — the mat guarantees 100% locked camera poses around even a featureless shiny white mug!

### Challenge #4: **Battery & Thermal Limits of Bipedal Patrol**
- **The Challenge**: Driving 14× Dynamixel XL330 servos continuously on a 2S Li-Ion pack gives roughly **15–25 minutes** of active bipedal walking before battery sag or hip-servo heat buildup. A slow Stop-Bob-Snap walking patrol of a 3-room apartment could drain 60% of the battery in one loop.
- **Verdict / Fix**:
  - Exploit MicroDuck's **ankle roller-skate wheels** for flat-floor transit (huge power savings + smoother motion!).
  - Limit automated Mode 3/5 patrols to **targeted 2–3 minute micro-sweeps** of 1–2 high-value zones (e.g., desk + hallway/front door), followed immediately by **Mode 2 visual homing back to the charging dock** (leveraging your Dev Pack's 24/7 battery loop).

### Challenge #5: **Mode 1 ("Duck-Orbit") vs. Just Using Your iPhone**
- **The Challenge (Brutal Product Honesty)**: Let's be real — taking 30 photos of a sneaker with an iPhone (or Apple Object Capture / Polycam) takes 25 seconds and uses a 48 MP sensor + LiDAR. Why would anyone wait 2 minutes for a tiny duck to walk around a mug?
- **Verdict / Where Duck-Orbit *Actually* Wins**:
  - As a **standalone commercial 3D scanner product**, it does *not* beat an iPhone.
  - As a **personal sovereign robotics capability**, it is *genuinely magical*: hands-free automated scanning (*"Duck, scan this part while I keep coding"*), an unbeatable demo of embodied spatial AI, and the exact same geometric engine that powers Modes 2, 3, and 5 (zero wasted code!).

### Challenge #6: **3D Diff-World False Positives (Drift, Lighting, Curtains & Pets)**
- **The Challenge**: If your room map drifts by just `3 cm` between yesterday and today, naive point-cloud differencing will flag **every single wall and table edge as an intruder**! Worse, moving curtains, shifting sunlight, or a cat will trigger constant noise.
- **Verdict / Fix**:
  1. **Frozen Baseline Gauge**: Never run fresh global SfM on patrol runs — strictly localize patrol frames into the **locked baseline map** via PnP (`reproj_err < 1.5 px` gate).
  2. **Geometry-First, Semantic-Second**: Flag only 3D voxel clusters `> 10 cm³` that move `> 4 cm` across `≥ 2` views, then ask local `gemma4:26b` / `qwen3` *"What changed inside this cropped 3D box?"* to ignore curtains/shadows and report *"Amazon parcel placed by front door."*

### Challenge #7: **Dynamic Drift & Long-Term Map Decay**
- **The Challenge**: Over weeks, you move chairs, rearrange books, and change lighting (day vs. night lamps). Eventually Mode 2's RootSIFT features from Day 1 stop matching Day 30 at night.
- **Verdict / Fix**: Store **multi-illumination keyframe banks** (1 daytime pass + 1 evening lamp pass merged into the same frozen world coordinate frame via shared static landmarks like doorways/pictures/window frames), and slowly retire descriptors attached to movable objects while locking static architectural descriptors (walls/frames/shelves).

### Challenge #8: **The Sovereign Privacy Boundary**
- **The Challenge**: Your MicroDuck blueprint supports hybrid Cloud Gemini Live + Local Mac Mini Ollama. If Mode 3 (Spatial Memory) or Mode 5 (Home Sentinel) accidentally routes home patrol images to cloud APIs, the *"100% private home scanner"* promise is broken.
- **Verdict / Fix**: Enforce a **hard network-isolation flag (`SOVEREIGN_LOCAL_ONLY=true`)** inside the Mac Mini gateway for all `DuckMap 3D` patrol/scan pipelines — zero outbound packets, 100% local OpenCV + EpipolarWorld3D + local Ollama/MLX VLM.

---

## 5. Honest Verdict & Recommended Build Sequence

| Mode | Feasibility Today | Real-World Utility | Hardware Dependency | Build Priority |
|---|---|---|---|---|
| **Mode 1: Duck-Orbit 3D Scanner** | **High** (works on desk mat today!) | High wow-factor / hobby & 3D printing | Best with Pi Cam 3 (works coarse on OV2640) | **Phase 1 (Sim → Desk MVP)** |
| **Mode 2: Duck GPS (Visual Reloc)** | **Very High** (`solvePnPRansac` already built!) | **Foundational** (unlocks Modes 3, 5 & dock return) | Works on OV2640 + ToF + NFC | **Phase 1 (Core Backbone)** |
| **Mode 3: Spatial Memory** | **High** (on Desk & Floor zones) | Very useful (*"Where did I leave X?"*) | Works on OV2640 + local VLM on Mac Mini | **Phase 2** |
| **Mode 5: 3D Diff-World Sentinel** | **Medium-High** (needs frozen-gauge PnP) | Strong sovereign privacy differentiator | Needs reliable Mode 2 + Pi Cam 3 recommended | **Phase 3** |

### Recommended First Step (Zero Hardware Risk — Test in Simulation First!)
You already have `pollen-robotics-microduck-simulator` (MuJoCo) and `EpipolarWorld3D` running on your Mac Mini:
1. **Phase 0 (Simulation Proof — 1 Day)**: Spawn a 3D object + room inside MicroDuck's MuJoCo simulator, run the **Stop-Bob-Snap 360° Duck-Orbit controller**, stream virtual RGB + ToF + IMU frames straight into `EpipolarWorld3D`'s FastAPI server, and verify:
   - Mode 1 reconstructs the scanned object to `< 2 mm` metric error,
   - Mode 2 relocalizes a random dropped duck pose in `< 80 ms` to `< 1 cm`,
   - Mode 5 detects a moved mug/box in 3D with zero wall false positives!
2. **Phase 1 (Real Hardware Desk MVP)**: Port the exact same WebSocket client to MicroDuck (recommend upgrading the head camera to **Pi Zero 2W + Pi Cam 3 Wide** if Mode 1 scan quality matters most).

---

## 6. Locked Design Blueprint (Post-`/grill-me` Decisions)

All 6 core architectural forks have been stress-tested and locked:

| Decision Axis | Locked Choice | Risks Permanently Neutralized |
|---|---|---|
| **1. Physical Zone** | **Desk-Top First** | Eliminates the 25 cm floor-level height blind spot; puts Mode 1, Mode 3 (keys/glasses/gadgets), and Mode 5 in direct line of sight while cutting battery draw 5×. |
| **2. Validation & Optics** | **MuJoCo Sim First → Pi Zero 2W + Pi Cam 3 Autofocus (~€45)** | Eliminates fixed-focus OV2640 close-range blur (`10–40 cm` desk range) and validates the full math & motion policy before buying/mounting hardware. |
| **3. Workspace Anchor & Safety** | **Custom "DuckPad" Textured Desk Mat** (subtle micro-texture + corner scale/boundary markers) | Solves featureless white desks & glossy objects, guarantees `< 1 mm` metric calibration, locks the frozen baseline frame for Mode 5 (zero wall drift), and enforces a hard desk-edge cliff geofence. |
| **4. Mode 1 Output Contract** | **Metric Textured `.glb` + Flat-Bottom Watertight `.stl`** | Uses the known DuckPad plane (`y = 0`) to segment the object cleanly and cap the base watertight for both Blender/WebGL viewing and 3D printing (~15–25 s on Mac Mini M6). |
| **5. Privacy & AI Contract** | **Hard 100% Local Sovereign Mode** (`SOVEREIGN_LOCAL_ONLY=true`) | Zero desk frames (monitors, notes, personal items) ever leave your LAN; Mac Mini M6 runs EpipolarWorld3D + local Ollama/MLX VLM exclusively. |
| **6. Autonomy Trigger** | **On-Demand + Mac-Lock Idle Patrol** (integrated with `duck_idle_arbiter.py`) | Mode 1 runs only on explicit command; Modes 3 & 5 patrol automatically only when your Mac locks / you step away — zero interference while working. |

### Phase 0 MuJoCo Verification Gates (Before Real Hardware)
1. **DuckPad Calibration & Geofence Gate**: Visual GPS (`solvePnPRansac`) relocalizes a randomly dropped MicroDuck on the virtual DuckPad in `< 80 ms` with `< 5 mm` position error and `0` geofence boundary violations.
2. **Mode 1 Duck-Orbit Gate**: 18-view dual-elevation Stop-Bob-Snap orbit around a known synthetic 3D desk object produces a watertight flat-bottom `.stl` + textured `.glb` within `< 2 mm` Chamfer accuracy in `< 25 s`.
3. **Mode 3 + Mode 5 Gate**: Adding/moving a virtual mug & keys on the DuckPad during a simulated Mac-lock patrol triggers **100% detection of moved objects (`> 2 cm` 3D voxel delta)** with **0 false-positive wall/mat alerts**, indexing the keys' 3D coordinate & StreetView frustum cleanly.

