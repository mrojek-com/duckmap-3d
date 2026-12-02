"""
MuJoCo 4.1 Desk-Top Simulation Environment for DuckMap 3D.

Renders physically accurate RGB, metric VL53L5CX 8x8 ToF depth, IMU gravity,
and Pi Camera Module 3 optics (with optional Brown-Conrady distortion) for:
  - Mode 1: Duck-Orbit 360-degree dual-elevation 3D object scanning
  - Mode 2: Random-pose Visual GPS drop-test evaluation
  - Mode 3 & Mode 5: Baseline vs. Mac-Lock Sentinel Patrol (with MOVED/ADDED/REMOVED desk items)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mujoco
import numpy as np

from duckmap.geometry.calibration import undistort_points_brown_conrady
from duckmap.geometry.schemas import CameraIntrinsics
from duckmap.duckpad import (
    DUCKPAD_DEPTH_M,
    DUCKPAD_WIDTH_M,
    generate_duckpad_texture,
)

# Proper SO(3) transform (det = +1) mapping MuJoCo (+Z up) -> DuckPad / EpipolarWorld3D (+Y up)
#   x_ep = x_mj,  y_ep = z_mj,  z_ep = -y_mj
MJ_TO_EP = np.array([
    [1.0,  0.0, 0.0],
    [0.0,  0.0, 1.0],
    [0.0, -1.0, 0.0],
], dtype=np.float64)
EP_TO_MJ = MJ_TO_EP.T


@dataclass
class DeskObjectSpec:
    name: str
    category: str
    pos_ep: Tuple[float, float, float]  # Center bottom in Epipolar +Y-up meters (x, 0, z)
    size_m: Tuple[float, float, float]  # Bounding extents (width_x, height_y, depth_z)
    shape: str                          # "tower" | "cylinder" | "box"


@dataclass
class DuckFrame:
    frame_id: int
    name: str
    image_bgr: np.ndarray                          # Rendered or real BGR camera frame
    intrinsics: CameraIntrinsics                   # Calibrated camera intrinsics (e.g. Pi Cam 3)
    tof_8x8_m: Optional[np.ndarray] = None         # Optional VL53L5CX 8x8 metric distance matrix (m)
    imu_gravity: Optional[np.ndarray] = None       # Optional unit gravity vector in camera frame
    gt_R_ep: Optional[np.ndarray] = None           # Optional simulation GT world->cam R (+Y-up)
    gt_t_ep: Optional[np.ndarray] = None           # Optional simulation GT world->cam t (+Y-up)
    gt_center_ep: Optional[np.ndarray] = None      # Optional simulation GT camera center (+Y-up m)
    is_bob_pair_second: bool = False


def _generate_object_textures(tex_dir: Path) -> Dict[str, Path]:
    """Generates rich procedural textures for desk objects so SIFT & stereo lock cleanly."""
    tex_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    # 1. Hero 3D-Printable Mechanical Tower Texture (machined slate + orange calibration bands + rivets)
    hero = np.full((512, 512, 3), (125, 115, 105), dtype=np.uint8)
    rng = np.random.default_rng(101)
    for y in range(0, 512, 32):
        cv2.line(hero, (0, y), (512, y), (70, 62, 55), 2)
    for x in range(0, 512, 32):
        cv2.line(hero, (x, 0), (x, 512), (80, 72, 65), 2)
    # Distinct colorful geometric decals per quadrant so every viewing angle is unique
    for _ in range(180):
        px, py = int(rng.integers(12, 500)), int(rng.integers(12, 500))
        rad = int(rng.integers(5, 18))
        col = (int(rng.integers(35, 240)), int(rng.integers(55, 225)), int(rng.integers(40, 245)))
        if rng.random() > 0.45:
            cv2.rectangle(hero, (px - rad, py - rad), (px + rad, py + rad), col, 2)
        else:
            cv2.circle(hero, (px, py), rad // 2, col, -1)
    cv2.rectangle(hero, (0, 210), (512, 245), (30, 145, 240), -1)
    cv2.putText(hero, "DUCK-SCAN PART #01 // 64mm", (28, 236), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (15, 15, 20), 2)
    paths["hero"] = tex_dir / "tex_hero.png"
    cv2.imwrite(str(paths["hero"]), hero)

    # 2. Ceramic Coffee Mug Texture (terracotta + cream stripes + coffee emblem)
    mug = np.full((512, 512, 3), (62, 92, 185), dtype=np.uint8)
    for y in range(20, 500, 48):
        cv2.rectangle(mug, (0, y), (512, y + 14), (215, 232, 242), -1)
    for x in range(16, 512, 64):
        cv2.circle(mug, (x, 256), 14, (40, 55, 95), -1)
        cv2.drawMarker(mug, (x, 120), (245, 245, 245), cv2.MARKER_DIAMOND, 18, 2)
    paths["mug"] = tex_dir / "tex_mug.png"
    cv2.imwrite(str(paths["mug"]), mug)

    # 3. Brass Key Fob Texture (amber gold + crisp black key teeth pattern)
    keys = np.full((256, 256, 3), (35, 185, 235), dtype=np.uint8)
    for i in range(0, 256, 24):
        cv2.rectangle(keys, (i, 0), (i + 10, 256), (30, 50, 70), -1)
    for j in range(16, 256, 32):
        cv2.circle(keys, (128, j), 8, (240, 245, 250), -1)
    cv2.putText(keys, "KEYS", (52, 136), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (15, 25, 40), 4)
    paths["keys"] = tex_dir / "tex_keys.png"
    cv2.imwrite(str(paths["keys"]), keys)

    # 4. Wireless Earbuds Case Texture (crisp white + teal status stripe)
    buds = np.full((256, 256, 3), (235, 238, 242), dtype=np.uint8)
    cv2.rectangle(buds, (0, 108), (256, 148), (225, 180, 40), -1)
    for x in range(20, 240, 36):
        cv2.drawMarker(buds, (x, 60), (50, 60, 75), cv2.MARKER_CROSS, 14, 2)
        cv2.drawMarker(buds, (x, 196), (50, 60, 75), cv2.MARKER_TILTED_CROSS, 14, 2)
    paths["earbuds"] = tex_dir / "tex_earbuds.png"
    cv2.imwrite(str(paths["earbuds"]), buds)

    # 5. New Parcel Box Texture (kraft cardboard + shipping tape + green label)
    box = np.full((512, 512, 3), (95, 145, 190), dtype=np.uint8)
    cv2.rectangle(box, (220, 0), (292, 512), (160, 195, 220), -1)
    cv2.rectangle(box, (45, 45), (195, 195), (242, 244, 246), -1)
    for y in range(65, 180, 14):
        cv2.line(box, (60, y), (180, y), (30, 35, 40), 4)
    cv2.rectangle(box, (315, 290), (475, 445), (85, 185, 70), -1)
    cv2.putText(box, "PARCEL", (328, 378), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 3)
    paths["parcel"] = tex_dir / "tex_parcel.png"
    cv2.imwrite(str(paths["parcel"]), box)

    return paths


def get_scenario_objects(scenario: str) -> List[DeskObjectSpec]:
    """
    Returns exact ground-truth desk object layouts for each Phase 0 scenario:
      - 'orbit_scan': Hero 3D-printable stepped mechanical tower centered on the DuckPad
      - 'patrol_baseline': Full desk scene (hero tower + mug + keys + earbuds)
      - 'patrol_sentinel': Post-Mac-Lock scene (keys MOVED 16 cm, earbuds REMOVED, parcel_box ADDED; mug & tower unchanged)
    """
    hero = DeskObjectSpec("hero_part", "3d_part", (0.0, 0.0, 0.0), (0.068, 0.092, 0.068), "tower")
    mug = DeskObjectSpec("coffee_mug", "mug", (-0.140, 0.0, -0.055), (0.068, 0.088, 0.068), "cylinder")

    if scenario == "orbit_scan":
        return [hero]
    if scenario == "patrol_baseline":
        return [
            hero,
            mug,
            DeskObjectSpec("brass_keys", "keys", (0.130, 0.0, -0.055), (0.062, 0.026, 0.044), "box"),
            DeskObjectSpec("earbuds_case", "earbuds", (-0.115, 0.0, 0.085), (0.058, 0.032, 0.046), "box"),
        ]
    if scenario == "patrol_sentinel":
        return [
            hero,
            mug,
            # keys MOVED by ~16.5 cm across the DuckPad!
            DeskObjectSpec("brass_keys", "keys", (0.085, 0.0, 0.095), (0.062, 0.026, 0.044), "box"),
            # earbuds_case REMOVED from (-0.115, +0.085)!
            # parcel_box ADDED at a clear right-rear spot (+0.145, -0.095)!
            DeskObjectSpec("parcel_box", "parcel", (-0.015, 0.0, 0.105), (0.072, 0.064, 0.072), "box"),
        ]
    raise ValueError(f"Unknown DuckMap scenario: {scenario}")


def _build_mujoco_desk_xml(
    duckpad_png: Path,
    obj_textures: Dict[str, Path],
    objects: List[DeskObjectSpec],
    width: int,
    height: int,
    fovy_deg: float = 52.0,
) -> str:
    """Builds a crisp MJCF XML for the DuckPad desk scene with exact metric coordinates."""
    mat_hx = DUCKPAD_WIDTH_M * 0.5
    mat_hy = DUCKPAD_DEPTH_M * 0.5

    obj_xml_parts = []
    for obj in objects:
        # Convert DuckPad +Y-up center (x, 0, z) -> MuJoCo +Z-up (x, -z, 0)
        mx, my = obj.pos_ep[0], -obj.pos_ep[2]
        wx, hy, dz = obj.size_m
        if obj.shape == "tower":
            # Sculpted 3-tier 3D-printable mechanical bracket/tower with known metric geometry
            obj_xml_parts.append(f"""
            <body name="{obj.name}" pos="{mx:.4f} {my:.4f} 0.0">
              <geom name="{obj.name}_base" type="box" size="{wx*0.5:.4f} {dz*0.5:.4f} {hy*0.24:.4f}" pos="0 0 {hy*0.24:.4f}" material="mat_hero"/>
              <geom name="{obj.name}_mid" type="cylinder" size="{wx*0.38:.4f} {hy*0.20:.4f}" pos="0 0 {hy*0.64:.4f}" material="mat_hero"/>
              <geom name="{obj.name}_top" type="box" size="{wx*0.26:.4f} {dz*0.26:.4f} {hy*0.10:.4f}" pos="0 0 {hy*0.90:.4f}" material="mat_hero"/>
              <geom name="{obj.name}_fin_l" type="box" size="0.008 {dz*0.42:.4f} {hy*0.30:.4f}" pos="-{wx*0.36:.4f} 0 {hy*0.42:.4f}" material="mat_hero"/>
              <geom name="{obj.name}_fin_r" type="box" size="0.008 {dz*0.42:.4f} {hy*0.30:.4f}" pos="{wx*0.36:.4f} 0 {hy*0.42:.4f}" material="mat_hero"/>
            </body>""")
        elif obj.shape == "cylinder":
            obj_xml_parts.append(f"""
            <body name="{obj.name}" pos="{mx:.4f} {my:.4f} 0.0">
              <geom name="{obj.name}_body" type="cylinder" size="{wx*0.5:.4f} {hy*0.5:.4f}" pos="0 0 {hy*0.5:.4f}" material="mat_mug"/>
              <geom name="{obj.name}_handle" type="box" size="0.014 0.006 {hy*0.28:.4f}" pos="{wx*0.56:.4f} 0 {hy*0.52:.4f}" material="mat_mug"/>
            </body>""")
        else:
            mat_name = {
                "keys": "mat_keys",
                "earbuds": "mat_earbuds",
                "parcel": "mat_parcel",
            }.get(obj.category, "mat_hero")
            obj_xml_parts.append(f"""
            <body name="{obj.name}" pos="{mx:.4f} {my:.4f} 0.0">
              <geom name="{obj.name}_geom" type="box" size="{wx*0.5:.4f} {dz*0.5:.4f} {hy*0.5:.4f}" pos="0 0 {hy*0.5:.4f}" material="{mat_name}"/>
            </body>""")

    return f"""<mujoco model="duckmap_desk">
  <visual>
    <global offwidth="{width}" offheight="{height}" fovy="{fovy_deg}"/>
    <headlight diffuse="0.55 0.55 0.55" ambient="0.35 0.35 0.35" specular="0.15 0.15 0.15"/>
  </visual>
  <asset>
    <texture name="tex_duckpad" type="2d" file="{duckpad_png.as_posix()}"/>
    <material name="mat_duckpad" texture="tex_duckpad" specular="0.05" shininess="0.1" reflectance="0.0"/>
    <texture name="tex_hero" type="2d" file="{obj_textures['hero'].as_posix()}"/>
    <material name="mat_hero" texture="tex_hero" specular="0.15" shininess="0.25"/>
    <texture name="tex_mug" type="2d" file="{obj_textures['mug'].as_posix()}"/>
    <material name="mat_mug" texture="tex_mug" specular="0.25" shininess="0.4"/>
    <texture name="tex_keys" type="2d" file="{obj_textures['keys'].as_posix()}"/>
    <material name="mat_keys" texture="tex_keys" specular="0.35" shininess="0.5"/>
    <texture name="tex_earbuds" type="2d" file="{obj_textures['earbuds'].as_posix()}"/>
    <material name="mat_earbuds" texture="tex_earbuds" specular="0.2" shininess="0.3"/>
    <texture name="tex_parcel" type="2d" file="{obj_textures['parcel'].as_posix()}"/>
    <material name="mat_parcel" texture="tex_parcel" specular="0.05" shininess="0.1"/>
  </asset>
  <worldbody>
    <light pos="0.3 -0.4 0.9" dir="-0.25 0.35 -0.9" diffuse="0.75 0.74 0.72" castshadow="false"/>
    <light pos="-0.4 0.3 0.8" dir="0.35 -0.25 -0.9" diffuse="0.45 0.48 0.52" castshadow="false"/>
    <!-- Wooden desk backing -->
    <geom name="desk_surface" type="box" size="0.65 0.48 0.015" pos="0 0 -0.016" rgba="0.34 0.25 0.17 1"/>
    <!-- Exact 600mm x 440mm DuckPad Scanning Mat with top surface at Z = 0.000m -->
    <geom name="duckpad_mat" type="box" size="{mat_hx:.4f} {mat_hy:.4f} 0.001" pos="0 0 -0.001" material="mat_duckpad"/>
    <!-- Movable MicroDuck Head Camera Body (Free-posed via mocap for Stop-Bob-Snap) -->
    <body name="duck_head" mocap="true" pos="0.0 -0.24 0.18">
      <camera name="duck_cam" mode="fixed" fovy="{fovy_deg}" pos="0 0 0"/>
    </body>
    {"".join(obj_xml_parts)}
  </worldbody>
</mujoco>"""


def _look_at_quat_mj(eye_mj: np.ndarray, target_mj: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes MuJoCo camera body quaternion (w, x, y, z) and OpenCV world->cam rotation R_ep
    for a camera at `eye_mj` looking at `target_mj` with world +Z up.
    MuJoCo camera local axes: +X right, +Y up, -Z forward.
    """
    fwd = target_mj - eye_mj
    fwd /= np.linalg.norm(fwd) + 1e-12
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up) + 1e-12

    # MuJoCo camera rotation matrix (columns = local X, Y, Z in world MuJoCo frame)
    R_cam_to_mj = np.column_stack([right, up, -fwd])
    quat_wxyz = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat_wxyz, R_cam_to_mj.ravel())

    # Convert to OpenCV world->cam in DuckPad +Y-up coordinates:
    # OpenCV camera axes in world: right = +X_cam, down = -Y_cam, forward = +Z_cam
    right_ep = MJ_TO_EP @ right
    down_ep = MJ_TO_EP @ (-up)
    fwd_ep = MJ_TO_EP @ fwd
    R_ep = np.vstack([right_ep, down_ep, fwd_ep])
    return quat_wxyz, R_ep


def _apply_radial_distortion(img_bgr: np.ndarray, intr: CameraIntrinsics) -> np.ndarray:
    """Applies realistic Pi Camera Module 3 Brown-Conrady lens distortion via bilinear cv2.remap."""
    if abs(intr.k1) < 1e-9 and abs(intr.k2) < 1e-9:
        return img_bgr
    h, w = img_bgr.shape[:2]
    u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    pts = np.stack([u_grid.ravel(), v_grid.ravel()], axis=1)
    undist = undistort_points_brown_conrady(pts, intr)
    map_x = undist[:, 0].reshape(h, w).astype(np.float32)
    map_y = undist[:, 1].reshape(h, w).astype(np.float32)
    return cv2.remap(img_bgr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class MuJoCoDuckDeskSim:
    """Headless MuJoCo 4.1 Desk-Top Simulator for MicroDuck Stop-Bob-Snap Capture."""

    def __init__(
        self,
        assets_dir: str | Path,
        scenario: str = "orbit_scan",
        width: int = 800,
        height: int = 600,
        fovy_deg: float = 52.0,
        k1: float = -0.14,
        k2: float = 0.03,
    ):
        self.assets_dir = Path(assets_dir)
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        self.scenario = scenario
        self.width = width
        self.height = height
        self.fovy_deg = fovy_deg
        self.objects = get_scenario_objects(scenario)

        self.duckpad_png = self.assets_dir / "duckpad_mat.png"
        if not self.duckpad_png.exists():
            generate_duckpad_texture(self.duckpad_png, width_px=2048)
        self.obj_textures = _generate_object_textures(self.assets_dir / "textures")

        xml_str = _build_mujoco_desk_xml(
            self.duckpad_png, self.obj_textures, self.objects, width, height, fovy_deg
        )
        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.data = mujoco.MjData(self.model)

        fy = 0.5 * height / math.tan(math.radians(fovy_deg) * 0.5)
        self.intrinsics = CameraIntrinsics(
            width=width,
            height=height,
            fx=float(fy),
            fy=float(fy),
            cx=float(width) * 0.5,
            cy=float(height) * 0.5,
            k1=k1,
            k2=k2,
            focal_source="calibrated_picam3",
        )

    def render_pose(
        self,
        renderer: mujoco.Renderer,
        eye_ep: np.ndarray,
        target_ep: np.ndarray,
        frame_id: int,
        name: str,
        apply_distortion: bool = True,
        is_bob_second: bool = False,
    ) -> DuckFrame:
        """Moves MicroDuck's head camera to `eye_ep` looking at `target_ep` and captures RGB + 8x8 ToF + IMU."""
        eye_mj = EP_TO_MJ @ np.asarray(eye_ep, dtype=np.float64)
        target_mj = EP_TO_MJ @ np.asarray(target_ep, dtype=np.float64)
        quat_wxyz, R_ep = _look_at_quat_mj(eye_mj, target_mj)

        # Named mocap pose update (strict mujoco-python guideline: no raw int lookup)
        mocap_id = self.model.body("duck_head").mocapid[0]
        self.data.mocap_pos[mocap_id] = eye_mj
        self.data.mocap_quat[mocap_id] = quat_wxyz
        mujoco.mj_forward(self.model, self.data)

        # 1. Render RGB
        renderer.disable_depth_rendering()
        renderer.update_scene(self.data, camera="duck_cam")
        rgb = renderer.render()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if apply_distortion:
            bgr = _apply_radial_distortion(bgr, self.intrinsics)

        # 2. Render true metric Depth & downsample to simulated VL53L5CX 8x8 ToF matrix
        renderer.enable_depth_rendering()
        renderer.update_scene(self.data, camera="duck_cam")
        depth_m = renderer.render()
        renderer.disable_depth_rendering()

        # Center 60% FoV approximates VL53L5CX 45-deg FoV aligned with camera optical axis
        h, w = depth_m.shape
        crop = depth_m[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8)]
        tof_8x8 = cv2.resize(crop.astype(np.float32), (8, 8), interpolation=cv2.INTER_AREA).astype(np.float64)

        center_ep = np.asarray(eye_ep, dtype=np.float64)
        t_ep = -R_ep @ center_ep
        # Gravity vector in camera frame (world gravity is [0, -1, 0] in +Y up)
        imu_gravity = R_ep @ np.array([0.0, -1.0, 0.0], dtype=np.float64)

        return DuckFrame(
            frame_id=frame_id,
            name=name,
            image_bgr=bgr,
            tof_8x8_m=tof_8x8,
            imu_gravity=imu_gravity,
            gt_R_ep=R_ep,
            gt_t_ep=t_ep,
            gt_center_ep=center_ep,
            intrinsics=self.intrinsics,
            is_bob_pair_second=is_bob_second,
        )

    def capture_duck_orbit(
        self,
        num_stops: int = 12,
        radius_m: float = 0.215,
        bob_baseline_m: float = 0.028,
        apply_distortion: bool = True,
    ) -> List[DuckFrame]:
        """
        Mode 1 Capture Policy: 360-degree dual-elevation Stop-Bob-Snap orbit
        safely inside the DuckPad geofence. At each orbital stop, MicroDuck pauses
        and executes an Owl-style lateral head-bob (2.8 cm pure-horizontal baseline)
        giving exact sub-millimeter stereo disparity right inside SGBM's sweet spot.
        """
        frames: List[DuckFrame] = []
        target = np.array([0.0, 0.045, 0.0], dtype=np.float64)
        rx = min(radius_m, 0.215)
        rz = min(radius_m * 0.76, 0.155)

        with mujoco.Renderer(self.model, height=self.height, width=self.width) as renderer:
            fid = 0
            for i in range(num_stops):
                theta = 2.0 * math.pi * (i / num_stops)
                y_height = 0.175 if (i % 2 == 0) else 0.225
                base_eye = np.array([rx * math.cos(theta), y_height, rz * math.sin(theta)], dtype=np.float64)

                # Local right vector perpendicular to view ray in XZ plane for pure horizontal bob
                fwd_xz = target - base_eye
                fwd_xz[1] = 0.0
                fwd_xz /= np.linalg.norm(fwd_xz) + 1e-12
                right_xz = np.array([-fwd_xz[2], 0.0, fwd_xz[0]], dtype=np.float64)

                eye_a = base_eye - 0.5 * bob_baseline_m * right_xz
                eye_b = base_eye + 0.5 * bob_baseline_m * right_xz

                frames.append(
                    self.render_pose(
                        renderer, eye_a, target, frame_id=fid,
                        name=f"orbit_{i:02d}_a.jpg", apply_distortion=apply_distortion, is_bob_second=False,
                    )
                )
                fid += 1
                frames.append(
                    self.render_pose(
                        renderer, eye_b, target, frame_id=fid,
                        name=f"orbit_{i:02d}_b.jpg", apply_distortion=apply_distortion, is_bob_second=True,
                    )
                )
                fid += 1
        return frames

    def capture_patrol_sweep(
        self,
        bob_baseline_m: float = 0.028,
        apply_distortion: bool = True,
    ) -> List[DuckFrame]:
        """
        Modes 3 & 5 Capture Policy: Mac-Lock Idle Patrol around the DuckPad perimeter.
        8 Stop-Bob-Snap stations (16 stereo keyframes) covering every desk object from multiple angles.
        """
        waypoints = [
            (( 0.00, 0.22,  0.155), ( 0.00, 0.02, -0.02)),
            (( 0.18, 0.22,  0.120), ( 0.02, 0.02,  0.00)),
            (( 0.21, 0.22,  0.000), (-0.02, 0.02,  0.00)),
            (( 0.18, 0.22, -0.120), ( 0.02, 0.02,  0.01)),
            (( 0.00, 0.22, -0.155), ( 0.00, 0.02,  0.02)),
            ((-0.18, 0.22, -0.120), (-0.02, 0.02,  0.01)),
            ((-0.21, 0.22,  0.000), ( 0.02, 0.02,  0.00)),
            ((-0.18, 0.22,  0.120), (-0.02, 0.02,  0.00)),
        ]
        frames: List[DuckFrame] = []
        with mujoco.Renderer(self.model, height=self.height, width=self.width) as renderer:
            fid = 0
            for i, (eye_t, tgt_t) in enumerate(waypoints):
                base_eye = np.array(eye_t, dtype=np.float64)
                tgt = np.array(tgt_t, dtype=np.float64)
                fwd_xz = tgt - base_eye
                fwd_xz[1] = 0.0
                fwd_xz /= np.linalg.norm(fwd_xz) + 1e-12
                right_xz = np.array([-fwd_xz[2], 0.0, fwd_xz[0]], dtype=np.float64)

                frames.append(
                    self.render_pose(
                        renderer, base_eye - 0.5 * bob_baseline_m * right_xz, tgt,
                        frame_id=fid, name=f"patrol_{i:02d}_a.jpg", apply_distortion=apply_distortion, is_bob_second=False,
                    )
                )
                fid += 1
                frames.append(
                    self.render_pose(
                        renderer, base_eye + 0.5 * bob_baseline_m * right_xz, tgt,
                        frame_id=fid, name=f"patrol_{i:02d}_b.jpg", apply_distortion=apply_distortion, is_bob_second=True,
                    )
                )
                fid += 1
        return frames

    def capture_random_drop_poses(
        self, num_drops: int = 8, seed: int = 2026, apply_distortion: bool = True
    ) -> List[DuckFrame]:
        """Generates random MicroDuck drop poses inside the DuckPad for Mode 2 Visual GPS verification."""
        rng = np.random.default_rng(seed)
        frames: List[DuckFrame] = []
        with mujoco.Renderer(self.model, height=self.height, width=self.width) as renderer:
            for i in range(num_drops):
                ang = float(rng.uniform(0, 2 * math.pi))
                rad_x = float(rng.uniform(0.14, 0.225))
                rad_z = float(rng.uniform(0.11, 0.160))
                eye = np.array([
                    rad_x * math.cos(ang),
                    float(rng.uniform(0.165, 0.235)),
                    rad_z * math.sin(ang),
                ], dtype=np.float64)
                tgt = np.array([
                    float(rng.uniform(-0.04, 0.04)),
                    float(rng.uniform(0.01, 0.04)),
                    float(rng.uniform(-0.04, 0.04)),
                ], dtype=np.float64)
                frames.append(
                    self.render_pose(
                        renderer,
                        eye,
                        tgt,
                        frame_id=i,
                        name=f"drop_{i:02d}.jpg",
                        apply_distortion=apply_distortion,
                    )
                )
        return frames
