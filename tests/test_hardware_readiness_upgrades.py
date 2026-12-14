"""
tests/test_hardware_readiness_upgrades.py

Deterministic verification tests for the DuckMap 3D real-hardware upgrades:
  1. EXIF orientation transpose, per-board camera rotation (0/90/180/270), and smart downscale.
  2. Exact 1:1 millimeter printable DuckPad PDF export (9-page tiled A4 + 600x440 mm poster).
  3. Concave / handle-preserving 3D Voxel watertight mesher (`is_watertight`, `flat_bottom_y_mm == 0`, handle hole).
  4. DuckPad multi-view camera calibration (`calibrate_camera_from_duckpad_images`) & JSON profile round-trip.
  5. Live FastAPI endpoints (`/duckpad.pdf`, `/gps/localize`, `/calibrate`, v0.24.2 `robot_do` payload).
  6. 100% air-gapped offline verification (zero `unpkg.com` / CDN URLs in `web/index.html`).
"""

from __future__ import annotations

import io
import math
import re
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from duckmap.duckpad import generate_duckpad_pdf
from duckmap.geometry.calibration import (
    CameraIntrinsics,
    calibrate_camera_from_duckpad_images,
    load_camera_profile,
    load_oriented_image_bgr,
    save_camera_profile,
    scale_intrinsics,
)
from duckmap.scanner import build_voxel_watertight_mesh
from duckmap.server import app
from duckmap.sim_world import MuJoCoDuckDeskSim
from duckmap.spatial_sentinel import query_spatial_memory

ROOT = Path(__file__).resolve().parent.parent


def test_exif_transpose_camera_rotation_and_downscale(tmp_path: Path) -> None:
    # Create a 2000x1000 wide image with EXIF Orientation=6 (90 deg CW -> should transpose to 1000x2000 portrait)
    raw_img = Image.new("RGB", (2000, 1000), color=(40, 120, 200))
    exif = raw_img.getexif()
    exif[0x0112] = 6  # Rotate 90 CW
    p = tmp_path / "portrait_exif.jpg"
    raw_img.save(p, format="JPEG", exif=exif.tobytes())

    bgr, scale = load_oriented_image_bgr(p, camera_rotation_deg=0, max_edge=1000)
    assert bgr.shape[0] == 1000 and bgr.shape[1] == 500
    assert math.isclose(scale, 0.5, rel_tol=1e-3)

    # Per-board MicroDuck camera rotation (90 deg CW flips 500x1000 -> 1000x500)
    bgr_rot, _ = load_oriented_image_bgr(p, camera_rotation_deg=90, max_edge=1000)
    assert bgr_rot.shape[0] == 500 and bgr_rot.shape[1] == 1000

    # Proportional intrinsic scaling
    intr = CameraIntrinsics(width=2000, height=1000, fx=1800.0, fy=1800.0, cx=1000.0, cy=500.0)
    scaled = scale_intrinsics(intr, 1000, 500)
    assert scaled.fx == 900.0 and scaled.cx == 500.0 and scaled.cy == 250.0


def test_exact_1to1_printable_duckpad_pdf_poster_and_tiled_a4(tmp_path: Path) -> None:
    poster_pdf = tmp_path / "duckpad_poster.pdf"
    generate_duckpad_pdf(poster_pdf, layout="poster", dpi=72)
    raw_poster = poster_pdf.read_bytes()
    assert raw_poster.startswith(b"%PDF-")
    # 600 mm = 1700.79 pt, 440 mm = 1247.24 pt (within +-2 pt rounding at 72 DPI)
    m = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]", raw_poster)
    assert m is not None
    w_mm = float(m.group(1)) * 25.4 / 72.0
    h_mm = float(m.group(2)) * 25.4 / 72.0
    assert abs(w_mm - 600.0) < 1.5
    assert abs(h_mm - 440.0) < 1.5

    tiled_pdf = tmp_path / "duckpad_tiled_a4.pdf"
    generate_duckpad_pdf(tiled_pdf, layout="tiled_a4", dpi=72)
    raw_tiled = tiled_pdf.read_bytes()
    assert raw_tiled.startswith(b"%PDF-")
    boxes = re.findall(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]", raw_tiled)
    assert len(boxes) == 9  # 3x3 landscape A4 tiles
    a4_w_mm = float(boxes[0][0]) * 25.4 / 72.0
    a4_h_mm = float(boxes[0][1]) * 25.4 / 72.0
    assert abs(a4_w_mm - 297.0) < 1.5
    assert abs(a4_h_mm - 210.0) < 1.5


def test_concave_voxel_mesher_preserves_mug_handle_and_watertight_flat_base() -> None:
    rng = np.random.default_rng(19)
    pts = []
    # Cylinder body (r=32mm, h=85mm)
    for _ in range(2800):
        th = rng.uniform(0.0, 2.0 * math.pi)
        y = rng.uniform(0.005, 0.085)
        pts.append([0.032 * math.cos(th), y, 0.032 * math.sin(th)])
    # Distinct mug handle loop on +X side
    for _ in range(1000):
        phi = rng.uniform(-math.pi / 2.0, math.pi / 2.0)
        pts.append([
            0.034 + 0.025 * math.cos(phi),
            0.045 + 0.025 * math.sin(phi),
            rng.uniform(-0.004, 0.004),
        ])
    xyz = np.array(pts, dtype=np.float64)
    rgb = np.full((len(xyz), 3), [190, 140, 90], dtype=np.uint8)

    mesh, _, _, stats = build_voxel_watertight_mesh(xyz, rgb, voxel_size_m=0.0035)
    assert stats["mesher"] == "voxel_concave"
    assert stats["is_watertight"] is True
    assert stats["is_volume"] is True
    assert stats["flat_bottom_y_mm"] == 0.0
    # Topological genus >= 1 (euler_number <= 0) confirms handle hole was NOT shrink-wrapped!
    assert stats["euler_number"] <= 0
    assert mesh.is_watertight


def test_duckpad_camera_calibration_and_live_gps_endpoints(tmp_path: Path) -> None:
    assets_dir = tmp_path / "assets"
    sim = MuJoCoDuckDeskSim(assets_dir, scenario="orbit_scan", width=640, height=480)
    frames = sim.capture_duck_orbit(num_stops=6, apply_distortion=True)

    saved_paths = []
    for f in frames[:8]:
        p = tmp_path / f.name
        cv2.imwrite(str(p), f.image_bgr)
        saved_paths.append(p)

    profile_path = tmp_path / "camera_profile.json"
    cal = calibrate_camera_from_duckpad_images(
        saved_paths, camera_rotation_deg=0, max_edge=640, profile_out=profile_path
    )
    assert cal["num_views_used"] >= 4
    assert cal["reproj_rmse_px"] < 2.5
    loaded = load_camera_profile(profile_path)
    assert loaded is not None
    assert loaded.focal_source == "duckpad_calibrated"

    # Test FastAPI endpoints end-to-end
    client = TestClient(app)

    r_pdf = client.get("/api/duckmap/duckpad.pdf?layout=tiled_a4")
    assert r_pdf.status_code == 200
    assert r_pdf.headers["content-type"] == "application/pdf"
    assert r_pdf.content.startswith(b"%PDF-")

    # Live single-frame Duck GPS endpoint on a real rendered DuckPad frame
    img_bytes = saved_paths[0].read_bytes()
    r_gps = client.post(
        "/api/duckmap/gps/localize",
        files={"file": ("frame0.png", io.BytesIO(img_bytes), "image/png")},
        data={"camera_rotation_deg": "0"},
    )
    assert r_gps.status_code == 200
    gps_data = r_gps.json()
    assert gps_data["success"] is True
    assert gps_data["num_aruco_markers"] >= 1
    assert "geofence_safe" in gps_data
    assert "dock_distance_cm" in gps_data


def test_spatial_memory_emits_v0242_robot_do_payload() -> None:
    mock_objs = [
        {
            "label": "brass_keys",
            "description": "Brass keychain fob",
            "centroid_m": [0.11, 0.015, 0.04],
            "size_mm": [45.0, 18.0, 32.0],
            "dock_look_at_deg": {"yaw": 28.5, "pitch": -36.0},
        }
    ]
    res = query_spatial_memory(mock_objs, "Where are my keys?")
    assert res["found"] is True
    rdo = res["robot_do"]
    assert rdo["op"] == "robot.do"
    assert rdo["skill"] == "ground_pick"
    assert len(rdo["command"]["twist"]) == 3
    assert -0.30 <= rdo["command"]["twist"][0] <= 0.45
    assert -1.20 <= rdo["command"]["twist"][2] <= 1.20


def test_web_studio_is_100_percent_airgapped_offline() -> None:
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "unpkg.com" not in html
    assert "cdn.jsdelivr.net" not in html
    assert "./vendor/three/three.module.js" in html
    assert (ROOT / "web" / "vendor" / "three" / "three.module.js").exists()
    assert (ROOT / "web" / "vendor" / "three" / "addons" / "controls" / "OrbitControls.js").exists()
    assert (ROOT / "web" / "vendor" / "three" / "addons" / "loaders" / "GLTFLoader.js").exists()
    assert (ROOT / "web" / "vendor" / "three" / "addons" / "loaders" / "STLLoader.js").exists()
