"""
Verification Suite for DuckMap 3D (Unit Tests + Phase 0 End-to-End Gates).

Zero mocks: exercises real DuckPad ArUco geometry, real voxel clustering, word-boundary
Spatial Memory queries, real MuJoCo 4.1 rendering, shared locked-K SfM/BA/Stereo (`sfm_core`),
sim-to-real GT-free photo ingestion (`run_real_duck_scan`), watertight flat-bottom STL meshing,
real PnP Visual GPS, and real 3D Diff-World Sentinel.
"""

import os
from pathlib import Path
import numpy as np
import trimesh
from fastapi.testclient import TestClient

from duckmap.duckpad import (
    GEOFENCE_HALF_X_M,
    GEOFENCE_HALF_Z_M,
    MARKER_SIZES_M,
    _get_aruco_detector,
    get_marker_corners_3d_yup,
    is_inside_geofence,
)
from duckmap.scanner import run_duck_orbit_scan, run_real_duck_scan
from duckmap.sim_world import MuJoCoDuckDeskSim
from duckmap.spatial_sentinel import (
    extract_voxel_clusters,
    query_spatial_memory,
    run_patrol_gps_memory_and_diff,
)
from duckmap.server import app

ROOT = Path(__file__).resolve().parent.parent
DUCK_OUT = ROOT / "outputs" / "duckmap"


def test_duckpad_geofence_and_aruco_metric_corners():
    """Unit test: DuckPad cliff geofence margins and exact 3D ArUco corner geometry on Y=0."""
    safe_center, clr_center = is_inside_geofence(0.0, 0.0)
    assert safe_center is True
    assert abs(clr_center - min(GEOFENCE_HALF_X_M, GEOFENCE_HALF_Z_M)) < 1e-6

    safe_edge, clr_edge = is_inside_geofence(GEOFENCE_HALF_X_M + 0.01, 0.0)
    assert safe_edge is False
    assert clr_edge < 0.0

    for mid, expected_size in MARKER_SIZES_M.items():
        corners = get_marker_corners_3d_yup(mid)
        assert corners.shape == (4, 3)
        assert np.allclose(corners[:, 1], 0.0)  # Strictly flush on Y = 0 mat plane
        side_top = float(np.linalg.norm(corners[1] - corners[0]))
        side_right = float(np.linalg.norm(corners[2] - corners[1]))
        assert abs(side_top - expected_size) < 1e-6
        assert abs(side_right - expected_size) < 1e-6


def test_spatial_memory_word_boundary_matching():
    """Unit test: Natural-language memory query avoids false substring collisions."""
    mock_objs = [
        {
            "label": "brass_keys",
            "description": "Brass Key Fob & Keys",
            "centroid_m": [0.08, 0.02, 0.085],
            "size_mm": [45.0, 32.0, 42.0],
            "dock_look_at_deg": {"yaw": 18.4, "pitch": -34.0},
        },
        {
            "label": "hero_part",
            "description": "3D-Printable Mechanical Tower (center DuckPad)",
            "centroid_m": [0.0, 0.045, 0.0],
            "size_mm": [72.0, 92.0, 72.0],
            "dock_look_at_deg": {"yaw": 0.0, "pitch": -41.0},
        },
    ]

    hit_keys = query_spatial_memory(mock_objs, "Where are my keys?")
    assert hit_keys["found"] is True
    assert hit_keys["best_match"]["label"] == "brass_keys"

    # Must NOT falsely trigger 'key' inside 'keyboard' or 'part' inside 'apartment'
    assert query_spatial_memory(mock_objs, "Where is my keyboard?")["found"] is False
    assert query_spatial_memory(mock_objs, "Check the apartment")["found"] is False


def test_extract_voxel_clusters_separates_objects_and_rejects_noise():
    """Unit test: Density-gated voxel clustering separates 2 desk objects and drops sparse speckle."""
    rng = np.random.default_rng(77)
    # Cluster A: yellow keys at (+0.09, 0.02, +0.07)
    pts_a = rng.uniform([-0.02, 0.005, -0.02], [0.02, 0.032, 0.02], size=(900, 3)) + np.array([0.09, 0.0, 0.07])
    rgb_a = np.tile(np.array([[235, 195, 30]], dtype=np.uint8), (len(pts_a), 1))
    # Cluster B: terracotta mug at (-0.12, 0.04, -0.05)
    pts_b = rng.uniform([-0.03, 0.005, -0.03], [0.03, 0.075, 0.03], size=(1200, 3)) + np.array([-0.12, 0.0, -0.05])
    rgb_b = np.tile(np.array([[210, 85, 55]], dtype=np.uint8), (len(pts_b), 1))
    # Sparse stereo noise scattered across the mat
    noise_pts = rng.uniform([-0.22, 0.01, -0.15], [0.22, 0.10, 0.15], size=(120, 3))
    noise_rgb = np.full((len(noise_pts), 3), 120, dtype=np.uint8)

    clusters = extract_voxel_clusters(
        np.vstack([pts_a, pts_b, noise_pts]),
        np.vstack([rgb_a, rgb_b, noise_rgb]),
        voxel_m=0.012,
        min_pts_per_voxel=8,
        min_voxels=8,
        min_cluster_pts=40,
    )
    labels = {c["label"] for c in clusters}
    assert labels == {"brass_keys", "coffee_mug"}


def test_duckmap_mode1_orbit_watertight_stl():
    """Phase 0 Gate 1: Mode 1 Duck-Orbit produces a metric watertight flat-bottom STL & GLB."""
    res = run_duck_orbit_scan(DUCK_OUT / "orbit_scan", num_stops=12, apply_distortion=True)

    assert res["sovereign_local_only"] is True
    assert res["geofence_violations"] == 0
    assert res["num_registered"] == res["num_frames"] == 24
    assert res["ba_converged"] is True
    assert res["reproj_rmse_px"] < 1.2
    assert res["alignment"]["mean_camera_pos_err_mm"] < 6.0

    m = res["mesh"]
    assert m["is_watertight"] is True
    assert m["is_volume"] is True
    assert abs(m["flat_bottom_y_mm"]) < 0.1
    assert abs(m["extents_mm"][1] - 92.0) < 4.0  # Height accuracy within 4mm of 92mm GT

    stl_path = DUCK_OUT / "orbit_scan" / "duck_scan.stl"
    glb_path = DUCK_OUT / "orbit_scan" / "duck_scan.glb"
    assert stl_path.stat().st_size > 10_000
    assert glb_path.stat().st_size > 10_000

    reloaded = trimesh.load(str(stl_path))
    assert reloaded.is_watertight is True


def test_sim_to_real_gt_free_duck_scan(tmp_path):
    """Sim-to-Real Gate: `run_real_duck_scan` reconstructs watertight STL from raw files with ZERO GT/ToF."""
    raw_frames = sorted((DUCK_OUT / "orbit_scan" / "frames").glob("*.jpg"))
    assert len(raw_frames) >= 12
    # Use the calibrated Pi Cam 3 intrinsics (no GT pose, no ToF passed at all!)
    sim = MuJoCoDuckDeskSim(DUCK_OUT / "assets", scenario="orbit_scan", width=800, height=600)
    res = run_real_duck_scan(
        raw_frames[:12],
        output_dir=tmp_path / "real_scan",
        intrinsics=sim.intrinsics,
        bob_pairs_only=True,
    )
    assert res["num_registered"] >= 10
    assert res["reproj_rmse_px"] < 1.5
    assert res["mesh"]["is_watertight"] is True
    assert abs(res["mesh"]["flat_bottom_y_mm"]) < 0.1
    assert (tmp_path / "real_scan" / "duck_scan.stl").stat().st_size > 5_000


def test_duckmap_modes_2_3_5_gps_memory_and_diff():
    """Phase 0 Gates 2 & 3: <5mm Duck GPS (<80ms), Spatial Memory query, and 0-FP 3D Diff-World."""
    res = run_patrol_gps_memory_and_diff(DUCK_OUT)

    assert res["sovereign_local_only"] is True

    # Mode 2: Duck GPS
    gps = res["visual_gps"]
    assert gps["num_localized"] == gps["num_drops"] == 8
    assert gps["mean_pos_err_mm"] < 5.0, f"Mean Duck GPS error {gps['mean_pos_err_mm']} mm >= 5 mm"
    max_latency_ms = 200.0 if os.environ.get("CI") else 80.0
    assert gps["mean_latency_ms"] < max_latency_ms, (
        f"Duck GPS latency {gps['mean_latency_ms']} ms >= {max_latency_ms} ms"
    )
    assert gps["geofence_violations"] == 0

    # Mode 3: Spatial Memory & Frozen-Gauge Sentinel Localization
    assert res["spatial_memory"]["mean_sentinel_loc_err_mm"] < 5.0
    objs = res["spatial_memory"]["objects"]
    labels = {o["label"] for o in objs}
    assert {"coffee_mug", "hero_part", "brass_keys", "parcel_box"}.issubset(labels)
    q_keys = query_spatial_memory(objs, "Where are my keys?")
    assert q_keys["found"] is True
    assert q_keys["best_match"]["label"] == "brass_keys"

    # Mode 5: 3D Diff-World Sentinel (exact MOVED/ADDED/REMOVED + 0 static false positives!)
    diff = res["diff_world"]
    assert diff["num_events"] == 3
    ev_pairs = {(e["event_type"], e["label"]) for e in diff["events"]}
    assert ("MOVED", "brass_keys") in ev_pairs
    assert ("ADDED", "parcel_box") in ev_pairs
    assert ("REMOVED", "earbuds_case") in ev_pairs
    assert "coffee_mug" in diff["unchanged_static_objects"]
    assert "hero_part" in diff["unchanged_static_objects"]


def test_duckmap_api_endpoints():
    """Verify FastAPI /api/duckmap/* endpoints, clean-room asset metadata, and static exports."""
    client = TestClient(app)
    r_st = client.get("/api/duckmap/status")
    assert r_st.status_code == 200
    body = r_st.json()
    assert body["sovereign_local_only"] is True
    assert body["orbit_ready"] is True
    assert body["patrol_ready"] is True
    assert "assets" in body
    assert "cad_glb_available" in body["assets"]
    assert "raw_stl_available" in body["assets"]

    r_q = client.get("/api/duckmap/memory/query", params={"q": "Where are my keys?"})
    assert r_q.status_code == 200
    assert r_q.json()["found"] is True

    r_miss = client.get("/api/duckmap/memory/query", params={"q": "keyboard"})
    assert r_miss.status_code == 200
    assert r_miss.json()["found"] is False

    assert client.get("/duckmap.html").status_code == 200
    assert client.get("/outputs/duckmap/orbit_scan/duck_scan.stl").status_code == 200
    assert client.get("/outputs/duckmap/orbit_scan/duck_scan.glb").status_code == 200
    assert client.get("/outputs/duckmap/assets/duckpad_mat.png").status_code == 200


def test_aruco_detector_singleton_cached():
    """Verify ArUco detector is cached across calls (no per-frame reallocation)."""
    d1 = _get_aruco_detector()
    d2 = _get_aruco_detector()
    assert d1 is d2


def test_duckmap_real_photo_upload_endpoint_validation():
    """Verify POST /api/duckmap/scan/real rejects invalid counts, bad extensions, and corrupt images."""
    client = TestClient(app)

    # Fewer than 4 images -> HTTP 400
    r_few = client.post(
        "/api/duckmap/scan/real",
        files=[("files", ("a.jpg", b"not-an-image", "image/jpeg"))],
    )
    assert r_few.status_code == 400

    # Unsupported extension -> HTTP 400
    r_ext = client.post(
        "/api/duckmap/scan/real",
        files=[("files", (f"f{i}.txt", b"hello", "text/plain")) for i in range(4)],
    )
    assert r_ext.status_code == 400

    # Corrupt JPEG payload -> HTTP 400
    r_corrupt = client.post(
        "/api/duckmap/scan/real",
        files=[("files", (f"f{i}.jpg", b"not-a-valid-jpeg", "image/jpeg")) for i in range(4)],
    )
    assert r_corrupt.status_code == 400

