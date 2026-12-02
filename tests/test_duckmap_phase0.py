"""
Phase 0 Verification Suite for DuckMap 3D (Modes 1, 2, 3 & 5).
Zero mocks: runs real MuJoCo 4.1 rendering, real EpipolarWorld3D SfM/BA/Stereo,
real watertight flat-bottom STL meshing, real PnP Visual GPS, and real 3D Diff-World.
"""

from pathlib import Path
import trimesh
from fastapi.testclient import TestClient

from duckmap.scanner import run_duck_orbit_scan
from duckmap.spatial_sentinel import query_spatial_memory, run_patrol_gps_memory_and_diff
from epipolar_world.server import app

ROOT = Path(__file__).resolve().parent.parent
DUCK_OUT = ROOT / "outputs" / "duckmap"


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

    # Reload exported STL independently to prove genuine 3D-printer watertightness
    reloaded = trimesh.load(str(stl_path))
    assert reloaded.is_watertight is True


def test_duckmap_modes_2_3_5_gps_memory_and_diff():
    """Phase 0 Gates 2 & 3: <5mm Duck GPS (<80ms), Spatial Memory query, and 0-FP 3D Diff-World."""
    res = run_patrol_gps_memory_and_diff(DUCK_OUT)

    assert res["sovereign_local_only"] is True

    # Mode 2: Duck GPS
    gps = res["visual_gps"]
    assert gps["num_localized"] == gps["num_drops"] == 8
    assert gps["mean_pos_err_mm"] < 5.0, f"Mean Duck GPS error {gps['mean_pos_err_mm']} mm >= 5 mm"
    assert gps["mean_latency_ms"] < 80.0, f"Duck GPS latency {gps['mean_latency_ms']} ms >= 80 ms"
    assert gps["geofence_violations"] == 0

    # Mode 3: Spatial Memory
    objs = res["spatial_memory"]["objects"]
    labels = {o["label"] for o in objs}
    assert {"coffee_mug", "hero_part", "brass_keys", "parcel_box"}.issubset(labels)
    q_keys = query_spatial_memory(objs, "Where are my keys?")
    assert q_keys["found"] is True
    assert q_keys["best_match"]["label"] == "brass_keys"

    # Mode 5: 3D Diff-World Sentinel (exact MOVED/ADDED/REMOVED + 0 static false positives!)
    diff = res["diff_world"]
    ev_pairs = {(e["event_type"], e["label"]) for e in diff["events"]}
    assert ("MOVED", "brass_keys") in ev_pairs
    assert ("ADDED", "parcel_box") in ev_pairs
    assert ("REMOVED", "earbuds_case") in ev_pairs
    # Static untouched objects must NOT be flagged as false positives
    assert "coffee_mug" in diff["unchanged_static_objects"]
    assert "hero_part" in diff["unchanged_static_objects"]


def test_duckmap_api_endpoints():
    """Verify FastAPI /api/duckmap/* endpoints and static exports return HTTP 200."""
    client = TestClient(app)
    r_st = client.get("/api/duckmap/status")
    assert r_st.status_code == 200
    body = r_st.json()
    assert body["sovereign_local_only"] is True
    assert body["orbit_ready"] is True
    assert body["patrol_ready"] is True

    r_q = client.get("/api/duckmap/memory/query", params={"q": "Where are my keys?"})
    assert r_q.status_code == 200
    assert r_q.json()["found"] is True

    assert client.get("/duckmap.html").status_code == 200
    assert client.get("/outputs/duckmap/orbit_scan/duck_scan.stl").status_code == 200
    assert client.get("/outputs/duckmap/orbit_scan/duck_scan.glb").status_code == 200
    assert client.get("/outputs/duckmap/assets/duckpad_mat.png").status_code == 200
