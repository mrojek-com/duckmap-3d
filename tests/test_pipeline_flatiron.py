"""Outside Judge Tests T05, T06, T07, T08: End-to-End Synthetic & Real NYC Flatiron Benchmarks."""

import glob
import json
from pathlib import Path
import cv2
import numpy as np
from fastapi.testclient import TestClient

from epipolar_world.synthetic_flatiron import generate_synthetic_flatiron_dataset
from epipolar_world.pipeline import EpipolarWorldPipeline
from epipolar_world.alignment import evaluate_reconstruction_against_gt
from epipolar_world.rectification import epipolar_rectify_pair
from epipolar_world.server import app

ROOT = Path(__file__).resolve().parent.parent


def test_t05_t06_synthetic_flatiron_end_to_end():
    """T05 & T06: 10-view distorted synthetic 25-deg Flatiron -> full SfM + BA + Dense + Facades."""
    ds_dir = ROOT / "datasets" / "flatiron_synthetic"
    out_dir = ROOT / "outputs" / "flatiron_synthetic"

    gt = generate_synthetic_flatiron_dataset(
        str(ds_dir), num_views=10, width=800, height=600, k1=-0.18, k2=0.05
    )
    img_paths = sorted(glob.glob(str(ds_dir / "view_*.jpg")))
    assert len(img_paths) == 10

    # Run full pipeline WITHOUT passing ground-truth poses!
    pipeline = EpipolarWorldPipeline()
    scene = pipeline.reconstruct(
        image_paths=img_paths,
        output_dir=str(out_dir),
        scene_id="flatiron_synthetic",
        scene_name="Flatiron Building (Synthetic 25° Ground-Truth Benchmark)",
        max_image_dim=800,
    )

    m = scene.metrics
    print(f"\n[T05 SYNTHETIC FLATIRON] reg={m.num_registered}/{m.num_images}, sparse={m.num_sparse_points}, "
          f"dense={m.num_dense_points}, reproj={m.mean_reproj_error_px:.3f}px, "
          f"sampson={m.mean_sampson_error_px:.3f}px, wedge={m.wedge_dihedral_deg}")

    assert m.num_registered >= 8, f"Only registered {m.num_registered}/10 views"
    assert m.num_sparse_points >= 200, f"Too few sparse points: {m.num_sparse_points}"
    assert m.mean_reproj_error_px < 1.5, f"Reprojection RMSE too high: {m.mean_reproj_error_px:.3f}px"
    assert m.mean_sampson_error_px < 1.5, f"Sampson error too high: {m.mean_sampson_error_px:.3f}px"
    assert m.num_dense_points >= 1500, f"Too few dense stereo points: {m.num_dense_points}"

    # Ground-truth Sim(3) camera pose evaluation
    gt_poses = {
        c["name"]: (np.array(c["R"], dtype=np.float64), np.array(c["t"], dtype=np.float64))
        for c in gt["cameras"]
    }
    est_poses = {c.name: c for c in scene.cameras if c.registered}
    eval_res = evaluate_reconstruction_against_gt(est_poses, gt_poses)
    print(f"[T05 GT EVAL] matched={eval_res['num_matched']}, rot_err={eval_res['mean_rot_err_deg']:.3f}deg, "
          f"rel_pos_err={eval_res['rel_pos_err_pct']:.2f}%")
    assert eval_res["num_matched"] >= 8
    assert eval_res["mean_rot_err_deg"] <= 0.5, f"Mean rotation error {eval_res['mean_rot_err_deg']:.3f} deg > 0.5 deg"
    assert eval_res["rel_pos_err_pct"] < 2.0, f"Relative position error {eval_res['rel_pos_err_pct']:.2f}% >= 2%"

    # Flatiron 25° acute wedge dihedral angle recovery (tightened per Endgegner Round 2)
    assert m.wedge_dihedral_deg is not None, "Failed to fit 2 architectural facade planes!"
    assert abs(m.wedge_dihedral_deg - 25.0) <= 1.5, f"Recovered wedge angle {m.wedge_dihedral_deg:.2f} deg far from 25°"

    # Verify Global BA actually converged (did not stall at max_nfev)
    syn_data = json.loads((out_dir / "world_scene.json").read_text(encoding="utf-8"))
    ba_st = syn_data.get("ba_stats", {})
    assert ba_st.get("success") is True, f"Global BA failed to converge: {ba_st}"

    # T06: Verify epipolar stereo rectification scanline alignment on first two registered cameras
    c0, c1 = scene.cameras[0], scene.cameras[1]
    im0 = cv2.imread(str(out_dir / "undistorted" / c0.name))
    im1 = cv2.imread(str(out_dir / "undistorted" / c1.name))
    if im0 is not None and im1 is not None:
        rect = epipolar_rectify_pair(im0, im1, c0, c1)
        assert rect["rect1"].shape == rect["rect2"].shape
        # Project a few sparse 3D points through H1 and H2 to verify horizontal epipolar scanline alignment
        pts3d = np.array([t.xyz for t in scene.sparse_points[:50]], dtype=np.float64)
        p0_cam = (c0.R @ pts3d.T).T + c0.t
        p1_cam = (c1.R @ pts3d.T).T + c1.t
        valid = (p0_cam[:, 2] > 0.1) & (p1_cam[:, 2] > 0.1)
        if valid.sum() >= 10:
            r0 = (rect["P1_rect"][:3, :3] @ (rect["R1_rect"] @ p0_cam[valid].T)).T
            r1 = (rect["P2_rect"][:3, :3] @ (rect["R2_rect"] @ p1_cam[valid].T)).T
            y0 = r0[:, 1] / r0[:, 2]
            y1 = r1[:, 1] / r1[:, 2]
            med_dy = float(np.median(np.abs(y0 - y1)))
            assert med_dy < 1.5, f"Rectified epipolar y-disparity {med_dy:.3f}px >= 1.5px"

    # Verify exported artifacts exist and are non-empty
    assert (out_dir / "world.ply").stat().st_size > 1000
    assert (out_dir / "world.glb").stat().st_size > 1000
    assert (out_dir / "world_scene.json").stat().st_size > 1000
    assert len(scene.planes) >= 1 and any(p.texture_file for p in scene.planes)
    for p in scene.planes:
        if p.texture_file:
            assert (out_dir / p.texture_file).exists()


def test_t07_fastapi_endpoints():
    """T07: FastAPI REST API endpoints return valid HTTP 200 payloads."""
    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_ds = client.get("/api/datasets")
    assert r_ds.status_code == 200
    ds_ids = [d["id"] for d in r_ds.json()]
    assert "flatiron_nyc" in ds_ids and "flatiron_synthetic" in ds_ids

    r_sc = client.get("/api/scenes")
    assert r_sc.status_code == 200
    assert isinstance(r_sc.json(), list)


def test_t08_real_nyc_flatiron_dataset():
    """T08: Real 12-photo Wikimedia Commons NYC Flatiron Building multi-angle reconstruction."""
    ds_dir = ROOT / "datasets" / "flatiron_nyc"
    out_dir = ROOT / "outputs" / "flatiron_nyc"
    img_paths = sorted(glob.glob(str(ds_dir / "*.jpg")))
    assert len(img_paths) >= 8, f"Expected curated real NYC Flatiron dataset, found {len(img_paths)}"

    pipeline = EpipolarWorldPipeline()
    scene = pipeline.reconstruct(
        image_paths=img_paths,
        output_dir=str(out_dir),
        scene_id="flatiron_nyc",
        scene_name="Flatiron Building — New York City (12 Real Street-Level Angles)",
        max_image_dim=1024,
    )

    m = scene.metrics
    print(f"\n[T08 REAL NYC FLATIRON] reg={m.num_registered}/{m.num_images}, sparse={m.num_sparse_points}, "
          f"dense={m.num_dense_points}, reproj={m.mean_reproj_error_px:.3f}px, "
          f"sampson={m.mean_sampson_error_px:.3f}px, wedge={m.wedge_dihedral_deg}")

    assert m.num_registered >= 5, f"Only registered {m.num_registered}/{m.num_images} real Flatiron photos"
    assert m.num_sparse_points >= 150, f"Too few sparse 3D points on real Flatiron: {m.num_sparse_points}"
    assert m.mean_reproj_error_px < 3.0, f"Real Flatiron reproj RMSE too high: {m.mean_reproj_error_px:.3f}px"
    assert m.mean_sampson_error_px < 3.0, f"Real Flatiron Sampson error too high: {m.mean_sampson_error_px:.3f}px"
    assert m.num_dense_points >= 1000, f"Too few dense stereo points on real Flatiron: {m.num_dense_points}"

    assert (out_dir / "world.ply").stat().st_size > 1000
    assert (out_dir / "world.glb").stat().st_size > 1000
    scene_json_path = out_dir / "world_scene.json"
    assert scene_json_path.stat().st_size > 1000
    data = json.loads(scene_json_path.read_text(encoding="utf-8"))
    assert len(data["epipolar_pairs"]) >= 1
    assert (out_dir / data["epipolar_pairs"][0]["viz_file"]).exists()
    # Verify undistorted intrinsics serialized for every camera (Claude P0-4)
    for cam in data["cameras"]:
        assert "intrinsics_undistorted" in cam
        ui = cam["intrinsics_undistorted"]
        assert ui["fx"] > 0 and ui["fy"] > 0 and ui["width"] > 0 and ui["height"] > 0


def test_t09_api_security_and_asset_serving():
    """T09: Verify security hardening (path traversal, upload whitelist) and live asset URLs."""
    client = TestClient(app)

    # 1. Path traversal / invalid ID rejection (P0-12)
    for bad_id in ["..%2Fweb", "bad;id", "foo bar"]:
        r = client.get(f"/api/scenes/{bad_id}")
        assert r.status_code in (400, 404), f"Expected 400/404 for {bad_id}, got {r.status_code}"

    r_ds_bad = client.post("/api/reconstruct/dataset/invalid$id")
    assert r_ds_bad.status_code == 400

    # 2. Upload traversal & extension whitelist rejection (P0-11)
    r_up_ext = client.post(
        "/api/reconstruct/upload",
        data={"scene_name": "evil_test"},
        files=[
            ("files", ("../../../web/app.js", b"alert(1)", "application/javascript")),
            ("files", ("../../evil.py", b"print(1)", "text/plain")),
        ],
    )
    assert r_up_ext.status_code == 400

    # 3. Dynamic /api/datasets counts & reconstructed flags (P1-10)
    r_ds = client.get("/api/datasets")
    assert r_ds.status_code == 200
    ds_map = {d["id"]: d for d in r_ds.json()}
    assert ds_map["flatiron_nyc"]["num_images"] == 12
    assert ds_map["flatiron_nyc"]["reconstructed"] is True
    assert ds_map["flatiron_synthetic"]["reconstructed"] is True

    # 4. Verify EVERY camera & scene asset URL referenced by frontend returns HTTP 200 (P0-6 + P1-N3)
    from urllib.parse import quote
    for sid in ["flatiron_nyc", "flatiron_synthetic"]:
        r_sc = client.get(f"/api/scenes/{sid}")
        assert r_sc.status_code == 200
        sc = r_sc.json()
        assert len(sc["cameras"]) >= 5
        for cam in sc["cameras"]:
            assert "intrinsics_undistorted" in cam
            assert "center" in cam and len(cam["center"]) == 3
            enc_u = "/".join(quote(seg, safe="") for seg in cam["undistorted_url"].split("/"))
            assert client.get(f"/outputs/{sid}/{enc_u}").status_code == 200
        for pair in sc["epipolar_pairs"]:
            enc_v = "/".join(quote(seg, safe="") for seg in pair["viz_file"].split("/"))
            assert client.get(f"/outputs/{sid}/{enc_v}").status_code == 200
        for dc in sc["distortion_comparisons"]:
            enc_d = "/".join(quote(seg, safe="") for seg in dc["viz_file"].split("/"))
            assert client.get(f"/outputs/{sid}/{enc_d}").status_code == 200
        for pl in sc["planes"]:
            if pl["texture_file"]:
                enc_t = "/".join(quote(seg, safe="") for seg in pl["texture_file"].split("/"))
                assert client.get(f"/outputs/{sid}/{enc_t}").status_code == 200
        assert client.get(f"/outputs/{sid}/world.ply").status_code == 200
        assert client.get(f"/outputs/{sid}/world.glb").status_code == 200
