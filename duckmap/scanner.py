"""
Mode 1: Duck-Orbit Autonomous 3D Object Scanner & Flat-Bottom Watertight Mesh Exporter.

Pipeline:
  1. Executes a dual-elevation Stop-Bob-Snap 360° orbit in MuJoCo (or ingests real desk photos).
  2. Delegates locked-K SfM + 2-pass Sparse BA + Warped-LRC Dense Stereo + ArUco metric grounding
     to `duckmap.sfm_core.run_locked_k_metric_sfm`.
  3. Segments the scanned object cleanly above the DuckPad Y=0 plane and builds a guaranteed
     watertight flat-bottom 3D mesh exported as BOTH `duck_scan.stl` (3D-printer ready)
     and `duck_scan.glb` (vertex-colored PBR mesh).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from duckmap.geometry.calibration import estimate_intrinsics_from_image
from duckmap.geometry.exporter import export_ply
from duckmap.geometry.schemas import CameraIntrinsics

from duckmap.duckpad import is_inside_geofence
from duckmap.sfm_core import run_locked_k_metric_sfm
from duckmap.sim_world import DuckFrame, MuJoCoDuckDeskSim


def build_flat_bottom_watertight_mesh(
    dense_xyz: np.ndarray,
    dense_rgb: np.ndarray,
    max_radius_m: float = 0.082,
    min_y_m: float = 0.004,
    max_y_m: float = 0.140,
    n_slices: int = 26,
    n_angles: int = 48,
) -> Tuple[trimesh.Trimesh, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Segments the scanned desk object cleanly above the DuckPad plane (Y = 0) and
    constructs a guaranteed watertight, manifold, flat-bottom 3D mesh ready for
    both 3D printing (.stl) and WebGL/Blender (.glb).
    """
    if len(dense_xyz) == 0:
        raise RuntimeError("No dense points available for meshing")

    # 0. Fit exact DuckPad mat plane residual from outer mat ring (0.095m < r < 0.24m)
    r_all = np.hypot(dense_xyz[:, 0], dense_xyz[:, 2])
    mat_ring = (r_all >= 0.095) & (r_all <= 0.24) & (np.abs(dense_xyz[:, 1]) < 0.025)
    y_mat_offset = float(np.median(dense_xyz[mat_ring, 1])) if np.sum(mat_ring) >= 50 else 0.0
    pts_leveled = dense_xyz.copy()
    pts_leveled[:, 1] -= y_mat_offset

    # 1. Spatial crop strictly inside the center scan zone cleanly above the mat
    r_xz = np.hypot(pts_leveled[:, 0], pts_leveled[:, 2])
    core_mask = (r_xz <= max_radius_m) & (pts_leveled[:, 1] >= 0.014) & (pts_leveled[:, 1] <= max_y_m)
    if np.sum(core_mask) < 80:
        core_mask = (r_xz <= max_radius_m) & (pts_leveled[:, 1] >= min_y_m) & (pts_leveled[:, 1] <= max_y_m)
    core_pts = pts_leveled[core_mask]
    if len(core_pts) < 40:
        raise RuntimeError(f"Too few object points inside center scan zone: {len(core_pts)}")

    cx_core = float(np.median(core_pts[:, 0]))
    cz_core = float(np.median(core_pts[:, 2]))
    r_core = float(np.percentile(np.hypot(core_pts[:, 0] - cx_core, core_pts[:, 2] - cz_core), 96))
    tight_r = min(max_radius_m, r_core + 0.006)

    mask = (
        (np.hypot(pts_leveled[:, 0] - cx_core, pts_leveled[:, 2] - cz_core) <= tight_r)
        & (pts_leveled[:, 1] >= 0.009)
        & (pts_leveled[:, 1] <= max_y_m)
    )
    obj_pts = pts_leveled[mask]
    obj_rgb = dense_rgb[mask]

    if len(obj_pts) < 120:
        raise RuntimeError(f"Too few segmented object points above DuckPad: {len(obj_pts)}")

    # 2. Statistical k-NN outlier removal to strip stereo speckle floaters
    tree = cKDTree(obj_pts)
    k = min(16, len(obj_pts) - 1)
    dists, _ = tree.query(obj_pts, k=k + 1)
    mean_d = np.mean(dists[:, 1:], axis=1)
    thresh = float(np.median(mean_d) + 1.8 * np.std(mean_d))
    keep = mean_d <= max(thresh, 0.008)
    obj_pts = obj_pts[keep]
    obj_rgb = obj_rgb[keep]

    # Object centroid in XZ and robust height envelope
    cx = float(np.median(obj_pts[:, 0]))
    cz = float(np.median(obj_pts[:, 2]))
    y_top = float(np.percentile(obj_pts[:, 1], 99.0))
    y_bot = 0.0  # Exact DuckPad mat plane for guaranteed flat-bottom 3D printing

    ys = np.linspace(0.002, y_top, n_slices)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_angles, endpoint=False)
    d_theta = 2.0 * math.pi / n_angles
    half_dy = max((y_top / n_slices) * 0.9, 0.005)

    rel_x = obj_pts[:, 0] - cx
    rel_z = obj_pts[:, 2] - cz
    pt_r = np.hypot(rel_x, rel_z)
    pt_ang = np.mod(np.arctan2(rel_z, rel_x), 2.0 * math.pi)

    radii_grid = np.full((n_slices, n_angles), np.nan, dtype=np.float64)
    for si, y_val in enumerate(ys):
        s_mask = np.abs(obj_pts[:, 1] - y_val) <= half_dy
        if np.sum(s_mask) < 6:
            continue
        ang_s = pt_ang[s_mask]
        r_s = pt_r[s_mask]
        for ai, th in enumerate(thetas):
            da = np.abs(np.arctan2(np.sin(ang_s - th), np.cos(ang_s - th)))
            in_bin = da <= d_theta * 0.9
            if np.sum(in_bin) >= 2:
                radii_grid[si, ai] = float(np.median(r_s[in_bin]))

    # Fill missing sectors smoothly along theta, then along height
    for si in range(n_slices):
        row = radii_grid[si]
        valid = np.isfinite(row)
        if np.any(valid) and not np.all(valid):
            idx_v = np.where(valid)[0]
            xp = np.concatenate([idx_v - n_angles, idx_v, idx_v + n_angles])
            fp = np.concatenate([row[idx_v], row[idx_v], row[idx_v]])
            radii_grid[si] = np.interp(np.arange(n_angles), xp, fp)

    for ai in range(n_angles):
        col = radii_grid[:, ai]
        valid = np.isfinite(col)
        if np.any(valid) and not np.all(valid):
            idx_v = np.where(valid)[0]
            radii_grid[:, ai] = np.interp(np.arange(n_slices), idx_v, col[idx_v])
        elif not np.any(valid):
            radii_grid[:, ai] = 0.025

    # Circular 3-tap smoothing to preserve crisp geometry while removing stereo jitter
    smooth_r = (
        0.2 * np.roll(radii_grid, -1, axis=1)
        + 0.6 * radii_grid
        + 0.2 * np.roll(radii_grid, 1, axis=1)
    )
    smooth_r = np.clip(smooth_r, 0.004, max_radius_m)

    # Exact closed manifold vertices: Ring 0 skirt at y=0.000 + Rings 1..n_slices + bottom/top caps
    all_ys = np.concatenate([[y_bot], ys])
    all_r = np.vstack([smooth_r[0:1, :], smooth_r])
    n_rings = len(all_ys)

    verts: List[List[float]] = []
    for ri in range(n_rings):
        y_v = float(all_ys[ri])
        for ai, th in enumerate(thetas):
            rv = float(all_r[ri, ai])
            verts.append([cx + rv * math.cos(th), y_v, cz + rv * math.sin(th)])

    bot_idx = len(verts)
    verts.append([cx, y_bot, cz])
    top_idx = len(verts)
    verts.append([cx, float(y_top), cz])
    verts_arr = np.array(verts, dtype=np.float64)

    faces: List[List[int]] = []
    for ri in range(n_rings - 1):
        for ai in range(n_angles):
            ai_next = (ai + 1) % n_angles
            v00 = ri * n_angles + ai
            v01 = ri * n_angles + ai_next
            v10 = (ri + 1) * n_angles + ai
            v11 = (ri + 1) * n_angles + ai_next
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])

    for ai in range(n_angles):
        ai_next = (ai + 1) % n_angles
        faces.append([bot_idx, ai, ai_next])

    top_ring_offset = (n_rings - 1) * n_angles
    for ai in range(n_angles):
        ai_next = (ai + 1) % n_angles
        faces.append([top_idx, top_ring_offset + ai_next, top_ring_offset + ai])

    faces_arr = np.array(faces, dtype=np.int64)

    # Sample clean vertex colors from nearest segmented dense RGB points
    obj_tree = cKDTree(obj_pts)
    _, nn_idx = obj_tree.query(verts_arr, k=1)
    v_rgb = obj_rgb[nn_idx]
    v_rgba = np.hstack([v_rgb, np.full((len(verts_arr), 1), 255, dtype=np.uint8)])

    mesh = trimesh.Trimesh(vertices=verts_arr, faces=faces_arr, vertex_colors=v_rgba, process=True)
    trimesh.repair.fix_normals(mesh)

    extents_mm = (mesh.bounds[1] - mesh.bounds[0]) * 1000.0
    mesh_stats = {
        "is_watertight": bool(mesh.is_watertight),
        "is_volume": bool(mesh.is_volume),
        "num_vertices": int(len(mesh.vertices)),
        "num_faces": int(len(mesh.faces)),
        "volume_cm3": float(abs(mesh.volume) * 1e6),
        "extents_mm": [round(float(x), 2) for x in extents_mm],
        "flat_bottom_y_mm": round(float(mesh.bounds[0, 1] * 1000.0), 3),
        "segmented_object_points": int(len(obj_pts)),
    }
    return mesh, obj_pts, obj_rgb, mesh_stats


def _export_orbit_result(
    sfm_res,
    frames: Sequence[DuckFrame],
    out_dir: Path,
    geofence_violations: int,
    elapsed_sec: float,
    gt_extents_mm: Optional[Tuple[float, float, float]] = None,
    url_base: str = "/outputs/duckmap/orbit_scan",
) -> Dict[str, Any]:
    """Exports flat-bottom .stl/.glb/.ply meshes and writes the UI JSON summary."""
    mesh, obj_pts, obj_rgb, mesh_stats = build_flat_bottom_watertight_mesh(
        sfm_res.dense_xyz, sfm_res.dense_rgb
    )

    mesh.export(str(out_dir / "duck_scan.stl"))
    mesh.export(str(out_dir / "duck_scan.glb"))
    export_ply(str(out_dir / "duck_scan_dense.ply"), sfm_res.dense_xyz, sfm_res.dense_rgb)

    dim_err_mm = 0.0
    gt_list = list(gt_extents_mm) if gt_extents_mm is not None else None
    if gt_extents_mm is not None:
        est = np.array(mesh_stats["extents_mm"], dtype=np.float64)
        dim_err_mm = float(np.mean(np.abs(est - np.array(gt_extents_mm, dtype=np.float64))))

    cap = min(len(sfm_res.dense_xyz), 18000)
    idx_sub = (
        np.linspace(0, len(sfm_res.dense_xyz) - 1, cap).astype(int)
        if len(sfm_res.dense_xyz) > 0
        else np.array([], dtype=int)
    )

    result = {
        "mode": "duck_orbit_3d_scanner",
        "sovereign_local_only": True,
        "elapsed_sec": round(elapsed_sec, 2),
        "geofence_violations": geofence_violations,
        "num_frames": len(frames),
        "num_registered": len(sfm_res.poses),
        "num_sparse_points": len(sfm_res.sparse_xyz),
        "num_dense_points": len(sfm_res.dense_xyz),
        "reproj_rmse_px": round(float(sfm_res.ba_stats.get("rmse_after_px", 0.0)), 4),
        "ba_converged": bool(sfm_res.ba_stats.get("success", False)),
        "alignment": sfm_res.align_stats,
        "mesh": {
            **mesh_stats,
            "gt_extents_mm": gt_list,
            "mean_dimension_error_mm": round(dim_err_mm, 2),
            "stl_url": f"{url_base}/duck_scan.stl",
            "glb_url": f"{url_base}/duck_scan.glb",
            "ply_url": f"{url_base}/duck_scan_dense.ply",
        },
        "duckpad_mat_url": "/outputs/duckmap/assets/duckpad_mat.png",
        "cameras": [
            {
                "id": int(cid),
                "name": sfm_res.poses[cid].name,
                "center": [round(float(x), 5) for x in sfm_res.poses[cid].center],
                "R": sfm_res.poses[cid].R.tolist(),
                "t": sfm_res.poses[cid].t.ravel().tolist(),
                "image_url": f"{url_base}/undistorted/{sfm_res.poses[cid].name}",
            }
            for cid in sorted(sfm_res.poses.keys())
        ],
        "dense_points": {
            "xyz": np.round(sfm_res.dense_xyz[idx_sub], 5).tolist() if len(idx_sub) else [],
            "rgb": sfm_res.dense_rgb[idx_sub].tolist() if len(idx_sub) else [],
        },
        "object_points": {
            "xyz": np.round(obj_pts[:8000], 5).tolist(),
            "rgb": obj_rgb[:8000].tolist(),
        },
    }

    (out_dir / "orbit_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_duck_orbit_scan(
    output_dir: str | Path,
    num_stops: int = 12,
    apply_distortion: bool = True,
) -> Dict[str, Any]:
    """
    Runs Mode 1 end-to-end in MuJoCo:
      Stop-Bob-Snap 360° Duck-Orbit -> Locked-K Epipolar SfM + BA + Dense Stereo ->
      ArUco Metric Sim(3) Alignment -> Flat-Bottom Watertight .stl & .glb Export.
    """
    t0 = time.time()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = out_dir.parent / "assets"
    frames_dir = out_dir / "frames"
    undist_dir = out_dir / "undistorted"
    frames_dir.mkdir(parents=True, exist_ok=True)

    sim = MuJoCoDuckDeskSim(assets_dir, scenario="orbit_scan", width=800, height=600)
    frames = sim.capture_duck_orbit(num_stops=num_stops, apply_distortion=apply_distortion)

    geofence_violations = 0
    for f in frames:
        if f.gt_center_ep is not None:
            safe, _ = is_inside_geofence(float(f.gt_center_ep[0]), float(f.gt_center_ep[2]))
            if not safe:
                geofence_violations += 1
        cv2.imwrite(str(frames_dir / f.name), f.image_bgr)

    sfm_res = run_locked_k_metric_sfm(
        frames, undist_dir=undist_dir, run_dense=True, bob_pairs_only=True
    )
    return _export_orbit_result(
        sfm_res=sfm_res,
        frames=frames,
        out_dir=out_dir,
        geofence_violations=geofence_violations,
        elapsed_sec=float(time.time() - t0),
        gt_extents_mm=(68.0, 92.0, 68.0),
    )


def run_real_duck_scan(
    image_paths: Sequence[str | Path],
    output_dir: str | Path,
    intrinsics: Optional[CameraIntrinsics] = None,
    bob_pairs_only: bool = False,
) -> Dict[str, Any]:
    """
    Sim-to-Real Mode 1 entry point: ingests real Pi Cam 3 / smartphone photographs of an
    object placed on a printed DuckPad mat (zero ground-truth poses or ToF required) and
    produces a millimeter-grounded watertight flat-bottom `.stl` & `.glb`.
    """
    t0 = time.time()
    paths = [Path(p) for p in image_paths]
    if len(paths) < 4:
        raise ValueError(f"Real DuckPad scan requires at least 4 photos, got {len(paths)}")

    out_dir = Path(output_dir)
    undist_dir = out_dir / "undistorted"
    out_dir.mkdir(parents=True, exist_ok=True)

    frames: List[DuckFrame] = []
    for idx, p in enumerate(paths):
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Could not decode image: {p}")
        intr = (
            intrinsics
            if intrinsics is not None
            else estimate_intrinsics_from_image(str(p), int(bgr.shape[1]), int(bgr.shape[0]))
        )
        frames.append(
            DuckFrame(
                frame_id=idx,
                name=p.name,
                image_bgr=bgr,
                intrinsics=intr,
            )
        )

    sfm_res = run_locked_k_metric_sfm(
        frames, undist_dir=undist_dir, run_dense=True, bob_pairs_only=bob_pairs_only
    )
    geofence_violations = sum(
        1
        for pose in sfm_res.poses.values()
        if not is_inside_geofence(float(pose.center[0]), float(pose.center[2]))[0]
    )
    return _export_orbit_result(
        sfm_res=sfm_res,
        frames=frames,
        out_dir=out_dir,
        geofence_violations=geofence_violations,
        elapsed_sec=float(time.time() - t0),
        gt_extents_mm=None,
    )
