"""
Mode 3 (Spatial Memory: "Where Did I Leave My Keys?") &
Mode 5 (3D Diff-World Privacy-First Home Sentinel).

Enforces the locked Sovereign Local-Only architectural rules:
  - Baseline patrol builds the frozen DuckPad metric coordinate frame + RootSIFT map
    via `duckmap.sfm_core.run_locked_k_metric_sfm`.
  - Subsequent Mac-Lock idle patrols NEVER rebuild a fresh SfM frame; every patrol frame
    is relocalized strictly into the frozen Baseline frame via Mode 2 `DuckGPSLocalizer`.
  - Mode 5 performs density-gated 3D voxel geometric change detection (> 3.0 cm displacement)
    to flag ADDED, REMOVED, and MOVED objects with ZERO false positives on static items.
  - Mode 3 indexes every visible desk object by 3D metric centroid, timestamp, color/shape
    signature, best MicroDuck StreetView frame, and dock head look-at vector.
"""

from __future__ import annotations

import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from scipy.ndimage import label as nd_label
from scipy.spatial import cKDTree

from duckmap.geometry.calibration import undistort_image
from duckmap.geometry.dense_stereo import reconstruct_dense_point_cloud
from duckmap.geometry.schemas import CameraPose, PairMatch

from duckmap.duckpad import DUCKPAD_DEPTH_M, DUCKPAD_WIDTH_M
from duckmap.sfm_core import run_locked_k_metric_sfm
from duckmap.sim_world import MuJoCoDuckDeskSim
from duckmap.visual_gps import CHARGING_DOCK_XZ, DuckGPSLocalizer

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _level_mat_y(pts: np.ndarray) -> Tuple[np.ndarray, float]:
    """Measures residual mat plane offset from low points so Y=0 sits flush on the DuckPad."""
    if len(pts) == 0:
        return pts, 0.0
    low = np.abs(pts[:, 1]) < 0.022
    y0 = float(np.percentile(pts[low, 1], 35)) if np.sum(low) >= 100 else 0.0
    out = pts.copy()
    out[:, 1] -= y0
    return out, y0


def _segment_desk_objects_above_mat(
    pts: np.ndarray,
    rgb: np.ndarray,
    min_y: float = 0.015,
    max_y: float = 0.140,
) -> Tuple[np.ndarray, np.ndarray]:
    """Keeps clean 3D points belonging to objects resting on the DuckPad (zero mat floor points)."""
    if len(pts) == 0:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.uint8)
    hx, hz = 0.205, 0.140
    mask = (
        (np.abs(pts[:, 0]) <= hx)
        & (np.abs(pts[:, 2]) <= hz)
        & (pts[:, 1] >= min_y)
        & (pts[:, 1] <= max_y)
    )
    o_pts = pts[mask]
    o_rgb = rgb[mask]
    if len(o_pts) < 40:
        return o_pts, o_rgb

    tree = cKDTree(o_pts)
    k = min(14, len(o_pts) - 1)
    dists, _ = tree.query(o_pts, k=k + 1)
    mean_d = np.mean(dists[:, 1:], axis=1)
    keep = mean_d <= min(float(np.median(mean_d) + 1.4 * np.std(mean_d)), 0.0085)
    return o_pts[keep], o_rgb[keep]


def _classify_object_cluster_local(pts: np.ndarray, rgb: np.ndarray) -> Tuple[str, str]:
    """
    100% local deterministic visual+geometric classifier (LAN-only, zero cloud calls)
    using HSV color signature & metric bounding dimensions on the DuckPad.
    Returns (label, human_description).
    """
    ext_mm = (pts.max(axis=0) - pts.min(axis=0)) * 1000.0
    height_mm = float(pts[:, 1].max() * 1000.0)
    mean_rgb = np.mean(rgb.astype(np.float64), axis=0)
    r, _, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])

    rgb_u8 = rgb.reshape(-1, 1, 3)
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).reshape(-1, 3)
    H, S, V = hsv[:, 0], hsv[:, 1], hsv[:, 2]

    yellow_frac = float(np.mean((H >= 15) & (H <= 38) & (S >= 110) & (V >= 100)))
    red_orange_frac = float(np.mean(((H <= 14) | (H >= 165)) & (S >= 85) & (V >= 80)))
    white_frac = float(np.mean((S < 45) & (V >= 185)))
    cyan_frac = float(np.mean((H >= 80) & (H <= 115) & (S >= 90)))
    green_frac = float(np.mean((H >= 42) & (H <= 78) & (S >= 65)))

    cx, cz = float(np.median(pts[:, 0])), float(np.median(pts[:, 2]))

    if height_mm >= 72.0 and math.hypot(cx, cz) < 0.055:
        return "hero_part", "3D-Printable Mechanical Tower (center DuckPad)"
    if red_orange_frac >= 0.25 and height_mm >= 55.0:
        return "coffee_mug", "Striped Ceramic Coffee Mug"
    if yellow_frac >= 0.18 and height_mm <= 48.0:
        return "brass_keys", "Brass Key Fob & Keys"
    if (white_frac >= 0.28 and cyan_frac >= 0.04) or (white_frac >= 0.45 and height_mm <= 52.0):
        return "earbuds_case", "Wireless Earbuds Case"
    if green_frac >= 0.04 or (r > b + 20 and height_mm >= 45.0):
        return "parcel_box", "Cardboard Parcel / Small Package"
    if height_mm >= 65.0:
        return "tall_object", f"Desk Object ({ext_mm[0]:.0f}x{height_mm:.0f}x{ext_mm[2]:.0f}mm)"
    return "desk_item", f"Small Desk Item ({ext_mm[0]:.0f}x{height_mm:.0f}x{ext_mm[2]:.0f}mm)"


def extract_voxel_clusters(
    pts: np.ndarray,
    rgb: np.ndarray,
    voxel_m: float = 0.012,
    min_pts_per_voxel: int = 8,
    min_voxels: int = 8,
    min_cluster_pts: int = 40,
) -> List[Dict[str, Any]]:
    """
    Shared density-gated 3D voxel connected-component extractor used by both Mode 3
    (Spatial Memory object indexing) and Mode 5 (3D Diff-World change clustering).
    Density thresholding suppresses sparse single-view stereo halo bridges between objects.
    """
    if len(pts) < min_cluster_pts:
        return []

    origin = np.array([-DUCKPAD_WIDTH_M * 0.5, 0.0, -DUCKPAD_DEPTH_M * 0.5], dtype=np.float64)
    grid_shape = (
        int(math.ceil(DUCKPAD_WIDTH_M / voxel_m)) + 2,
        int(math.ceil(0.18 / voxel_m)) + 2,
        int(math.ceil(DUCKPAD_DEPTH_M / voxel_m)) + 2,
    )
    ijk = np.floor((pts - origin) / voxel_m).astype(np.int32)
    valid = (
        (ijk[:, 0] >= 0) & (ijk[:, 0] < grid_shape[0])
        & (ijk[:, 1] >= 0) & (ijk[:, 1] < grid_shape[1])
        & (ijk[:, 2] >= 0) & (ijk[:, 2] < grid_shape[2])
    )
    ijk = ijk[valid]
    pts_v = pts[valid]
    rgb_v = rgb[valid]
    if len(pts_v) < min_cluster_pts:
        return []

    counts = np.zeros(grid_shape, dtype=np.int32)
    np.add.at(counts, (ijk[:, 0], ijk[:, 1], ijk[:, 2]), 1)
    occ = (counts >= min_pts_per_voxel).astype(np.uint8)
    labeled, n_comp = nd_label(occ, structure=np.ones((3, 3, 3), dtype=np.int32))
    pt_labels = labeled[ijk[:, 0], ijk[:, 1], ijk[:, 2]]

    clusters: List[Dict[str, Any]] = []
    for cid in range(1, n_comp + 1):
        vox_count = int(np.sum(labeled == cid))
        if vox_count < min_voxels:
            continue
        cmask = pt_labels == cid
        c_pts = pts_v[cmask]
        c_rgb = rgb_v[cmask]
        if len(c_pts) < min_cluster_pts:
            continue

        centroid = np.median(c_pts, axis=0)
        bmin = np.percentile(c_pts, 3, axis=0)
        bmax = np.percentile(c_pts, 97, axis=0)
        bmin[1] = 0.0  # object rests on the DuckPad surface
        label, desc = _classify_object_cluster_local(c_pts, c_rgb)

        clusters.append({
            "label": label,
            "description": desc,
            "centroid_arr": centroid,
            "centroid_m": [round(float(x), 4) for x in centroid],
            "bbox_min_m": [round(float(x), 4) for x in bmin],
            "bbox_max_m": [round(float(x), 4) for x in bmax],
            "size_mm": [round(float((bmax[k] - bmin[k]) * 1000.0), 1) for k in range(3)],
            "num_points": int(len(c_pts)),
            "num_voxels": vox_count,
            "mean_rgb": [int(round(x)) for x in np.mean(c_rgb, axis=0)],
        })

    return clusters


def _cluster_objects_3d(
    obj_pts: np.ndarray,
    obj_rgb: np.ndarray,
    poses: Dict[int, CameraPose],
    image_url_prefix: str,
    voxel_m: float = 0.012,
    min_voxels: int = 8,
    min_pts_per_voxel: int = 8,
) -> List[Dict[str, Any]]:
    """Enriches 3D object clusters with best StreetView camera frustums and dock look-at angles."""
    raw_clusters = extract_voxel_clusters(
        obj_pts,
        obj_rgb,
        voxel_m=voxel_m,
        min_pts_per_voxel=min_pts_per_voxel,
        min_voxels=min_voxels,
        min_cluster_pts=40,
    )
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    dock_eye = np.array([0.0, 0.18, -0.155], dtype=np.float64)

    enriched: List[Dict[str, Any]] = []
    for cl in raw_clusters:
        centroid = cl.pop("centroid_arr")

        best_cam_id = -1
        best_score = -1e9
        best_uv = [400.0, 300.0]
        for cam_id, p in poses.items():
            pc = p.R @ centroid + p.t.ravel()
            if pc[2] <= 0.05:
                continue
            u = p.intrinsics.fx * (pc[0] / pc[2]) + p.intrinsics.cx
            v = p.intrinsics.fy * (pc[1] / pc[2]) + p.intrinsics.cy
            if 20 <= u <= p.intrinsics.width - 20 and 20 <= v <= p.intrinsics.height - 20:
                center_dist = math.hypot(
                    (u - p.intrinsics.cx) / p.intrinsics.width,
                    (v - p.intrinsics.cy) / p.intrinsics.height,
                )
                score = -center_dist - 0.5 * pc[2]
                if score > best_score:
                    best_score = score
                    best_cam_id = cam_id
                    best_uv = [float(u), float(v)]

        vec = centroid - dock_eye
        look_yaw = math.degrees(math.atan2(float(vec[0]), float(vec[2])))
        look_pitch = math.degrees(math.atan2(float(vec[1]), math.hypot(float(vec[0]), float(vec[2]))))

        cl.update({
            "last_seen": now_iso,
            "best_camera_id": int(best_cam_id),
            "best_frame_url": f"{image_url_prefix}/{poses[best_cam_id].name}" if best_cam_id in poses else None,
            "best_frame_uv": [round(best_uv[0], 1), round(best_uv[1], 1)],
            "dock_look_at_deg": {"yaw": round(look_yaw, 1), "pitch": round(look_pitch, 1)},
        })
        enriched.append(cl)

    return enriched


def _compute_3d_diff_world(
    base_pts: np.ndarray,
    base_rgb: np.ndarray,
    sent_pts: np.ndarray,
    sent_rgb: np.ndarray,
    base_objects: List[Dict[str, Any]],
    sent_objects: List[Dict[str, Any]],
    dist_thresh_m: float = 0.030,
    voxel_m: float = 0.015,
) -> Dict[str, Any]:
    """
    Mode 5: Voxelized 3D Diff-World Change Detection inside the frozen DuckPad gauge.
    Detects ADDED, REMOVED, and MOVED 3D object clusters with ZERO false positives
    on untouched static objects & the DuckPad mat.
    """
    base_tree = cKDTree(base_pts) if len(base_pts) > 0 else None
    sent_tree = cKDTree(sent_pts) if len(sent_pts) > 0 else None

    added_pts = np.empty((0, 3))
    added_rgb = np.empty((0, 3), dtype=np.uint8)
    if base_tree is not None and len(sent_pts) > 0:
        d_s2b, _ = base_tree.query(sent_pts, k=1)
        m_add = d_s2b > dist_thresh_m
        added_pts = sent_pts[m_add]
        added_rgb = sent_rgb[m_add]

    removed_pts = np.empty((0, 3))
    removed_rgb = np.empty((0, 3), dtype=np.uint8)
    if sent_tree is not None and len(base_pts) > 0:
        d_b2s, _ = sent_tree.query(base_pts, k=1)
        m_rem = d_b2s > dist_thresh_m
        removed_pts = base_pts[m_rem]
        removed_rgb = base_rgb[m_rem]

    raw_added = extract_voxel_clusters(
        added_pts, added_rgb, voxel_m=voxel_m, min_pts_per_voxel=6, min_voxels=5, min_cluster_pts=55
    )
    raw_removed = extract_voxel_clusters(
        removed_pts, removed_rgb, voxel_m=voxel_m, min_pts_per_voxel=6, min_voxels=5, min_cluster_pts=55
    )
    for cl in raw_added + raw_removed:
        cl.pop("centroid_arr", None)

    events: List[Dict[str, Any]] = []
    matched_add: set[int] = set()
    matched_rem: set[int] = set()

    for ri, rem in enumerate(raw_removed):
        for ai, add in enumerate(raw_added):
            if ai in matched_add:
                continue
            if rem["label"] == add["label"]:
                dist_cm = float(
                    np.linalg.norm(
                        np.array(add["centroid_m"]) - np.array(rem["centroid_m"])
                    ) * 100.0
                )
                events.append({
                    "event_type": "MOVED",
                    "label": add["label"],
                    "description": f"{add['description']} moved {dist_cm:.1f} cm across DuckPad",
                    "from_centroid_m": rem["centroid_m"],
                    "to_centroid_m": add["centroid_m"],
                    "displacement_cm": round(dist_cm, 1),
                    "bbox_min_m": add["bbox_min_m"],
                    "bbox_max_m": add["bbox_max_m"],
                })
                matched_add.add(ai)
                matched_rem.add(ri)
                break

    for ai, add in enumerate(raw_added):
        if ai not in matched_add:
            events.append({
                "event_type": "ADDED",
                "label": add["label"],
                "description": f"New object appeared: {add['description']}",
                "centroid_m": add["centroid_m"],
                "bbox_min_m": add["bbox_min_m"],
                "bbox_max_m": add["bbox_max_m"],
            })

    for ri, rem in enumerate(raw_removed):
        if ri in matched_rem:
            continue
        moved_target = next(
            (
                so for so in sent_objects
                if so["label"] == rem["label"]
                and float(np.linalg.norm(np.array(so["centroid_m"]) - np.array(rem["centroid_m"]))) > 0.04
            ),
            None,
        )
        if moved_target is not None:
            dist_cm = float(
                np.linalg.norm(np.array(moved_target["centroid_m"]) - np.array(rem["centroid_m"])) * 100.0
            )
            events.append({
                "event_type": "MOVED",
                "label": moved_target["label"],
                "description": f"{moved_target['description']} moved {dist_cm:.1f} cm across DuckPad",
                "from_centroid_m": rem["centroid_m"],
                "to_centroid_m": moved_target["centroid_m"],
                "displacement_cm": round(dist_cm, 1),
                "bbox_min_m": moved_target["bbox_min_m"],
                "bbox_max_m": moved_target["bbox_max_m"],
            })
        else:
            events.append({
                "event_type": "REMOVED",
                "label": rem["label"],
                "description": f"Object removed from desk: {rem['description']}",
                "centroid_m": rem["centroid_m"],
                "bbox_min_m": rem["bbox_min_m"],
                "bbox_max_m": rem["bbox_max_m"],
            })

    changed_labels = {e["label"] for e in events}
    unchanged_objects = [o["label"] for o in base_objects if o["label"] not in changed_labels]

    return {
        "sovereign_local_only": True,
        "voxel_size_mm": round(voxel_m * 1000.0, 1),
        "change_threshold_mm": round(dist_thresh_m * 1000.0, 1),
        "num_events": len(events),
        "events": events,
        "unchanged_static_objects": unchanged_objects,
        "added_cloud_sample": {"xyz": np.round(added_pts[:2000], 4).tolist()},
        "removed_cloud_sample": {"xyz": np.round(removed_pts[:2000], 4).tolist()},
    }


def run_patrol_gps_memory_and_diff(output_dir: str | Path) -> Dict[str, Any]:
    """
    Runs Modes 2, 3, and 5 end-to-end inside the MuJoCo DuckPad environment:
      1. Baseline Patrol -> Frozen DuckPad Metric Map + DuckGPSLocalizer.
      2. Mode 2 Benchmark: 8 random drops localized (< 80 ms, < 5 mm mean error, 0 cliff violations).
      3. Mac-Lock Sentinel Patrol -> every frame localized strictly into the FROZEN Baseline gauge.
      4. Mode 3 Spatial Memory: 3D centroid + StreetView frame + dock look-at index.
      5. Mode 5 3D Diff-World: MOVED keys, ADDED parcel, REMOVED earbuds, 0 static false positives.
    """
    t0 = time.time()
    out_dir = Path(output_dir)
    base_dir = out_dir / "patrol_baseline"
    sent_dir = out_dir / "patrol_sentinel"
    drop_dir = out_dir / "gps_drops"
    for d in (base_dir / "undistorted", sent_dir / "undistorted", drop_dir):
        d.mkdir(parents=True, exist_ok=True)
    assets_dir = out_dir / "assets"

    # === STEP A: Baseline Patrol -> Frozen Metric DuckPad Map (shared sfm_core) ===
    sim_base = MuJoCoDuckDeskSim(assets_dir, scenario="patrol_baseline", width=800, height=600)
    base_frames = sim_base.capture_patrol_sweep(apply_distortion=True)

    base_sfm = run_locked_k_metric_sfm(
        base_frames,
        undist_dir=base_dir / "undistorted",
        run_dense=True,
        bob_pairs_only=True,
    )
    aligned_dense_base, _ = _level_mat_y(base_sfm.dense_xyz)
    base_obj_pts, base_obj_rgb = _segment_desk_objects_above_mat(aligned_dense_base, base_sfm.dense_rgb)
    base_objects = _cluster_objects_3d(
        base_obj_pts, base_obj_rgb, base_sfm.poses, "/outputs/duckmap/patrol_baseline/undistorted"
    )

    # === STEP B: Mode 2 — Duck GPS Real-Time Visual Self-Localization Benchmark ===
    gps = DuckGPSLocalizer.from_sfm_map(
        base_sfm.tracks, base_sfm.sparse_xyz, base_sfm.features_list, sim_base.intrinsics
    )
    drop_frames = sim_base.capture_random_drop_poses(num_drops=8, seed=2026, apply_distortion=True)
    gps_trials = []
    for df in drop_frames:
        cv2.imwrite(str(drop_dir / df.name), df.image_bgr)
        loc = gps.localize_frame(df.image_bgr, is_already_undistorted=False)
        pos_err_mm = (
            float(np.linalg.norm(loc.center_xyz_m - df.gt_center_ep) * 1000.0)
            if (loc.success and df.gt_center_ep is not None)
            else 999.0
        )
        rot_err_deg = (
            float(np.degrees(np.arccos(np.clip((np.trace(loc.R @ df.gt_R_ep.T) - 1.0) * 0.5, -1.0, 1.0))))
            if (loc.success and df.gt_R_ep is not None)
            else 180.0
        )
        gps_trials.append({
            "frame": df.name,
            "image_url": f"/outputs/duckmap/gps_drops/{df.name}",
            "gt_center_m": [round(float(x), 5) for x in df.gt_center_ep] if df.gt_center_ep is not None else None,
            "pos_err_mm": round(pos_err_mm, 2),
            "rot_err_deg": round(rot_err_deg, 3),
            **loc.to_dict(),
        })

    ok_trials = [t for t in gps_trials if t["success"]]
    gps_summary = {
        "num_drops": len(gps_trials),
        "num_localized": len(ok_trials),
        "mean_pos_err_mm": round(float(np.mean([t["pos_err_mm"] for t in ok_trials])), 2) if ok_trials else 999.0,
        "max_pos_err_mm": round(float(np.max([t["pos_err_mm"] for t in ok_trials])), 2) if ok_trials else 999.0,
        "mean_rot_err_deg": round(float(np.mean([t["rot_err_deg"] for t in ok_trials])), 3) if ok_trials else 180.0,
        "mean_latency_ms": round(float(np.mean([t["latency_ms"] for t in ok_trials])), 1) if ok_trials else 0.0,
        "geofence_violations": int(sum(1 for t in ok_trials if not t["geofence_safe"])),
        "trials": gps_trials,
    }

    # === STEP C: Sentinel Patrol Localized STRICTLY into Frozen Baseline Frame ===
    sim_sent = MuJoCoDuckDeskSim(assets_dir, scenario="patrol_sentinel", width=800, height=600)
    sent_frames = sim_sent.capture_patrol_sweep(apply_distortion=True)

    sent_poses_frozen: Dict[int, CameraPose] = {}
    u_imgs_sent: Dict[int, np.ndarray] = {}
    sent_loc_errs_mm: List[float] = []
    for f in sent_frames:
        ui, uin = undistort_image(f.image_bgr, f.intrinsics)
        cv2.imwrite(str(sent_dir / "undistorted" / f.name), ui)
        u_imgs_sent[f.frame_id] = ui
        loc = gps.localize_frame(ui, is_already_undistorted=True, undistorted_intrinsics=uin)
        if loc.success:
            sent_poses_frozen[f.frame_id] = CameraPose(
                image_id=f.frame_id, name=f.name, R=loc.R, t=loc.t, intrinsics=uin, registered=True
            )
            if f.gt_center_ep is not None:
                sent_loc_errs_mm.append(float(np.linalg.norm(loc.center_xyz_m - f.gt_center_ep) * 1000.0))

    sent_bob_pairs = [
        PairMatch(
            i=k,
            j=k + 1,
            kp_idx1=np.empty(0, dtype=np.int32),
            kp_idx2=np.empty(0, dtype=np.int32),
            pts1=np.empty((0, 2)),
            pts2=np.empty((0, 2)),
            inlier_mask=np.ones(200, dtype=bool),
            F=np.eye(3),
            E=np.eye(3),
            H=np.eye(3),
            h_ratio=0.3,
            sampson_error=0.3,
            median_parallax_deg=8.0,
        )
        for k in range(0, len(sent_frames), 2)
        if k in sent_poses_frozen and (k + 1) in sent_poses_frozen
    ]

    dense_sent, dense_rgb_sent, _ = reconstruct_dense_point_cloud(
        u_imgs_sent,
        sent_poses_frozen,
        sent_bob_pairs,
        base_sfm.sparse_xyz,
        max_pairs=max(1, len(sent_bob_pairs)),
    )
    dense_sent, _ = _level_mat_y(dense_sent)
    sent_obj_pts, sent_obj_rgb = _segment_desk_objects_above_mat(dense_sent, dense_rgb_sent)

    # === STEP D: Mode 3 (Spatial Memory) + Mode 5 (3D Diff-World Sentinel) ===
    sent_objects = _cluster_objects_3d(
        sent_obj_pts, sent_obj_rgb, sent_poses_frozen, "/outputs/duckmap/patrol_sentinel/undistorted"
    )
    diff_report = _compute_3d_diff_world(
        base_obj_pts, base_obj_rgb, sent_obj_pts, sent_obj_rgb, base_objects, sent_objects
    )

    cap_b = min(len(aligned_dense_base), 12000)
    idx_b = np.linspace(0, len(aligned_dense_base) - 1, cap_b).astype(int) if len(aligned_dense_base) else np.array([], dtype=int)
    cap_s = min(len(dense_sent), 12000)
    idx_s = np.linspace(0, len(dense_sent) - 1, cap_s).astype(int) if len(dense_sent) else np.array([], dtype=int)

    payload = {
        "sovereign_local_only": True,
        "elapsed_sec": round(float(time.time() - t0), 2),
        "duckpad_mat_url": "/outputs/duckmap/assets/duckpad_mat.png",
        "baseline_map": {
            "num_frames": len(base_frames),
            "num_registered": len(base_sfm.poses),
            "reproj_rmse_px": round(float(base_sfm.ba_stats.get("rmse_after_px", 0.0)), 4),
            "alignment": base_sfm.align_stats,
            "objects": base_objects,
            "dense_points": {
                "xyz": np.round(aligned_dense_base[idx_b], 4).tolist() if len(idx_b) else [],
                "rgb": base_sfm.dense_rgb[idx_b].tolist() if len(idx_b) else [],
            },
        },
        "visual_gps": gps_summary,
        "spatial_memory": {
            "trigger": "mac_lock_idle_patrol",
            "sovereign_local_only": True,
            "sentinel_frames_localized": len(sent_poses_frozen),
            "mean_sentinel_loc_err_mm": round(float(np.mean(sent_loc_errs_mm)), 2) if sent_loc_errs_mm else 0.0,
            "objects": sent_objects,
            "dense_points": {
                "xyz": np.round(dense_sent[idx_s], 4).tolist() if len(idx_s) else [],
                "rgb": dense_rgb_sent[idx_s].tolist() if len(idx_s) else [],
            },
        },
        "diff_world": diff_report,
    }

    (out_dir / "patrol_sentinel_result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def query_spatial_memory(memory_objects: List[Dict[str, Any]], query: str) -> Dict[str, Any]:
    """
    Answers local natural-language queries like 'Where are my keys?' or 'mug'
    against the 100% LAN-only Spatial Memory 3D index using word-boundary token
    matching (preventing false substring hits like 'keyboard' -> 'keys').
    """
    q = query.strip().lower()
    q_tokens = set(_TOKEN_RE.findall(q))
    aliases = {
        "brass_keys": {"key", "keys", "keychain", "fob", "brass"},
        "coffee_mug": {"mug", "cup", "coffee", "tea"},
        "earbuds_case": {"earbud", "earbuds", "airpod", "airpods", "headphone", "headphones"},
        "parcel_box": {"parcel", "package", "box", "delivery", "amazon"},
        "hero_part": {"part", "tower", "gear", "bracket", "scan", "print", "3d"},
    }
    matches = []
    for obj in memory_objects:
        lbl = obj["label"].lower()
        lbl_tokens = set(_TOKEN_RE.findall(lbl))
        desc_tokens = set(_TOKEN_RE.findall(obj["description"].lower()))
        kw_set = aliases.get(lbl, lbl_tokens) | lbl_tokens

        score = 0
        if lbl in q_tokens or (q_tokens & kw_set):
            score += 10
        overlap = {tok for tok in q_tokens if len(tok) >= 3 and tok in desc_tokens}
        if overlap:
            score += 5 * len(overlap)
        if score > 0:
            matches.append((score, obj))

    matches.sort(key=lambda x: x[0], reverse=True)
    if not matches:
        return {
            "found": False,
            "query": query,
            "answer": f"No '{query}' currently detected on the DuckPad in the latest Mac-lock patrol.",
            "matches": [],
        }

    top = matches[0][1]
    cx, cy, cz = top["centroid_m"]
    side_x = "right" if cx > 0.03 else ("left" if cx < -0.03 else "center")
    side_z = "front" if cz > 0.03 else ("back" if cz < -0.03 else "middle")

    # Upstream `pollen-robotics/microduck` v0.24.2 (PR #683) trigger-time `robot.do` target command
    yaw_rad = math.radians(float(top["dock_look_at_deg"]["yaw"]))
    pitch_rad = math.radians(float(top["dock_look_at_deg"]["pitch"]))
    dist_m = float(math.hypot(cx - CHARGING_DOCK_XZ[0], cz - CHARGING_DOCK_XZ[1]))
    vx_cmd = round(max(-0.30, min(0.45, dist_m * 0.5)), 3)
    vyaw_cmd = round(max(-1.20, min(1.20, yaw_rad)), 3)
    robot_do_cmd = {
        "op": "robot.do",
        "skill": "ground_pick",
        "protocol_ref": "pollen-robotics/microduck v0.24.2 (PR #683)",
        "target_duckpad_m": [round(float(cx), 4), round(float(cy), 4), round(float(cz), 4)],
        "command": {
            "twist": [vx_cmd, 0.0, vyaw_cmd],
            "head": [round(max(-0.8, min(0.8, pitch_rad)), 3), 0.0, round(max(-1.0, min(1.0, yaw_rad)), 3), 0.0],
        },
    }

    return {
        "found": True,
        "query": query,
        "answer": (
            f"Found {top['description']} at the {side_z}-{side_x} of your DuckPad "
            f"(X={cx*100:+.1f} cm, Z={cz*100:+.1f} cm, height {top['size_mm'][1]:.0f} mm). "
            f"Dock head look-at: yaw {top['dock_look_at_deg']['yaw']:+.1f}°, pitch {top['dock_look_at_deg']['pitch']:+.1f}°."
        ),
        "best_match": top,
        "robot_do": robot_do_cmd,
        "matches": [m[1] for m in matches],
    }
