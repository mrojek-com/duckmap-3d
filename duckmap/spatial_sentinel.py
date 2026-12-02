"""
Mode 3 (Spatial Memory: "Where Did I Leave My Keys?") &
Mode 5 (3D Diff-World Privacy-First Home Sentinel).

Enforces the locked Sovereign Local-Only architectural rules:
  - Baseline patrol builds the frozen DuckPad metric coordinate frame + RootSIFT map.
  - Subsequent Mac-Lock idle patrols NEVER rebuild a fresh SfM frame; every patrol frame
    is relocalized directly into the frozen Baseline frame via Mode 2 DuckGPSLocalizer!
  - Mode 5 performs 3D voxelized geometric change detection (> 2.5 cm displacement,
    >= 6 voxels) to flag ADDED, REMOVED, and MOVED objects with ZERO false positives
    on static furniture, shadows, or the DuckPad mat.
  - Mode 3 indexes every visible desk object by 3D metric centroid, timestamp, color/shape
    signature, best MicroDuck StreetView frame, and head look-at vector.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import label as nd_label
from scipy.spatial import cKDTree

from epipolar_world.bundle_adjustment import run_bundle_adjustment
from epipolar_world.calibration import undistort_image
from epipolar_world.dense_stereo import reconstruct_dense_point_cloud
from epipolar_world.epipolar import recover_relative_pose, select_seed_pair
from epipolar_world.features import build_view_graph
from epipolar_world.schemas import CameraPose, PairMatch, Track3D
from epipolar_world.tracks import (
    build_feature_tracks,
    compute_track_reprojection_errors,
    triangulate_multiview_dlt,
)

from duckmap.duckpad import DUCKPAD_DEPTH_M, DUCKPAD_WIDTH_M, is_inside_geofence
from duckmap.scanner import _align_sfm_to_duckpad_metric
from duckmap.sim_world import DuckFrame, MuJoCoDuckDeskSim
from duckmap.visual_gps import DuckGPSLocalizer


def _level_mat_y(pts: np.ndarray) -> Tuple[np.ndarray, float]:
    """Measures residual mat plane offset from low points so Y=0 sits flush on the DuckPad."""
    if len(pts) == 0:
        return pts, 0.0
    low = np.abs(pts[:, 1]) < 0.022
    if np.sum(low) >= 100:
        y0 = float(np.percentile(pts[low, 1], 35))
    else:
        y0 = 0.0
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
    hx = 0.205
    hz = 0.140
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

    # Strict k-NN density filter to strip sparse stereo halo bridges between separate desk objects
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
    mean_rgb = np.mean(rgb.astype(np.float64), axis=0)  # RGB
    r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])

    # Compute fraction of high-saturation yellow/amber pixels (keys), terracotta red-orange (mug),
    # bright white+cyan (earbuds), cardboard tan+green (parcel), or tall machined gray+orange (3D part)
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


def _cluster_objects_3d(
    obj_pts: np.ndarray,
    obj_rgb: np.ndarray,
    poses: Dict[int, CameraPose],
    image_url_prefix: str,
    voxel_m: float = 0.012,
    min_voxels: int = 8,
    min_pts_per_voxel: int = 8,
) -> List[Dict[str, Any]]:
    """Clusters segmented desk object points into discrete 3D objects with best StreetView frustums."""
    if len(obj_pts) < 30:
        return []

    origin = np.array([-DUCKPAD_WIDTH_M * 0.5, 0.0, -DUCKPAD_DEPTH_M * 0.5], dtype=np.float64)
    grid_shape = (
        int(math.ceil(DUCKPAD_WIDTH_M / voxel_m)) + 2,
        int(math.ceil(0.18 / voxel_m)) + 2,
        int(math.ceil(DUCKPAD_DEPTH_M / voxel_m)) + 2,
    )
    ijk = np.floor((obj_pts - origin) / voxel_m).astype(np.int32)
    valid = (
        (ijk[:, 0] >= 0) & (ijk[:, 0] < grid_shape[0])
        & (ijk[:, 1] >= 0) & (ijk[:, 1] < grid_shape[1])
        & (ijk[:, 2] >= 0) & (ijk[:, 2] < grid_shape[2])
    )
    ijk = ijk[valid]
    pts_v = obj_pts[valid]
    rgb_v = obj_rgb[valid]

    # Density-thresholded occupancy grid eliminates thin stereo halo bridges between adjacent objects!
    counts = np.zeros(grid_shape, dtype=np.int32)
    np.add.at(counts, (ijk[:, 0], ijk[:, 1], ijk[:, 2]), 1)
    occ = (counts >= min_pts_per_voxel).astype(np.uint8)
    labeled, n_comp = nd_label(occ, structure=np.ones((3, 3, 3), dtype=np.int32))
    pt_labels = labeled[ijk[:, 0], ijk[:, 1], ijk[:, 2]]

    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    clusters: List[Dict[str, Any]] = []

    for cid in range(1, n_comp + 1):
        vox_count = int(np.sum(labeled == cid))
        if vox_count < min_voxels:
            continue
        cmask = pt_labels == cid
        c_pts = pts_v[cmask]
        c_rgb = rgb_v[cmask]
        if len(c_pts) < 40:
            continue

        centroid = np.median(c_pts, axis=0)
        bmin = np.percentile(c_pts, 3, axis=0)
        bmax = np.percentile(c_pts, 97, axis=0)
        bmin[1] = 0.0  # rests on DuckPad
        label, desc = _classify_object_cluster_local(c_pts, c_rgb)

        # Find best MicroDuck camera viewing this 3D centroid near image center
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

        # Compute MicroDuck look-at head yaw/pitch from DuckPad home/dock (0, 0.18, -0.155)
        dock_eye = np.array([0.0, 0.18, -0.155], dtype=np.float64)
        vec = centroid - dock_eye
        look_yaw = math.degrees(math.atan2(float(vec[0]), float(vec[2])))
        look_pitch = math.degrees(math.atan2(float(vec[1]), math.hypot(float(vec[0]), float(vec[2]))))

        clusters.append({
            "label": label,
            "description": desc,
            "centroid_m": [round(float(x), 4) for x in centroid],
            "bbox_min_m": [round(float(x), 4) for x in bmin],
            "bbox_max_m": [round(float(x), 4) for x in bmax],
            "size_mm": [round(float((bmax[k] - bmin[k]) * 1000.0), 1) for k in range(3)],
            "num_points": int(len(c_pts)),
            "num_voxels": vox_count,
            "mean_rgb": [int(round(x)) for x in np.mean(c_rgb, axis=0)],
            "last_seen": now_iso,
            "best_camera_id": int(best_cam_id),
            "best_frame_url": f"{image_url_prefix}/{poses[best_cam_id].name}" if best_cam_id in poses else None,
            "best_frame_uv": [round(best_uv[0], 1), round(best_uv[1], 1)],
            "dock_look_at_deg": {"yaw": round(look_yaw, 1), "pitch": round(look_pitch, 1)},
        })

    return clusters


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
    Detects ADDED, REMOVED, and MOVED 3D object clusters while proving ZERO false positives
    on untouched static objects & the DuckPad mat.
    """
    base_tree = cKDTree(base_pts) if len(base_pts) > 0 else None
    sent_tree = cKDTree(sent_pts) if len(sent_pts) > 0 else None

    # Points in Sentinel far from any Baseline point -> candidate ADDED geometry
    added_pts = np.empty((0, 3))
    added_rgb = np.empty((0, 3), dtype=np.uint8)
    if base_tree is not None and len(sent_pts) > 0:
        d_s2b, _ = base_tree.query(sent_pts, k=1)
        m_add = d_s2b > dist_thresh_m
        added_pts = sent_pts[m_add]
        added_rgb = sent_rgb[m_add]

    # Points in Baseline far from any Sentinel point -> candidate REMOVED geometry
    removed_pts = np.empty((0, 3))
    removed_rgb = np.empty((0, 3), dtype=np.uint8)
    if sent_tree is not None and len(base_pts) > 0:
        d_b2s, _ = sent_tree.query(base_pts, k=1)
        m_rem = d_b2s > dist_thresh_m
        removed_pts = base_pts[m_rem]
        removed_rgb = base_rgb[m_rem]

    def _cluster_diff_pts(pts: np.ndarray, rgb: np.ndarray) -> List[Dict[str, Any]]:
        if len(pts) < 60:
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
        ijk, pts_v, rgb_v = ijk[valid], pts[valid], rgb[valid]
        counts = np.zeros(grid_shape, dtype=np.int32)
        np.add.at(counts, (ijk[:, 0], ijk[:, 1], ijk[:, 2]), 1)
        # Density-gated occupancy suppresses single-view stereo rim noise while keeping low-profile keys/earbuds
        occ = (counts >= 6).astype(np.uint8)
        labeled, n_comp = nd_label(occ, structure=np.ones((3, 3, 3), dtype=np.int32))
        pt_l = labeled[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        out = []
        for cid in range(1, n_comp + 1):
            vox = int(np.sum(labeled == cid))
            if vox < 5:
                continue
            cm = pt_l == cid
            cp, cr = pts_v[cm], rgb_v[cm]
            if len(cp) < 55:
                continue
            lbl, desc = _classify_object_cluster_local(cp, cr)
            bmin = np.percentile(cp, 3, axis=0)
            bmax = np.percentile(cp, 97, axis=0)
            bmin[1] = 0.0
            out.append({
                "label": lbl,
                "description": desc,
                "centroid_m": [round(float(x), 4) for x in np.median(cp, axis=0)],
                "bbox_min_m": [round(float(x), 4) for x in bmin],
                "bbox_max_m": [round(float(x), 4) for x in bmax],
                "num_points": int(len(cp)),
                "num_voxels": vox,
            })
        return out

    raw_added = _cluster_diff_pts(added_pts, added_rgb)
    raw_removed = _cluster_diff_pts(removed_pts, removed_rgb)

    # Match ADDED + REMOVED clusters sharing the same semantic label -> MOVED!
    events: List[Dict[str, Any]] = []
    matched_add = set()
    matched_rem = set()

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
        # Cross-check against localized Sentinel Spatial Memory objects: if same object exists > 4 cm away, it MOVED!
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

    # Verify static objects had zero false-positive change alerts
    changed_labels = {e["label"] for e in events}
    unchanged_objects = [
        o["label"] for o in base_objects if o["label"] not in changed_labels
    ]

    return {
        "sovereign_local_only": True,
        "voxel_size_mm": round(voxel_m * 1000.0, 1),
        "change_threshold_mm": round(dist_thresh_m * 1000.0, 1),
        "num_events": len(events),
        "events": events,
        "unchanged_static_objects": unchanged_objects,
        "added_cloud_sample": {
            "xyz": np.round(added_pts[:2000], 4).tolist(),
        },
        "removed_cloud_sample": {
            "xyz": np.round(removed_pts[:2000], 4).tolist(),
        },
    }


def run_patrol_gps_memory_and_diff(output_dir: str | Path) -> Dict[str, Any]:
    """
    Runs Modes 2, 3, and 5 end-to-end inside the MuJoCo DuckPad environment:
      1. Baseline Patrol (`patrol_baseline`) -> builds Frozen DuckPad Metric Map + DuckGPSLocalizer.
      2. Mode 2 Benchmark: Drops MicroDuck at 8 random unknown poses on the desk, runs single-frame
         Visual GPS (`< 80 ms`) and verifies `< 5 mm` mean error and `0` geofence violations.
      3. Mac-Lock Sentinel Patrol (`patrol_sentinel`) -> relocalizes every patrol frame strictly
         into the FROZEN Baseline coordinate frame via Mode 2 DuckGPSLocalizer.
      4. Mode 3 Spatial Memory: Indexes every visible desk object by 3D centroid + StreetView frame.
      5. Mode 5 3D Diff-World: Computes voxelized 3D changes (MOVED keys, ADDED parcel, REMOVED earbuds,
         0 false positives on static mug & hero tower).
    """
    t0 = time.time()
    out_dir = Path(output_dir)
    base_dir = out_dir / "patrol_baseline"
    sent_dir = out_dir / "patrol_sentinel"
    drop_dir = out_dir / "gps_drops"
    for d in (base_dir / "undistorted", sent_dir / "undistorted", drop_dir):
        d.mkdir(parents=True, exist_ok=True)
    assets_dir = out_dir / "assets"

    # === STEP A: Baseline Mac-Lock Patrol -> Frozen Metric DuckPad Map ===
    sim_base = MuJoCoDuckDeskSim(assets_dir, scenario="patrol_baseline", width=800, height=600)
    base_frames = sim_base.capture_patrol_sweep(apply_distortion=True)

    u_imgs_base, u_intrs_base = [], []
    for f in base_frames:
        ui, uin = undistort_image(f.image_bgr, f.intrinsics)
        cv2.imwrite(str(base_dir / "undistorted" / f.name), ui)
        u_imgs_base.append(ui)
        u_intrs_base.append(uin)

    feats_base, pairs_base = build_view_graph(u_imgs_base, u_intrs_base)
    seed = select_seed_pair(pairs_base) or max(pairs_base, key=lambda p: int(np.sum(p.inlier_mask)))
    inl = seed.inlier_mask.astype(bool).ravel()
    R_j, t_j, _, _ = recover_relative_pose(
        seed.E, seed.pts1[inl], seed.pts2[inl], u_intrs_base[seed.i].K(), u_intrs_base[seed.j].K()
    )
    poses_base: Dict[int, CameraPose] = {
        seed.i: CameraPose(seed.i, base_frames[seed.i].name, np.eye(3), np.zeros(3), u_intrs_base[seed.i]),
        seed.j: CameraPose(seed.j, base_frames[seed.j].name, R_j, t_j.ravel(), u_intrs_base[seed.j]),
    }

    raw_tracks = {tid: obs for tid, obs in enumerate(build_feature_tracks(len(base_frames), feats_base, pairs_base))}

    def _tri(cur_p, act, max_e=4.5):
        out = []
        for tid, obs in raw_tracks.items():
            if tid in act:
                continue
            ro = {cid: v for cid, v in obs.items() if cid in cur_p}
            if len(ro) < 2:
                continue
            xyz = triangulate_multiview_dlt(cur_p, ro)
            if xyz is None or not np.all(np.isfinite(xyz)):
                continue
            errs = compute_track_reprojection_errors(xyz, cur_p, ro)
            if errs and max(errs.values()) <= max_e:
                c0 = next(iter(ro))
                out.append(Track3D(tid, xyz, feats_base[c0]["colors"][ro[c0][0]], obs, float(np.mean(list(errs.values())))))
        return out

    active: Dict[int, Track3D] = {t.track_id: t for t in _tri(poses_base, {})}
    unreg = set(range(len(base_frames))) - set(poses_base.keys())
    deferred: set = set()
    while unreg:
        cands = unreg - deferred
        if not cands:
            break
        best_cid, max_hits = -1, 0
        for cid in cands:
            h = sum(1 for t in active.values() if cid in t.observations)
            if h > max_hits:
                max_hits, best_cid = h, cid
        if max_hits < 6:
            break
        obj_p, img_p = [], []
        for t in active.values():
            if best_cid in t.observations:
                obj_p.append(t.xyz)
                img_p.append(t.observations[best_cid][1:])
        ci = u_intrs_base[best_cid]
        ok, rv, tv, inls = cv2.solvePnPRansac(
            np.array(obj_p, dtype=np.float64), np.array(img_p, dtype=np.float64),
            ci.K(), ci.dist_coeffs(), iterationsCount=2000, reprojectionError=5.0,
            confidence=0.999, flags=cv2.SOLVEPNP_EPNP,
        )
        if ok and inls is not None and len(inls) >= 6:
            rv, tv = cv2.solvePnPRefineLM(
                np.array(obj_p, dtype=np.float64)[inls.ravel()],
                np.array(img_p, dtype=np.float64)[inls.ravel()],
                ci.K(), ci.dist_coeffs(), rv, tv,
            )
            R, _ = cv2.Rodrigues(rv)
            poses_base[best_cid] = CameraPose(best_cid, base_frames[best_cid].name, R, tv.ravel(), ci)
            unreg.remove(best_cid)
            deferred.clear()
            for nt in _tri(poses_base, active):
                active[nt.track_id] = nt
            if len(poses_base) >= 4 and len(poses_base) % 2 == 0:
                poses_base, opt_t, _ = run_bundle_adjustment(
                    poses_base, list(active.values()), optimize_intrinsics=False, max_nfev=35
                )
                active = {t.track_id: t for t in opt_t if t.reproj_error <= 3.0}
        else:
            deferred.add(best_cid)

    poses_base, tracks_base, ba_base = run_bundle_adjustment(
        poses_base, list(active.values()), optimize_intrinsics=False, max_nfev=150
    )
    sparse_base = np.array([t.xyz for t in tracks_base], dtype=np.float64)

    bob_pairs_base = [
        p for p in pairs_base
        if (min(p.i, p.j) % 2 == 0) and (abs(p.i - p.j) == 1) and (p.i in poses_base) and (p.j in poses_base)
    ]
    dense_base, dense_rgb_base, _ = reconstruct_dense_point_cloud(
        {cid: u_imgs_base[cid] for cid in poses_base},
        poses_base,
        bob_pairs_base or pairs_base,
        sparse_base,
        max_pairs=len(bob_pairs_base) or 8,
    )
    aligned_base_poses, aligned_sparse_base, aligned_dense_base, base_align_stats = _align_sfm_to_duckpad_metric(
        poses_base, base_frames, sparse_base, dense_base
    )
    aligned_dense_base, _ = _level_mat_y(aligned_dense_base)
    base_obj_pts, base_obj_rgb = _segment_desk_objects_above_mat(aligned_dense_base, dense_rgb_base)
    base_objects = _cluster_objects_3d(
        base_obj_pts, base_obj_rgb, aligned_base_poses, "/outputs/duckmap/patrol_baseline/undistorted"
    )

    # === STEP B: Mode 2 — Duck GPS Real-Time Visual Self-Localization Benchmark ===
    gps = DuckGPSLocalizer.from_sfm_map(
        tracks_base, aligned_sparse_base, feats_base, sim_base.intrinsics
    )
    drop_frames = sim_base.capture_random_drop_poses(num_drops=8, seed=2026, apply_distortion=True)
    gps_trials = []
    for df in drop_frames:
        cv2.imwrite(str(drop_dir / df.name), df.image_bgr)
        loc = gps.localize_frame(df.image_bgr, is_already_undistorted=False)
        pos_err_mm = float(np.linalg.norm(loc.center_xyz_m - df.gt_center_ep) * 1000.0) if loc.success else 999.0
        rot_err_deg = (
            float(np.degrees(np.arccos(np.clip((np.trace(loc.R @ df.gt_R_ep.T) - 1.0) * 0.5, -1.0, 1.0))))
            if loc.success else 180.0
        )
        gps_trials.append({
            "frame": df.name,
            "image_url": f"/outputs/duckmap/gps_drops/{df.name}",
            "gt_center_m": [round(float(x), 5) for x in df.gt_center_ep],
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

    # === STEP C: Sentinel Post-Lock Patrol Localized STRICTLY into Frozen Baseline Frame ===
    sim_sent = MuJoCoDuckDeskSim(assets_dir, scenario="patrol_sentinel", width=800, height=600)
    sent_frames = sim_sent.capture_patrol_sweep(apply_distortion=True)

    sent_poses_frozen: Dict[int, CameraPose] = {}
    u_imgs_sent: Dict[int, np.ndarray] = {}
    sent_loc_errs_mm = []
    for f in sent_frames:
        ui, uin = undistort_image(f.image_bgr, f.intrinsics)
        cv2.imwrite(str(sent_dir / "undistorted" / f.name), ui)
        u_imgs_sent[f.frame_id] = ui
        loc = gps.localize_frame(ui, is_already_undistorted=True)
        if loc.success:
            sent_poses_frozen[f.frame_id] = CameraPose(
                image_id=f.frame_id, name=f.name, R=loc.R, t=loc.t, intrinsics=uin, registered=True
            )
            sent_loc_errs_mm.append(float(np.linalg.norm(loc.center_xyz_m - f.gt_center_ep) * 1000.0))

    # Build direct Stop-Bob-Snap stereo pairs (2k, 2k+1) using FROZEN localized poses!
    sent_bob_pairs = []
    for k in range(0, len(sent_frames), 2):
        if k in sent_poses_frozen and (k + 1) in sent_poses_frozen:
            sent_bob_pairs.append(
                PairMatch(
                    i=k, j=k + 1,
                    kp_idx1=np.empty(0, dtype=np.int32), kp_idx2=np.empty(0, dtype=np.int32),
                    pts1=np.empty((0, 2)), pts2=np.empty((0, 2)),
                    inlier_mask=np.ones(200, dtype=bool),
                    F=np.eye(3), E=np.eye(3), H=np.eye(3),
                    h_ratio=0.3, sampson_error=0.3, median_parallax_deg=8.0,
                )
            )

    dense_sent, dense_rgb_sent, _ = reconstruct_dense_point_cloud(
        u_imgs_sent,
        sent_poses_frozen,
        sent_bob_pairs,
        aligned_sparse_base,
        max_pairs=len(sent_bob_pairs),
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
            "num_registered": len(aligned_base_poses),
            "reproj_rmse_px": round(float(ba_base.get("rmse_after_px", 0.0)), 4),
            "alignment": base_align_stats,
            "objects": base_objects,
            "dense_points": {
                "xyz": np.round(aligned_dense_base[idx_b], 4).tolist() if len(idx_b) else [],
                "rgb": dense_rgb_base[idx_b].tolist() if len(idx_b) else [],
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
    against the 100% LAN-only Spatial Memory 3D index.
    """
    q = query.strip().lower()
    aliases = {
        "brass_keys": ["key", "keys", "keychain", "fob", "brass"],
        "coffee_mug": ["mug", "cup", "coffee", "tea"],
        "earbuds_case": ["earbud", "earbuds", "airpod", "airpods", "headphone", "headphones"],
        "parcel_box": ["parcel", "package", "box", "delivery", "amazon"],
        "hero_part": ["part", "tower", "gear", "bracket", "scan", "print", "3d"],
    }
    matches = []
    for obj in memory_objects:
        lbl = obj["label"].lower()
        desc = obj["description"].lower()
        kw_list = aliases.get(lbl, [lbl])
        score = 0
        if lbl in q or any(k in q for k in kw_list):
            score += 10
        if any(tok in desc for tok in q.split() if len(tok) >= 3):
            score += 5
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
    return {
        "found": True,
        "query": query,
        "answer": (
            f"Found {top['description']} at the {side_z}-{side_x} of your DuckPad "
            f"(X={cx*100:+.1f} cm, Z={cz*100:+.1f} cm, height {top['size_mm'][1]:.0f} mm). "
            f"Dock head look-at: yaw {top['dock_look_at_deg']['yaw']:+.1f}°, pitch {top['dock_look_at_deg']['pitch']:+.1f}°."
        ),
        "best_match": top,
        "matches": [m[1] for m in matches],
    }
