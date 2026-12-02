"""
Shared Locked-K Epipolar SfM, Sparse BA, Stereo Fusion & DuckPad Metric Grounding Core.

Single source of truth shared by:
  - Mode 1 (`duckmap.scanner`): Duck-Orbit 3D Scanner (both MuJoCo sim and real physical photos)
  - Modes 2/3/5 (`duckmap.spatial_sentinel`): Frozen-gauge Baseline DuckPad metric map builder

Supports both simulated `DuckFrame` objects (with optional ground-truth poses & VL53L5CX ToF)
and real physical Pi Cam 3 / smartphone frames (`gt_* = None`, `tof_8x8_m = None`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from duckmap.geometry.alignment import umeyama_sim3
from duckmap.geometry.bundle_adjustment import run_bundle_adjustment
from duckmap.geometry.calibration import undistort_image
from duckmap.geometry.dense_stereo import reconstruct_dense_point_cloud
from duckmap.geometry.epipolar import recover_relative_pose, select_seed_pair
from duckmap.geometry.features import build_view_graph
from duckmap.geometry.schemas import CameraIntrinsics, CameraPose, PairMatch, Track3D
from duckmap.geometry.tracks import (
    build_feature_tracks,
    compute_track_reprojection_errors,
    triangulate_multiview_dlt,
)

from duckmap.duckpad import estimate_camera_pose_from_duckpad
from duckmap.sim_world import DuckFrame


@dataclass
class DuckSfMResult:
    """Metric DuckPad-aligned SfM + Dense Stereo reconstruction bundle."""

    poses: Dict[int, CameraPose]
    tracks: List[Track3D]
    features_list: List[dict]
    verified_pairs: List[PairMatch]
    undistorted_images: List[np.ndarray]
    undistorted_intrinsics: List[CameraIntrinsics]
    sparse_xyz: np.ndarray
    sparse_rgb: np.ndarray
    dense_xyz: np.ndarray
    dense_rgb: np.ndarray
    ba_stats: Dict[str, Any]
    align_stats: Dict[str, float]
    stereo_stats: Dict[str, Any]


def align_sfm_to_duckpad_metric(
    poses: Dict[int, CameraPose],
    frames: Sequence[DuckFrame],
    sparse_xyz: np.ndarray,
    dense_xyz: np.ndarray,
) -> Tuple[Dict[int, CameraPose], np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Computes exact metric Sim(3) alignment from arbitrary SfM coordinates into the
    DuckPad millimeter frame (Y=0 mat plane) using ArUco camera-pose correspondences
    and SO(3) rotation disambiguation (zero ground-truth cheating).

    Works seamlessly for both MuJoCo frames (reporting optional GT & ToF diagnostics)
    and real physical camera frames where `gt_center_ep` / `tof_8x8_m` are `None`.
    """
    multi_anchors = []
    single_anchors = []
    for cid, pose in poses.items():
        fr = frames[cid]
        res = estimate_camera_pose_from_duckpad(
            fr.image_bgr, fr.intrinsics.K(), fr.intrinsics.dist_coeffs()
        )
        if res is None:
            continue
        R_m, t_m, reproj, n_m = res
        if reproj <= 1.2 and n_m >= 2:
            multi_anchors.append((pose, R_m, t_m))
        elif reproj <= 0.5 and n_m >= 1:
            single_anchors.append((pose, R_m, t_m))

    chosen_anchors = multi_anchors if len(multi_anchors) >= 4 else (multi_anchors + single_anchors)
    if len(chosen_anchors) < 3:
        raise RuntimeError(
            f"DuckPad metric grounding requires >= 3 ArUco anchor views, found {len(chosen_anchors)}"
        )

    aruco_centers = [-R_m.T @ t_m for _, R_m, t_m in chosen_anchors]
    sfm_centers = [pose.center for pose, _, _ in chosen_anchors]
    aruco_Rs = [R_m for _, R_m, _ in chosen_anchors]
    sfm_Rs = [pose.R for pose, _, _ in chosen_anchors]

    P_sfm = np.array(sfm_centers, dtype=np.float64)
    Q_pad = np.array(aruco_centers, dtype=np.float64)

    # Candidate 1: Closed-form Umeyama Sim(3) on camera centers
    s_cand_1, R_cand_1, t_cand_1 = umeyama_sim3(P_sfm, Q_pad)

    # Candidate 2: SO(3) Chordal rotation average R_alt = proj_SO3(sum(R_aruco^T @ R_sfm))
    M_rot = np.zeros((3, 3), dtype=np.float64)
    for R_m, R_s in zip(aruco_Rs, sfm_Rs):
        M_rot += R_m.T @ R_s
    U, _, Vt = np.linalg.svd(M_rot)
    R_cand_2 = U @ Vt
    if np.linalg.det(R_cand_2) < 0:
        U[:, -1] *= -1
        R_cand_2 = U @ Vt
    mu_p = np.mean(P_sfm, axis=0)
    mu_q = np.mean(Q_pad, axis=0)
    p_c = P_sfm - mu_p
    q_c = Q_pad - mu_q
    s_cand_2 = float(np.sum(q_c * (p_c @ R_cand_2.T)) / max(np.sum(p_c * p_c), 1e-12))
    t_cand_2 = mu_q - s_cand_2 * (R_cand_2 @ mu_p)

    def _mean_rot_err_deg(R_al: np.ndarray) -> float:
        errs = []
        for R_m, R_s in zip(aruco_Rs, sfm_Rs):
            R_pred = R_s @ R_al.T
            tr = np.clip((np.trace(R_pred @ R_m.T) - 1.0) * 0.5, -1.0, 1.0)
            errs.append(float(np.degrees(np.arccos(tr))))
        return float(np.mean(errs))

    if _mean_rot_err_deg(R_cand_2) < _mean_rot_err_deg(R_cand_1) and s_cand_2 > 1e-5:
        R_al, t_al, s_al = R_cand_2, t_cand_2, s_cand_2
    else:
        R_al, t_al, s_al = R_cand_1, t_cand_1, s_cand_1

    # Projection-invariant Sim(3) transform: X' = s R_al X + t_al
    aligned_poses: Dict[int, CameraPose] = {}
    for cid, p in poses.items():
        R_new = p.R @ R_al.T
        t_new = s_al * p.t.ravel() - R_new @ t_al
        aligned_poses[cid] = CameraPose(
            image_id=p.image_id,
            name=p.name,
            R=R_new,
            t=t_new,
            intrinsics=p.intrinsics,
            registered=p.registered,
            mean_reproj_error=p.mean_reproj_error,
        )

    aligned_sparse = (s_al * (sparse_xyz @ R_al.T) + t_al) if len(sparse_xyz) else sparse_xyz
    aligned_dense = (s_al * (dense_xyz @ R_al.T) + t_al) if len(dense_xyz) else dense_xyz

    # Optional VL53L5CX 8x8 ToF center-cone cross-check (when ToF readings are available)
    tof_diffs_mm: List[float] = []
    if len(aligned_dense) > 50:
        for cid, p in aligned_poses.items():
            fr = frames[cid]
            if fr.tof_8x8_m is None:
                continue
            tof_center = float(np.median(fr.tof_8x8_m[3:5, 3:5]))
            fwd = p.R[2, :]
            rel = aligned_dense - p.center
            z_proj = rel @ fwd
            perp = np.linalg.norm(rel - np.outer(z_proj, fwd), axis=1)
            cone = (z_proj > 0.05) & (perp < 0.03)
            if np.sum(cone) >= 10:
                sfm_d = float(np.median(z_proj[cone]))
                tof_diffs_mm.append(abs(sfm_d - tof_center) * 1000.0)

    # Optional ground-truth pose error telemetry (only populated in simulation benchmarks)
    gt_pos_errs_mm: List[float] = []
    gt_rot_errs_deg: List[float] = []
    for cid, p in aligned_poses.items():
        fr = frames[cid]
        if fr.gt_center_ep is not None and fr.gt_R_ep is not None:
            gt_pos_errs_mm.append(float(np.linalg.norm(p.center - fr.gt_center_ep) * 1000.0))
            tr = np.clip((np.trace(p.R @ fr.gt_R_ep.T) - 1.0) * 0.5, -1.0, 1.0)
            gt_rot_errs_deg.append(float(np.degrees(np.arccos(tr))))

    stats: Dict[str, float] = {
        "num_aruco_anchors": len(chosen_anchors),
        "sim3_scale": float(s_al),
        "mean_camera_pos_err_mm": float(np.mean(gt_pos_errs_mm)) if gt_pos_errs_mm else 0.0,
        "mean_camera_rot_err_deg": float(np.mean(gt_rot_errs_deg)) if gt_rot_errs_deg else 0.0,
        "tof_depth_agreement_mm": float(np.mean(tof_diffs_mm)) if tof_diffs_mm else 0.0,
    }
    return aligned_poses, aligned_sparse, aligned_dense, stats


def _triangulate_new_tracks(
    raw_tracks: Dict[int, Dict[int, Tuple[int, float, float]]],
    poses: Dict[int, CameraPose],
    active_tracks: Dict[int, Track3D],
    features_list: List[dict],
    max_reproj_px: float = 4.5,
    min_parallax_deg: float = 1.0,
) -> List[Track3D]:
    """Triangulates unregistered multi-view tracks with cheirality, parallax, and residual guards."""
    cos_max_parallax = float(np.cos(np.radians(min_parallax_deg)))
    added: List[Track3D] = []

    for tid, obs in raw_tracks.items():
        if tid in active_tracks:
            continue
        reg_obs = {cid: v for cid, v in obs.items() if cid in poses}
        if len(reg_obs) < 2:
            continue
        xyz = triangulate_multiview_dlt(poses, reg_obs)
        if xyz is None or not np.all(np.isfinite(xyz)):
            continue

        # Check maximum pairwise triangulation ray parallax angle to reject noisy points at infinity
        cids = list(reg_obs.keys())
        rays = []
        for cid in cids:
            v = xyz - poses[cid].center
            n = float(np.linalg.norm(v))
            if n < 1e-8:
                rays = []
                break
            rays.append(v / n)
        if len(rays) < 2:
            continue
        min_cos = 1.0
        for i in range(len(rays)):
            for j in range(i + 1, len(rays)):
                c = float(np.dot(rays[i], rays[j]))
                if c < min_cos:
                    min_cos = c
        if min_cos > cos_max_parallax:
            continue

        errs = compute_track_reprojection_errors(xyz, poses, reg_obs)
        if errs and max(errs.values()) <= max_reproj_px:
            c0 = cids[0]
            rgb = features_list[c0]["colors"][reg_obs[c0][0]]
            added.append(Track3D(tid, xyz, rgb, obs, float(np.mean(list(errs.values())))))
    return added


def run_locked_k_metric_sfm(
    frames: Sequence[DuckFrame],
    undist_dir: Optional[Path] = None,
    run_dense: bool = True,
    bob_pairs_only: bool = True,
) -> DuckSfMResult:
    """
    Runs locked-K incremental SfM + 2-pass Sparse BA + Warped-LRC Dense Stereo +
    DuckPad ArUco Sim(3) metric grounding across a sequence of `DuckFrame` views.
    """
    if len(frames) < 3:
        raise ValueError(f"Locked-K DuckMap SfM requires at least 3 frames, got {len(frames)}")

    if undist_dir is not None:
        undist_dir.mkdir(parents=True, exist_ok=True)

    undist_imgs: List[np.ndarray] = []
    undist_intrs: List[CameraIntrinsics] = []
    for f in frames:
        u_img, u_intr = undistort_image(f.image_bgr, f.intrinsics)
        if undist_dir is not None:
            cv2.imwrite(str(undist_dir / f.name), u_img)
        undist_imgs.append(u_img)
        undist_intrs.append(u_intr)

    features_list, verified_pairs = build_view_graph(undist_imgs, undist_intrs)
    if not verified_pairs:
        raise RuntimeError("DuckMap view graph produced no verified epipolar pairs")

    seed = select_seed_pair(verified_pairs)
    if seed is None:
        seed = max(verified_pairs, key=lambda p: int(np.sum(p.inlier_mask)))

    inl = seed.inlier_mask.astype(bool).ravel()
    R_j, t_j, _, _ = recover_relative_pose(
        seed.E,
        seed.pts1[inl],
        seed.pts2[inl],
        undist_intrs[seed.i].K(),
        undist_intrs[seed.j].K(),
    )

    poses: Dict[int, CameraPose] = {
        seed.i: CameraPose(seed.i, frames[seed.i].name, np.eye(3), np.zeros(3), undist_intrs[seed.i]),
        seed.j: CameraPose(seed.j, frames[seed.j].name, R_j, t_j.ravel(), undist_intrs[seed.j]),
    }

    raw_tracks = {
        tid: obs for tid, obs in enumerate(build_feature_tracks(len(frames), features_list, verified_pairs))
    }
    active_tracks: Dict[int, Track3D] = {
        t.track_id: t for t in _triangulate_new_tracks(raw_tracks, poses, {}, features_list, max_reproj_px=4.0)
    }

    unregistered = set(range(len(frames))) - set(poses.keys())
    deferred: set[int] = set()
    while unregistered:
        cands = unregistered - deferred
        if not cands:
            break
        best_cid, max_hits = -1, 0
        for cid in cands:
            hits = sum(1 for t in active_tracks.values() if cid in t.observations)
            if hits > max_hits:
                max_hits, best_cid = hits, cid
        if max_hits < 6:
            break

        obj_p = []
        img_p = []
        for t in active_tracks.values():
            if best_cid in t.observations:
                _, u, v = t.observations[best_cid]
                obj_p.append(t.xyz)
                img_p.append([u, v])

        ci = undist_intrs[best_cid]
        obj_arr = np.asarray(obj_p, dtype=np.float64)
        img_arr = np.asarray(img_p, dtype=np.float64)
        ok, rv, tv, inls = cv2.solvePnPRansac(
            obj_arr,
            img_arr,
            ci.K(),
            ci.dist_coeffs(),
            iterationsCount=2000,
            reprojectionError=5.0,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if ok and inls is not None and len(inls) >= 6:
            inlier_idx = inls.ravel()
            rv, tv = cv2.solvePnPRefineLM(
                obj_arr[inlier_idx],
                img_arr[inlier_idx],
                ci.K(),
                ci.dist_coeffs(),
                rv,
                tv,
            )
            R, _ = cv2.Rodrigues(rv)
            poses[best_cid] = CameraPose(best_cid, frames[best_cid].name, R, tv.ravel(), ci)
            unregistered.remove(best_cid)
            deferred.clear()

            for nt in _triangulate_new_tracks(raw_tracks, poses, active_tracks, features_list, max_reproj_px=5.0):
                active_tracks[nt.track_id] = nt

            if len(poses) >= 4 and len(poses) % 2 == 0:
                poses, opt_t, _ = run_bundle_adjustment(
                    poses, list(active_tracks.values()), optimize_intrinsics=False, max_nfev=35
                )
                active_tracks = {t.track_id: t for t in opt_t if t.reproj_error <= 3.0}
        else:
            deferred.add(best_cid)

    # 2-pass locked-K global Sparse BA with strict outlier pruning
    poses, tracks, ba_stats = run_bundle_adjustment(
        poses, list(active_tracks.values()), optimize_intrinsics=False, max_nfev=150
    )
    clean_tracks = [t for t in tracks if t.reproj_error <= 2.0]
    if len(clean_tracks) >= 40:
        poses, tracks, ba_stats = run_bundle_adjustment(
            poses, clean_tracks, optimize_intrinsics=False, max_nfev=150
        )

    sparse_xyz = np.array([t.xyz for t in tracks], dtype=np.float64) if tracks else np.empty((0, 3))
    sparse_rgb = np.array([t.rgb for t in tracks], dtype=np.uint8) if tracks else np.empty((0, 3), dtype=np.uint8)

    dense_xyz = np.empty((0, 3), dtype=np.float64)
    dense_rgb = np.empty((0, 3), dtype=np.uint8)
    stereo_stats: Dict[str, Any] = {}
    if run_dense:
        images_undist_dict = {cid: undist_imgs[cid] for cid in poses}
        if bob_pairs_only:
            bob_pairs = [
                p for p in verified_pairs
                if (min(p.i, p.j) % 2 == 0)
                and (abs(p.i - p.j) == 1)
                and (p.i in poses)
                and (p.j in poses)
            ]
            stereo_pairs = bob_pairs if bob_pairs else [
                p for p in verified_pairs if p.i in poses and p.j in poses
            ]
        else:
            stereo_pairs = [p for p in verified_pairs if p.i in poses and p.j in poses]
        dense_xyz, dense_rgb, stereo_stats = reconstruct_dense_point_cloud(
            images_undist_dict, poses, stereo_pairs, sparse_xyz, max_pairs=max(1, len(stereo_pairs))
        )

    aligned_poses, aligned_sparse, aligned_dense, align_stats = align_sfm_to_duckpad_metric(
        poses, frames, sparse_xyz, dense_xyz
    )

    return DuckSfMResult(
        poses=aligned_poses,
        tracks=tracks,
        features_list=features_list,
        verified_pairs=verified_pairs,
        undistorted_images=undist_imgs,
        undistorted_intrinsics=undist_intrs,
        sparse_xyz=aligned_sparse,
        sparse_rgb=sparse_rgb,
        dense_xyz=aligned_dense,
        dense_rgb=dense_rgb,
        ba_stats=ba_stats,
        align_stats=align_stats,
        stereo_stats=stereo_stats,
    )
