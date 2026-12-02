from __future__ import annotations

import os
import time
import cv2
import numpy as np
import json
from typing import List, Dict, Optional, Tuple, Any, Callable

# Import the exact schemas and modules provided in the prompt
from epipolar_world.calibration import (
    CameraIntrinsics, 
    estimate_intrinsics_from_image, 
    undistort_image
)
from epipolar_world.features import (
    build_view_graph
)
from epipolar_world.epipolar import (
    select_seed_pair, 
    recover_relative_pose, 
    PairMatch
)
from epipolar_world.tracks import (
    build_feature_tracks, 
    triangulate_multiview_dlt, 
    compute_track_reprojection_errors
)
from epipolar_world.bundle_adjustment import (
    CameraPose, 
    Track3D, 
    run_bundle_adjustment
)
from epipolar_world.alignment import (
    align_world_to_gravity_and_scale
)
from epipolar_world.rectification import (
    ArchitecturalPlane, 
    fit_architectural_planes_ransac, 
    compute_facade_dihedral_deg, 
    extract_orthographic_facade
)
from epipolar_world.dense_stereo import (
    reconstruct_dense_point_cloud
)
from epipolar_world.exporter import (
    export_ply, 
    export_glb, 
    render_epipolar_visualization, 
    render_distortion_comparison
)

from epipolar_world.schemas import ReconstructionMetrics, WorldScene

class EpipolarWorldPipeline:
    """
    Principal Pipeline for high-fidelity 3D reconstruction using epipolar geometry constraints.
    """

    def reconstruct(
        self, 
        image_paths: List[str], 
        output_dir: str, 
        scene_id: str, 
        scene_name: str = "Reconstructed World", 
        max_image_dim: int = 1280, 
        intrinsics_override: Optional[List[CameraIntrinsics]] = None, 
        progress_cb: Optional[Callable[[str, float], None]] = None
    ) -> WorldScene:
        t_start = time.time()
        if progress_cb is None:
            progress_cb = lambda msg, pct: None
        
        # Setup Directories
        dirs = {k: os.path.join(output_dir, k) for k in ["originals", "undistorted", "epipolar", "facades", "distortion"]}
        for d in dirs.values(): os.makedirs(d, exist_ok=True)

        # --- STAGE 1: Load & Calibrate ---
        progress_cb("Stage 1/7: Loading and Calibrating Images...", 0.0)
        images_bgr = []
        names = []
        seen_names = set()
        intrinsics_list = []
        for i, path in enumerate(image_paths):
            img = cv2.imread(path)
            if img is None: raise FileNotFoundError(f"Could not load {path}")
            h, w = img.shape[:2]
            if max(h, w) > max_image_dim:
                scale = max_image_dim / max(h, w)
                img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                h, w = img.shape[:2]
            
            images_bgr.append(img)
            base_name = os.path.basename(path)
            if base_name in seen_names:
                stem, ext = os.path.splitext(base_name)
                base_name = f"{stem}_{i:03d}{ext}"
            seen_names.add(base_name)
            names.append(base_name)
            
            if intrinsics_override and i < len(intrinsics_override):
                intr = intrinsics_override[i]
            else:
                intr = estimate_intrinsics_from_image(path, w, h)
            intrinsics_list.append(intr)
            cv2.imwrite(os.path.join(dirs["originals"], names[i]), img)

        # --- STAGE 2: RootSIFT View Graph ---
        progress_cb("Stage 2/7: Building View Graph...", 0.15)
        features_list, verified_pairs = build_view_graph(images_bgr, intrinsics_list)
        if not verified_pairs:
            raise RuntimeError("No valid epipolar pairs found in view graph.")

        # --- STAGE 3: Seed Pair & Cheirality ---
        progress_cb("Stage 3/7: Initializing Pose...", 0.30)
        seed = select_seed_pair(verified_pairs)
        if seed is None:
            seed = max(verified_pairs, key=lambda p: int(np.sum(p.inlier_mask)))
        
        # Record per-resolution initial focal priors for Global BA regularization
        fx_priors: Dict[Tuple[int, int], float] = {}
        res_fx_buckets: Dict[Tuple[int, int], List[float]] = {}
        for intr in intrinsics_list:
            res_fx_buckets.setdefault((intr.width, intr.height), []).append(float(intr.fx))
        for res_k, vals in res_fx_buckets.items():
            fx_priors[res_k] = float(np.median(vals))
        
        inl_idx = seed.inlier_mask.astype(bool).ravel()
        R_j, t_j, _, _ = recover_relative_pose(
            seed.E, seed.pts1[inl_idx], seed.pts2[inl_idx], 
            intrinsics_list[seed.i].K(), intrinsics_list[seed.j].K()
        )

        poses: Dict[int, CameraPose] = {}
        poses[seed.i] = CameraPose(seed.i, names[seed.i], np.eye(3), np.zeros(3), intrinsics_list[seed.i])
        poses[seed.j] = CameraPose(seed.j, names[seed.j], R_j, t_j.ravel(), intrinsics_list[seed.j])

        # --- STAGE 4: Multi-View Tracks & Initial Triangulation ---
        progress_cb("Stage 4/7: Feature Tracking...", 0.45)
        raw_tracks_list = build_feature_tracks(len(images_bgr), features_list, verified_pairs)
        raw_tracks = {tid: obs for tid, obs in enumerate(raw_tracks_list)}

        def triangulate_new_tracks(current_poses, all_raw_tracks, active_tracks_by_idx, feat_list, min_parallax=1.0, max_err=6.0):
            new_tracks = []
            for tid, obs in all_raw_tracks.items():
                if tid in active_tracks_by_idx: continue
                reg_obs = {cid: val for cid, val in obs.items() if cid in current_poses}
                if len(reg_obs) >= 2:
                    xyz = triangulate_multiview_dlt(current_poses, reg_obs)
                    if xyz is not None and np.all(np.isfinite(xyz)):
                        # Real pairwise ray parallax check
                        centers = [current_poses[cid].center for cid in reg_obs.keys()]
                        max_p = 0.0
                        for idx_a in range(len(centers)):
                            va = xyz - centers[idx_a]
                            na = np.linalg.norm(va)
                            if na < 1e-6:
                                continue
                            for idx_b in range(idx_a + 1, len(centers)):
                                vb = xyz - centers[idx_b]
                                nb = np.linalg.norm(vb)
                                if nb < 1e-6:
                                    continue
                                cos_ang = np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0)
                                ang = float(np.degrees(np.arccos(cos_ang)))
                                if ang > max_p:
                                    max_p = ang
                        if max_p < min_parallax:
                            continue

                        errs = compute_track_reprojection_errors(xyz, current_poses, reg_obs)
                        if max(errs.values()) <= max_err:
                            first_cid = list(reg_obs.keys())[0]
                            kp_idx = reg_obs[first_cid][0]
                            rgb = feat_list[first_cid]["colors"][kp_idx]
                            track = Track3D(tid, xyz, rgb, obs, float(np.mean(list(errs.values()))))
                            new_tracks.append(track)
            return new_tracks

        active_tracks_by_idx: Dict[int, Track3D] = {}
        # Initial triangulation for seed pair
        for tid, obs in raw_tracks.items():
            if seed.i in obs and seed.j in obs:
                reg_obs = {seed.i: obs[seed.i], seed.j: obs[seed.j]}
                xyz = triangulate_multiview_dlt(poses, reg_obs)
                if xyz is not None and np.all(np.isfinite(xyz)):
                    errs = compute_track_reprojection_errors(xyz, poses, reg_obs)
                    if max(errs.values()) <= 6.0:
                        first_cid = seed.i
                        kp_idx = obs[first_cid][0]
                        rgb = features_list[first_cid]["colors"][kp_idx]
                        t = Track3D(tid, xyz, rgb, obs, float(np.mean(list(errs.values()))))
                        active_tracks_by_idx[tid] = t

        # --- STAGE 5: Incremental PnP SfM Loop (with deferred retry) ---
        progress_cb("Stage 5/7: Incremental SfM...", 0.60)
        unregistered = set(range(len(images_bgr))) - set(poses.keys())
        deferred: set = set()

        while unregistered:
            candidates = unregistered - deferred
            if not candidates:
                break
            best_cid = -1
            max_hits = 0
            for cid in candidates:
                hits = sum(1 for t in active_tracks_by_idx.values() if cid in t.observations)
                if hits > max_hits:
                    max_hits = hits
                    best_cid = cid

            if max_hits < 6:
                break

            obj_pts, img_pts = [], []
            for tid, track in active_tracks_by_idx.items():
                if best_cid in track.observations:
                    kp_idx, u, v = track.observations[best_cid]
                    obj_pts.append(track.xyz)
                    img_pts.append([u, v])

            obj_pts = np.array(obj_pts, dtype=np.float64)
            img_pts = np.array(img_pts, dtype=np.float64)

            cand_intr = intrinsics_list[best_cid]
            same_res = [
                p.intrinsics for p in poses.values()
                if p.intrinsics.width == cand_intr.width
                and p.intrinsics.height == cand_intr.height
                and p.intrinsics.focal_source == "optimized"
            ]
            if same_res:
                cand_intr = CameraIntrinsics(
                    width=cand_intr.width,
                    height=cand_intr.height,
                    fx=float(np.median([x.fx for x in same_res])),
                    fy=float(np.median([x.fy for x in same_res])),
                    cx=cand_intr.cx,
                    cy=cand_intr.cy,
                    k1=float(np.median([x.k1 for x in same_res])),
                    k2=float(np.median([x.k2 for x in same_res])),
                    focal_source="propagated",
                )

            K = cand_intr.K()
            dist = cand_intr.dist_coeffs()

            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                obj_pts, img_pts, K, dist,
                iterationsCount=3000, reprojectionError=10.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP
            )
            if ok and inliers is not None and len(inliers) >= 6:
                rvec, tvec = cv2.solvePnPRefineLM(obj_pts[inliers.ravel()], img_pts[inliers.ravel()], K, dist, rvec, tvec)
                R, _ = cv2.Rodrigues(rvec)
                poses[best_cid] = CameraPose(best_cid, names[best_cid], R, tvec.ravel(), cand_intr)
                unregistered.remove(best_cid)
                deferred.clear()  # Re-enable previously deferred cameras now that new 3D structure exists!

                new_tracks = triangulate_new_tracks(poses, raw_tracks, active_tracks_by_idx, features_list, min_parallax=1.2, max_err=8.0)
                for nt in new_tracks:
                    active_tracks_by_idx[nt.track_id] = nt

                if len(poses) >= 3:
                    # COLMAP-style staged calibration: unlock k1 only during incremental PnP
                    # to prevent narrow-arc focal/k2 coupling before full multi-angle coverage
                    poses, opt_tracks, _ = run_bundle_adjustment(
                        poses,
                        list(active_tracks_by_idx.values()),
                        optimize_intrinsics=True,
                        optimize_fx=False,
                        optimize_k1=True,
                        optimize_k2=False,
                        fx_priors=fx_priors,
                        max_nfev=45,
                    )
                    active_tracks_by_idx = {t.track_id: t for t in opt_tracks if t.reproj_error <= 4.5}
                    more_tracks = triangulate_new_tracks(poses, raw_tracks, active_tracks_by_idx, features_list, min_parallax=1.2, max_err=5.0)
                    for nt in more_tracks:
                        active_tracks_by_idx[nt.track_id] = nt
            else:
                deferred.add(best_cid)

        # --- STAGE 6: Two-Pass Global Sparse Bundle Adjustment with Outlier Culling ---
        progress_cb("Stage 6/7: Global BA...", 0.80)
        pre_cull_count = len(active_tracks_by_idx)
        poses, tracks, ba_stats_1 = run_bundle_adjustment(
            poses,
            list(active_tracks_by_idx.values()),
            optimize_intrinsics=True,
            fx_priors=fx_priors,
            max_nfev=300,
        )
        raw_rmse_before = float(ba_stats_1.get("rmse_before_px", 0.0))
        pre_cull_rmse = float(ba_stats_1.get("raw_rmse_after_px", ba_stats_1.get("rmse_after_px", 0.0)))
        # Pass 2: prune high-residual outlier tracks (> 3.0 px) and re-refine globally for sub-pixel accuracy
        clean_tracks = [t for t in tracks if t.reproj_error <= 3.0]
        ba_stats = ba_stats_1
        if len(clean_tracks) >= 40:
            poses, tracks, ba_stats = run_bundle_adjustment(
                poses,
                clean_tracks,
                optimize_intrinsics=True,
                fx_priors=fx_priors,
                max_nfev=300,
            )
        mean_reproj = ba_stats.get("rmse_after_px", 0.0)
        ba_stats["raw_rmse_before_px"] = raw_rmse_before
        ba_stats["pre_cull_rmse_px"] = pre_cull_rmse
        ba_stats["tracks_retained_ratio"] = float(len(tracks) / max(pre_cull_count, 1))

        # --- STAGE 7: Alignment & Finalization ---
        progress_cb("Stage 7/7: Post-Processing...", 0.90)
        sorted_poses = [poses[cid] for cid in sorted(poses.keys())]
        sparse_xyz = np.array([t.xyz for t in tracks], dtype=np.float64)
        aligned_poses_list, aligned_sparse_xyz, _ = align_world_to_gravity_and_scale(sorted_poses, sparse_xyz)
        
        for k in range(len(tracks)):
            tracks[k].xyz = aligned_sparse_xyz[k]
        aligned_poses_dict = {p.image_id: p for p in aligned_poses_list}

        # Undistortion & Distortion Viz
        images_undist: Dict[int, np.ndarray] = {}
        undist_poses: Dict[int, CameraPose] = {}
        distortion_dicts = []
        for idx, pose in enumerate(aligned_poses_list):
            u_img, new_intr = undistort_image(images_bgr[pose.image_id], pose.intrinsics)
            cv2.imwrite(os.path.join(dirs["undistorted"], pose.name), u_img)
            images_undist[pose.image_id] = u_img
            undist_poses[pose.image_id] = CameraPose(pose.image_id, pose.name, pose.R, pose.t, new_intr, True, pose.mean_reproj_error)
            if idx < 4:
                v_path = os.path.join(dirs["distortion"], f"dist_{idx}.jpg")
                render_distortion_comparison(images_bgr[pose.image_id], u_img, pose.intrinsics.k1, pose.intrinsics.k2, v_path)
                distortion_dicts.append({"image_id": pose.image_id, "name": pose.name, "k1": float(pose.intrinsics.k1), "k2": float(pose.intrinsics.k2), "viz_file": f"distortion/dist_{idx}.jpg"})

        # Dense Stereo
        dense_xyz, dense_rgb, stereo_stats = reconstruct_dense_point_cloud(images_undist, undist_poses, verified_pairs, aligned_sparse_xyz)

        # Planes & Facades (fit up to 4 planes so ground + both converging vertical facades are captured!)
        planes = fit_architectural_planes_ransac(aligned_sparse_xyz, max_planes=4)
        vert_planes = [p for p in planes if abs(p.normal[1]) < 0.45]
        if len(vert_planes) < 2 and len(dense_xyz) > 500:
            # Subsample dense cloud + combine with sparse for crisp architectural plane fitting
            rng_p = np.random.default_rng(7)
            sub_idx = rng_p.choice(len(dense_xyz), size=min(4000, len(dense_xyz)), replace=False)
            combined_pts = np.vstack([aligned_sparse_xyz, dense_xyz[sub_idx]])
            planes_dense = fit_architectural_planes_ransac(combined_pts, max_planes=4, min_inliers=80)
            if len([p for p in planes_dense if abs(p.normal[1]) < 0.45]) >= len(vert_planes):
                planes = planes_dense

        wedge_dihedral = compute_facade_dihedral_deg(planes)
        for pl in planes:
            f_rel = f"facades/facade_{pl.plane_id}.png"
            f_abs = os.path.join(output_dir, f_rel)
            if extract_orthographic_facade(pl, images_undist, undist_poses, f_abs):
                pl.texture_file = f_rel
            else:
                pl.texture_file = None

        # Epipolar Viz & Real Epipolar Metrics
        reg_pairs = [p for p in verified_pairs if p.i in aligned_poses_dict and p.j in aligned_poses_dict]
        epipolar_dicts = []
        top_pairs = sorted(reg_pairs, key=lambda p: int(np.sum(p.inlier_mask)), reverse=True)[:6]
        for pair in top_pairs:
            inl = pair.inlier_mask.astype(bool).ravel()
            v_path = os.path.join(dirs["epipolar"], f"pair_{pair.i}_{pair.j}.jpg")
            render_epipolar_visualization(images_bgr[pair.i], images_bgr[pair.j], pair.pts1[inl], pair.pts2[inl], pair.F, v_path, sampson_error=pair.sampson_error)
            epipolar_dicts.append({
                "i": pair.i, "j": pair.j, "name_i": names[pair.i], "name_j": names[pair.j],
                "inliers": int(inl.sum()), "sampson_error": float(pair.sampson_error),
                "h_ratio": float(pair.h_ratio), "median_parallax_deg": float(pair.median_parallax_deg),
                "viz_file": f"epipolar/pair_{pair.i}_{pair.j}.jpg"
            })

        mean_sampson = float(np.mean([p.sampson_error for p in reg_pairs])) if reg_pairs else 0.0
        med_parallax = float(np.median([p.median_parallax_deg for p in reg_pairs])) if reg_pairs else 0.0

        # Exports
        sparse_rgb = np.array([t.rgb for t in tracks], dtype=np.uint8) if len(tracks) > 0 else np.empty((0, 3), dtype=np.uint8)
        export_ply(os.path.join(output_dir, "world.ply"), dense_xyz if len(dense_xyz) > 0 else aligned_sparse_xyz, dense_rgb if len(dense_rgb) > 0 else sparse_rgb)
        export_glb(os.path.join(output_dir, "world.glb"), planes, output_dir, aligned_poses_list, dense_xyz, dense_rgb)

        # Final Scene Assembly
        scene = WorldScene(
            scene_id=scene_id, name=scene_name,
            cameras=aligned_poses_list, sparse_points=tracks, dense_points=[],
            planes=planes, epipolar_pairs=epipolar_dicts,
            metrics=ReconstructionMetrics(
                num_images=len(image_paths), num_registered=len(aligned_poses_list),
                num_sparse_points=len(tracks), num_dense_points=len(dense_xyz),
                mean_reproj_error_px=float(mean_reproj), mean_sampson_error_px=mean_sampson,
                median_parallax_deg=med_parallax, wedge_dihedral_deg=wedge_dihedral, elapsed_sec=float(time.time() - t_start)
            )
        )

        # JSON Serialization with undistorted intrinsics (P0-4), strict NaN->None sanitization (P1-9),
        # and atomic temp-file replacement (P1-N6)
        def _sanitize(obj: Any) -> Any:
            if isinstance(obj, float):
                return None if (np.isnan(obj) or np.isinf(obj)) else obj
            if isinstance(obj, np.floating):
                v = float(obj)
                return None if (np.isnan(v) or np.isinf(v)) else v
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, dict):
                return {k: _sanitize(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_sanitize(v) for v in obj]
            return obj

        json_data = scene.to_json_dict()
        for c in json_data["cameras"]:
            cid = c["image_id"]
            c["original_url"] = f"originals/{c['name']}"
            c["undistorted_url"] = f"undistorted/{c['name']}"
            if cid in undist_poses:
                c["intrinsics_undistorted"] = undist_poses[cid].intrinsics.to_dict()

        json_data["sparse_points"] = {"xyz": aligned_sparse_xyz.tolist(), "rgb": sparse_rgb.tolist()}
        dense_cap = dense_xyz[:25000] if len(dense_xyz) > 0 else np.empty((0, 3))
        dense_rgb_cap = dense_rgb[:25000] if len(dense_rgb) > 0 else np.empty((0, 3), dtype=np.uint8)
        json_data["dense_points"] = {"xyz": dense_cap.tolist(), "rgb": dense_rgb_cap.tolist()}
        json_data["distortion_comparisons"] = distortion_dicts
        json_data["stereo_stats"] = stereo_stats
        json_data["ba_stats"] = ba_stats

        target_json = os.path.join(output_dir, "world_scene.json")
        tmp_json = f"{target_json}.tmp.{os.getpid()}"
        with open(tmp_json, "w", encoding="utf-8") as f:
            json.dump(_sanitize(json_data), f, indent=2, allow_nan=False)
        os.replace(tmp_json, target_json)

        return scene
