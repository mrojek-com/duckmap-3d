from __future__ import annotations

import cv2
import numpy as np
from typing import Dict, List, Tuple, Any, Optional

# Import schemas from the specified module path
from duckmap.geometry.schemas import CameraIntrinsics, CameraPose, PairMatch


def reconstruct_dense_point_cloud(
    images_undist: Dict[int, np.ndarray],
    cameras: Dict[int, CameraPose],
    verified_pairs: List[PairMatch],
    sparse_xyz: np.ndarray,
    max_pairs: int = 6,
    max_total_points: int = 45000,
) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    """
    Performs dense stereo reconstruction using rectified image pairs and SGBM.
    Returns (dense_xyz, dense_rgb, stats).
    """

    # 1. Filter and Score Pairs
    valid_pairs = []
    for pair in verified_pairs:
        if (pair.i in cameras and pair.j in cameras and 
            pair.i in images_undist and pair.j in images_undist):
            valid_pairs.append(pair)

    # Score based on COLMAP-style lateral stereo baseline fraction, parallax, orientation, and inliers
    def pair_score(p: PairMatch) -> float:
        inliers = int(np.sum(p.inlier_mask))
        p1, p2 = cameras[p.i], cameras[p.j]
        R_rel = p2.R @ p1.R.T
        t_rel = p2.t - R_rel @ p1.t
        c2_in_c1 = -R_rel.T @ t_rel
        baseline = float(np.linalg.norm(c2_in_c1))
        if baseline < 1e-4:
            return 0.0
        # Lateral horizontal stereo fraction: 1.0 = pure side-step stereo, 0.0 = pure forward walking
        lateral_frac = abs(float(c2_in_c1[0])) / baseline
        w1, h1 = p1.intrinsics.width, p1.intrinsics.height
        w2, h2 = p2.intrinsics.width, p2.intrinsics.height
        same_orient = (w1 >= h1) == (w2 >= h2)
        orient_bonus = 5000.0 if same_orient else 0.0
        if lateral_frac >= 0.45 and 0.01 <= baseline <= 25.0:
            return 50000.0 + orient_bonus + lateral_frac * 20000.0 + float(inliers) * 10.0
        return orient_bonus + lateral_frac * 5000.0 + float(inliers)

    valid_pairs.sort(key=pair_score, reverse=True)
    selected_pairs = valid_pairs[:min(len(valid_pairs), max(1, max_pairs))]

    # Pre-calculate sparse spatial bounds for outlier rejection
    if sparse_xyz.size > 0:
        sparse_median = np.median(sparse_xyz, axis=0)
        dist_to_median = np.linalg.norm(sparse_xyz - sparse_median, axis=1)
        scene_radius = max(1.0, float(np.percentile(dist_to_median, 95)))
    else:
        sparse_median = np.zeros(3)
        scene_radius = 10.0

    all_xyz = []
    all_rgb = []
    stereo_stats = []

    # Import the rectification function from the sibling module as required by logic
    from duckmap.geometry.rectification import epipolar_rectify_pair

    for pair in selected_pairs:
        p1, p2 = cameras[pair.i], cameras[pair.j]
        img1, img2 = images_undist[pair.i], images_undist[pair.j]

        # 2. Calculate Relative Pose and enforce Left-to-Right Baseline
        R_rel = p2.R @ p1.R.T
        t_rel = p2.t - R_rel @ p1.t
        
        # C2 in Cam1 coordinates: C2_in_cam1 = -R_rel.T @ t_rel
        c2_in_c1 = -R_rel.T @ t_rel
        
        # If camera 2 is not to the right of camera 1, swap them
        if c2_in_c1[0] < 0:
            p1, p2 = p2, p1
            img1, img2 = img2, img1
            R_rel = p2.R @ p1.R.T
            t_rel = p2.t - R_rel @ p1.t

        # 3. Resize each image independently preserving its own aspect ratio (Max dim 640)
        def resize_pose_and_img(img: np.ndarray, p: CameraPose, max_dim: float = 640.0):
            h, w = img.shape[:2]
            s = min(1.0, max_dim / max(w, h))
            if s < 1.0:
                nw, nh = max(32, int(round(w * s))), max(32, int(round(h * s)))
                img_s = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
                sx, sy = nw / w, nh / h
            else:
                nw, nh = w, h
                img_s = img
                sx, sy = 1.0, 1.0
            intr = p.intrinsics
            # images_undist are already undistorted -> zero distortion coeffs
            new_intr = CameraIntrinsics(
                width=nw, height=nh,
                fx=intr.fx * sx, fy=intr.fy * sy, cx=intr.cx * sx, cy=intr.cy * sy,
                k1=0.0, k2=0.0, p1=0.0, p2=0.0
            )
            pose_s = CameraPose(
                image_id=p.image_id, name=p.name, R=p.R.copy(),
                t=p.t.copy(), intrinsics=new_intr, registered=p.registered
            )
            return img_s, pose_s

        img1_s, pose1_s = resize_pose_and_img(img1, p1, 640.0)
        img2_s, pose2_s = resize_pose_and_img(img2, p2, 640.0)

        # 4. Rectification and Horizontal Baseline / Sign Check
        rect = epipolar_rectify_pair(img1_s, img2_s, pose1_s, pose2_s)

        # Skip vertical-rectified pairs (P2_rect[1,3] dominant) or severely rotated forward-walking pairs
        if abs(rect["P2_rect"][1, 3]) > abs(rect["P2_rect"][0, 3]) or rect["R1_rect"][2, 2] < 0.35:
            continue

        # Ensure Tx < 0 so positive disparity maps to positive depth
        tx_val = rect["P2_rect"][0, 3] / (rect["P2_rect"][0, 0] + 1e-12)
        if tx_val > 0:
            rect = epipolar_rectify_pair(img2_s, img1_s, pose2_s, pose1_s)
            pose1_s, pose2_s = pose2_s, pose1_s
            img1_s, img2_s = img2_s, img1_s
            if abs(rect["P2_rect"][1, 3]) > abs(rect["P2_rect"][0, 3]) or rect["R1_rect"][2, 2] < 0.35:
                continue

        # CRITICAL: Run StereoSGBM on the EPIPOLAR-RECTIFIED images (scanlines aligned!), NOT raw images!
        g1 = cv2.cvtColor(rect["rect1"], cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(rect["rect2"], cv2.COLOR_BGR2GRAY)

        # 5. SGBM Stereo (grayscale 1-channel P1/P2 penalties + wide disparity search)
        block_size = 5
        sgbm = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=128, blockSize=block_size,
            P1=8 * 1 * block_size * block_size,
            P2=32 * 1 * block_size * block_size,
            disp12MaxDiff=3, uniquenessRatio=8,
            speckleWindowSize=60, speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )
        disp_l = sgbm.compute(g1, g2).astype(np.float32) / 16.0

        # 6. Mathematically Valid Left-Right Consistency (LRC) Check (P0-15 fix):
        # Compute right-to-left disparity on horizontally flipped (g2, g1), unflip,
        # and compare disp_l(y, x) against disp_r(y, x - round(disp_l(y, x)))!
        g2_flipped = cv2.flip(g2, 1)
        g1_flipped = cv2.flip(g1, 1)
        disp_r_flipped = sgbm.compute(g2_flipped, g1_flipped).astype(np.float32) / 16.0
        disp_r = cv2.flip(disp_r_flipped, 1)

        h_d, w_d = disp_l.shape
        xs_grid = np.arange(w_d, dtype=np.int32)[None, :]
        ys_grid = np.arange(h_d, dtype=np.int32)[:, None]
        x_in_right = np.rint(xs_grid - disp_l).astype(np.int32)
        in_bounds = (x_in_right >= 0) & (x_in_right < w_d)
        x_clamped = np.clip(x_in_right, 0, w_d - 1)
        disp_r_warped = disp_r[ys_grid, x_clamped]

        mask_lrc = in_bounds & (disp_r_warped > 0.5) & (np.abs(disp_l - disp_r_warped) <= 3.0)
        valid_mask = (disp_l > 1.0) & mask_lrc

        # Graceful fallback only if cross-year/exposure real photo pair rejects almost everything
        if np.sum(valid_mask) < 400:
            valid_mask = disp_l > 1.0

        # 7. Reprojection and World Transformation
        pts3d_rect = cv2.reprojectImageTo3D(disp_l, rect["Q"])

        # Filter valid 2D pixels
        v_row, v_col = np.where(valid_mask)
        if len(v_row) == 0:
            continue

        pts_rect_valid = pts3d_rect[v_row, v_col].astype(np.float64)
        fin_mask = np.all(np.isfinite(pts_rect_valid), axis=1)
        pts_rect_valid = pts_rect_valid[fin_mask]
        v_row = v_row[fin_mask]
        v_col = v_col[fin_mask]
        if len(pts_rect_valid) == 0:
            continue

        # Transform from rectified camera space to camera 1 space: X_cam1 = R1_rect^T @ X_rect
        R1_rect = rect["R1_rect"]
        X_cam1 = (R1_rect.T @ pts_rect_valid.T).T

        # Filter positive depth
        depth_mask = X_cam1[:, 2] > 0.05
        if not np.any(depth_mask):
            continue

        X_cam1 = X_cam1[depth_mask]
        v_row = v_row[depth_mask]
        v_col = v_col[depth_mask]

        # Transform to world: X_world = R1^T @ (X_cam1 - t1)
        # Note: scaling image pixels scales both fx and disparity d equally, so depth Z = fx*B/d is already in world metric scale!
        X_world = (pose1_s.R.T @ (X_cam1 - pose1_s.t.reshape(1, 3)).T).T

        # 8. Spatial Outlier Rejection
        dist_to_sparse = np.linalg.norm(X_world - sparse_median, axis=1)
        spatial_mask = dist_to_sparse < (3.0 * scene_radius)
        if not np.any(spatial_mask):
            continue

        final_xyz = X_world[spatial_mask]
        # Sample RGB from rectified image rect1 (convert BGR -> RGB)
        rect1_img = rect["rect1"]
        final_rgb = rect1_img[v_row[spatial_mask], v_col[spatial_mask]][:, ::-1]

        all_xyz.append(final_xyz.astype(np.float64))
        all_rgb.append(final_rgb.astype(np.uint8))
        stereo_stats.append({"pair": [int(pair.i), int(pair.j)], "points": int(len(final_xyz))})

    # 9. Final Aggregation and Subsampling
    if not all_xyz:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.uint8), []

    dense_xyz = np.concatenate(all_xyz, axis=0)
    dense_rgb = np.concatenate(all_rgb, axis=0)

    if len(dense_xyz) > max_total_points:
        rng = np.random.default_rng(42)
        indices = rng.choice(len(dense_xyz), size=max_total_points, replace=False)
        dense_xyz = dense_xyz[indices]
        dense_rgb = dense_rgb[indices]

    return dense_xyz, dense_rgb, stereo_stats


class DenseStereoEngine:
    """Wrapper class for the dense reconstruction pipeline."""
    @staticmethod
    def reconstruct(
        images_undist: Dict[int, np.ndarray],
        cameras: Dict[int, CameraPose],
        verified_pairs: List[PairMatch],
        sparse_xyz: np.ndarray,
        max_pairs: int = 6,
        max_total_points: int = 45000,
    ) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
        return reconstruct_dense_point_cloud(
            images_undist, cameras, verified_pairs, sparse_xyz, max_pairs, max_total_points
        )
