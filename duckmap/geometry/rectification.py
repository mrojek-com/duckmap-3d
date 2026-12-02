from __future__ import annotations

import os
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple


@dataclass
class ArchitecturalPlane:
    """
    Represents a fitted architectural plane in 3D space with its local coordinate system.
    Note: This class is redefined here to match the expected structure for the module, 
    but must be compatible with the schema's requirements if used as a type hint.
    """
    plane_id: int = 0
    normal: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0]))
    d: float = 0.0
    origin: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    u_axis: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    v_axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    bounds_uv: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    inlier_count: int = 0
    texture_file: Optional[str] = None
    best_camera_id: int = -1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plane_id": self.plane_id,
            "normal": self.normal.tolist(),
            "d": self.d,
            "origin": self.origin.tolist(),
            "u_axis": self.u_axis.tolist(),
            "v_axis": self.v_axis.tolist(),
            "bounds_uv": self.bounds_uv,
            "inlier_count": self.inlier_count,
            "texture_file": self.texture_file,
            "best_camera_id": self.best_camera_id,
        }


def epipolar_rectify_pair(
    img1: np.ndarray, 
    img2: np.ndarray, 
    pose1: Any,  # CameraPose
    pose2: Any   # CameraPose
) -> Dict[str, Any]:
    """
    Computes stereo rectification for a pair of cameras to align epipolar lines.
    """
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    w_c, h_c = min(w1, w2), min(h1, h2)

    def scale_k(k: np.ndarray, sw: float, sh: float) -> np.ndarray:
        new_k = k.copy()
        new_k[0, 0] *= sw
        new_k[1, 1] *= sh
        new_k[0, 2] *= sw
        new_k[1, 2] *= sh
        return new_k

    sw, sh = w_c / w1, h_c / h1
    sw2, sh2 = w_c / w2, h_c / h2

    img1_c = cv2.resize(img1, (w_c, h_c), interpolation=cv2.INTER_AREA) if (w1 != w_c or h1 != h_c) else img1
    img2_c = cv2.resize(img2, (w_c, h_c), interpolation=cv2.INTER_AREA) if (w2 != w_c or h2 != h_c) else img2

    k1 = scale_k(pose1.intrinsics.K(), sw, sh).astype(np.float64)
    k2 = scale_k(pose2.intrinsics.K(), sw2, sh2).astype(np.float64)
    dist1 = np.asarray(pose1.intrinsics.dist_coeffs(), dtype=np.float64)
    dist2 = np.asarray(pose2.intrinsics.dist_coeffs(), dtype=np.float64)

    r_rel = np.asarray(pose2.R @ pose1.R.T, dtype=np.float64)
    t_rel = (pose2.t.ravel() - r_rel @ pose1.t.ravel()).astype(np.float64).reshape(3, 1)

    r1, r2, p1, p2, q, _, _ = cv2.stereoRectify(
        k1, dist1, k2, dist2, (w_c, h_c), r_rel, t_rel,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.0
    )

    map1x, map1y = cv2.initUndistortRectifyMap(k1, dist1, r1, p1, (w_c, h_c), cv2.CV_32FC1)
    map2x, map2y = cv2.initUndistortRectifyMap(k2, dist2, r2, p2, (w_c, h_c), cv2.CV_32FC1)

    h1_mat = p1[:3, :3] @ r1 @ np.linalg.inv(k1)
    h2_mat = p2[:3, :3] @ r2 @ np.linalg.inv(k2)

    return {
        "rect1": cv2.remap(img1_c, map1x, map1y, cv2.INTER_LINEAR),
        "rect2": cv2.remap(img2_c, map2x, map2y, cv2.INTER_LINEAR),
        "R1_rect": r1,
        "R2_rect": r2,
        "P1_rect": p1,
        "P2_rect": p2,
        "Q": q,
        "H1": h1_mat,
        "H2": h2_mat,
        "common_size": (w_c, h_c),
        "K1_used": k1,
        "K2_used": k2
    }


def fit_architectural_planes_ransac(
    points_xyz: Any, 
    max_planes: int = 3, 
    dist_thresh: Optional[float] = None, 
    min_inliers: int = 35, 
    iterations: int = 800
) -> List[ArchitecturalPlane]:
    """
    Fits dominant planes using RANSAC and SVD refit.
    Fixes AttributeError by ensuring points_xyz is a numpy array.
    """
    if not isinstance(points_xyz, np.ndarray):
        points_xyz = np.array(points_xyz)

    if points_xyz.ndim != 2 or points_xyz.shape[0] < 4:
        return []

    rng = np.random.default_rng(123)
    remaining_pts = points_xyz.copy()
    planes: List[ArchitecturalPlane] = []

    if dist_thresh is None:
        extent = np.max(remaining_pts, axis=0) - np.min(remaining_pts, axis=0)
        dist_thresh = np.clip(0.025 * np.max(extent), 0.05, 0.5)

    for plane_idx in range(max_planes):
        if len(remaining_pts) < min_inliers:
            break

        best_inliers_mask = None
        best_n = None
        best_d = 0.0
        current_max_inliers = 0

        for _ in range(iterations):
            if len(remaining_pts) < 3:
                break
            indices = rng.choice(len(remaining_pts), 3, replace=False)
            p1, p2, p3 = remaining_pts[indices]
            v1 = p2 - p1
            v2 = p3 - p1
            n = np.cross(v1, v2)
            norm = np.linalg.norm(n)
            if norm < 1e-6:
                continue
            n /= norm
            d = -np.dot(n, p1)

            dists = np.abs(np.dot(remaining_pts, n) + d)
            mask = dists < dist_thresh
            inlier_count = np.sum(mask)

            if inlier_count >= min_inliers and inlier_count > current_max_inliers:
                current_max_inliers = inlier_count
                best_inliers_mask = mask
                best_n = n
                best_d = d

        if best_inliers_mask is None:
            break

        inlier_pts = remaining_pts[best_inliers_mask]
        centroid = np.mean(inlier_pts, axis=0)
        centered_pts = inlier_pts - centroid
        _, _, vh = np.linalg.svd(centered_pts)
        refined_n = vh[2, :]
        refined_d = -np.dot(refined_n, centroid)

        world_y = np.array([0.0, 1.0, 0.0])
        if abs(np.dot(refined_n, world_y)) < 0.9:
            # Project world +Y onto the plane so v_axis is strictly VERTICAL (building upright!)
            v_axis = world_y - np.dot(world_y, refined_n) * refined_n
        else:
            v_axis = np.array([0.0, 0.0, 1.0]) - refined_n[2] * refined_n
        v_axis /= (np.linalg.norm(v_axis) + 1e-9)
        u_axis = np.cross(v_axis, refined_n)
        u_axis /= (np.linalg.norm(u_axis) + 1e-9)

        local_uv = (inlier_pts - centroid) @ np.stack([u_axis, v_axis], axis=1)
        u_vals = local_uv[:, 0]
        v_vals = local_uv[:, 1]

        u_min, u_max = np.percentile(u_vals, 2), np.percentile(u_vals, 98)
        v_min, v_max = np.percentile(v_vals, 2), np.percentile(v_vals, 98)

        plane = ArchitecturalPlane(
            plane_id=plane_idx,
            normal=refined_n,
            d=refined_d,
            origin=centroid,
            u_axis=u_axis,
            v_axis=v_axis,
            bounds_uv=(float(u_min), float(u_max), float(v_min), float(v_max)),
            inlier_count=len(inlier_pts)
        )
        planes.append(plane)
        remaining_pts = remaining_pts[~best_inliers_mask]

    return planes


def compute_facade_dihedral_deg(planes: List[ArchitecturalPlane]) -> Optional[float]:
    """
    Computes the dihedral angle between the two most dominant spatially adjacent
    vertical facade planes (whose intersection line lies near both plane bounds),
    falling back to the dominant non-parallel vertical pair if none intersect closely.
    """
    vertical_planes = [p for p in planes if abs(p.normal[1]) < 0.45]
    vertical_planes.sort(key=lambda x: x.inlier_count, reverse=True)

    if len(vertical_planes) < 2:
        return None

    def _planes_adjacent(p1: ArchitecturalPlane, p2: ArchitecturalPlane) -> bool:
        n1, n2 = p1.normal, p2.normal
        line_dir = np.cross(n1, n2)
        denom = float(np.dot(line_dir, line_dir))
        if denom < 1e-6:
            return False
        # Point on intersection line closest to midpoint of origins
        mid = 0.5 * (p1.origin + p2.origin)
        A = np.vstack([n1, n2, line_dir / np.sqrt(denom)])
        b = np.array([-p1.d, -p2.d, float(np.dot(line_dir / np.sqrt(denom), mid))])
        try:
            pt = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return False
        for p in (p1, p2):
            rel = pt - p.origin
            u = float(np.dot(rel, p.u_axis))
            u_min, u_max, _, _ = p.bounds_uv
            span = max(u_max - u_min, 1e-3)
            margin = 0.35 * span
            if u < (u_min - margin) or u > (u_max + margin):
                return False
        return True

    fallback_angle: Optional[float] = None
    for idx_a in range(len(vertical_planes)):
        p1 = vertical_planes[idx_a]
        for idx_b in range(idx_a + 1, len(vertical_planes)):
            p2 = vertical_planes[idx_b]
            dot = abs(float(np.dot(p1.normal, p2.normal)))
            # Ignore near-parallel slices of the same facade (< 14 deg apart -> dot > 0.97)
            if dot >= 0.97:
                continue
            angle = float(np.degrees(np.arccos(np.clip(dot, 0.0, 1.0))))
            if fallback_angle is None:
                fallback_angle = angle
            if _planes_adjacent(p1, p2):
                return angle

    return fallback_angle


def extract_orthographic_facade(
    plane: ArchitecturalPlane, 
    images_undist: Dict[int, np.ndarray], 
    cameras: Dict[int, Any], 
    out_path: str, 
    tex_size: int = 1024
) -> Optional[str]:
    """
    Extracts a texture for the plane by blending views from best cameras.
    """
    u_min, u_max, v_min, v_max = plane.bounds_uv
    u_range = max(u_max - u_min, 1e-4)
    v_range = max(v_max - v_min, 1e-4)
    aspect = u_range / v_range

    if aspect > 1.0:
        tw, th = tex_size, max(64, int(tex_size / aspect))
    else:
        th, tw = tex_size, max(64, int(tex_size * aspect))
    tw = max(tw, 64); th = max(th, 64)

    # Top-left=(u_min, v_max), Top-right=(u_max, v_max), Bottom-right=(u_max, v_min), Bottom-left=(u_min, v_min)
    world_corners = np.array([
        plane.origin + u_min * plane.u_axis + v_max * plane.v_axis,
        plane.origin + u_max * plane.u_axis + v_max * plane.v_axis,
        plane.origin + u_max * plane.u_axis + v_min * plane.v_axis,
        plane.origin + u_min * plane.u_axis + v_min * plane.v_axis,
    ], dtype=np.float64)
    dst_corners_px = np.array([
        [0.0, 0.0],
        [float(tw - 1), 0.0],
        [float(tw - 1), float(th - 1)],
        [0.0, float(th - 1)],
    ], dtype=np.float32)

    scored_cameras = []
    for cam_id, img in images_undist.items():
        if cam_id not in cameras:
            continue
        cam = cameras[cam_id]
        view_dir = cam.center - np.mean(world_corners, axis=0)
        norm_v = np.linalg.norm(view_dir)
        if norm_v < 1e-6: continue
        view_dir /= norm_v
        cos_theta = abs(np.dot(plane.normal, view_dir))

        valid = True
        for cp in world_corners:
            p_cam = cam.R @ cp + cam.t
            if p_cam[2] <= 0:
                valid = False
                break
        
        if valid and cos_theta > 0.1:
            scored_cameras.append((cam_id, cos_theta))

    scored_cameras.sort(key=lambda x: x[1], reverse=True)
    top_cams = scored_cameras[:3]

    if not top_cams:
        return None

    canvas = np.zeros((th, tw, 3), dtype=np.float32)
    filled = np.zeros((th, tw), dtype=bool)

    # Primary-camera-first sharp compositing: avoids cross-year ghosting while filling any out-of-frame borders
    for cam_id, score in top_cams:
        cam = cameras[cam_id]
        img = images_undist[cam_id].astype(np.float32) / 255.0

        pts_img = []
        for cp in world_corners:
            p_c = cam.R @ cp + cam.t
            p_i = cam.intrinsics.K() @ p_c
            if abs(p_i[2]) < 1e-6: p_i[2] = 1e-6
            pts_img.append([p_i[0]/p_i[2], p_i[1]/p_i[2]])
        pts_img = np.array(pts_img, dtype=np.float32)

        h_img_to_tex, _ = cv2.findHomography(pts_img, dst_corners_px)
        if h_img_to_tex is None: continue

        warped = cv2.warpPerspective(img, h_img_to_tex, (tw, th), flags=cv2.INTER_CUBIC)
        valid_px = np.max(warped, axis=-1) > 0.01
        take = valid_px & (~filled)
        if np.any(take):
            canvas[take] = warped[take]
            filled[take] = True
        if np.mean(filled) > 0.96:
            break

    final_img = (np.clip(canvas, 0, 1) * 255).astype(np.uint8)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, final_img)

    plane.texture_file = os.path.basename(out_path)
    plane.best_camera_id = int(top_cams[0][0])

    return out_path
