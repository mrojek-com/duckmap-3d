from __future__ import annotations

import math
from typing import Tuple, Optional

import cv2
import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS

# Assuming the schema is available in the environment or provided via the prompt context.
# For a production-grade single file, we include the necessary schema dependency 
# if it were a real module, but here we implement the logic requested.

from dataclasses import dataclass

@dataclass(frozen=True)
class CameraIntrinsics:
    """
    Represents the internal geometry of a camera, including focal lengths,
    principal point, and radial/tangential distortion coefficients.
    """
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    focal_source: str = "heuristic"

    def K(self) -> np.ndarray:
        """Returns the 3x3 intrinsic matrix K."""
        return np.array(
            [[self.fx, 0.0, self.cx],
             [0.0, self.fy, self.cy],
             [0.0, 0.0, 1.0]],
            dtype=np.float64
        )

    def dist_coeffs(self) -> np.ndarray:
        """Returns the distortion coefficients [k1, k2, p1, p2, k3]."""
        return np.array([self.k1, self.k2, self.p1, self.p2, 0.0], dtype=np.float64)

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "k1": self.k1,
            "k2": self.k2,
            "p1": self.p1,
            "p2": self.p2,
            "focal_source": self.focal_source,
        }


def estimate_intrinsics_from_image(
    image_path: str, 
    width: int, 
    height: int, 
    default_fov_deg: float = 55.0
) -> CameraIntrinsics:
    """
    Estimates camera intrinsics using EXIF data or fallback heuristics.
    """
    fx, fy = 0.0, 0.0
    focal_source = "heuristic"
    
    try:
        with Image.open(image_path) as img:
            exif = img.getexif()
            if exif:
                # P1-1: EXIF tags 41989 (FocalLengthIn35mmFilm) & 37386 (FocalLength) live in Exif Sub-IFD 0x8769
                exif_ifd = exif.get_ifd(0x8769) if hasattr(exif, "get_ifd") else {}
                f_35mm = exif_ifd.get(41989) or exif.get(41989)
                f_raw = exif_ifd.get(37386) or exif.get(37386)
                make = str(exif.get(271, "") or "").lower()
                model = str(exif.get(272, "") or "").lower()

                # Sensor width heuristic by camera class (Full Frame vs APS-C vs Smartphone)
                if any(k in make or k in model for k in ("iphone", "pixel", "samsung", "sm-", "galaxy", "xiaomi", "huawei")):
                    sensor_width = 6.4
                elif any(k in model for k in ("eos ", "rebel", "d3", "d5", "d7", "a6", "x-t", "powershot")):
                    sensor_width = 22.3
                else:
                    sensor_width = 36.0

                if f_35mm is not None and float(f_35mm) > 0:
                    f_35mm_val = float(f_35mm)
                    focal_source = "exif_35mm"
                    # f_px = max(w, h) * (f_35mm / 36.0)
                    f_px = max(width, height) * (f_35mm_val / 36.0)
                    fx = fy = f_px
                elif f_raw is not None:
                    f_raw_val = float(f_raw)
                    focal_source = "exif_raw"
                    # Heuristic: if no 35mm equiv, assume sensor width 24mm (APS-C) or 36mm
                    # For this implementation, we use 36mm as the robust fallback.
                    f_px = f_raw_val * (max(width, height) / sensor_width)
                    fx = fy = f_px

    except Exception:
        focal_source = "fallback_fov"

    # If EXIF failed to provide focal length
    if fx <= 0:
        focal_source = "fallback_fov"
        f_px = 0.5 * max(width, height) / math.tan(math.radians(default_fov_deg / 2.0))
        fx = fy = f_px

    # Clamp pixel focal length safely to [0.5 * max(w, h), 3.0 * max(w, h)]
    lower_bound = 0.5 * max(width, height)
    upper_bound = 3.0 * max(width, height)
    fx = np.clip(fx, lower_bound, upper_bound)
    fy = np.clip(fy, lower_bound, upper_bound)

    return CameraIntrinsics(
        width=width,
        height=height,
        fx=float(fx),
        fy=float(fy),
        cx=width / 2.0,
        cy=height / 2.0,
        focal_source=focal_source
    )


def distort_points_brown_conrady(pts_px: np.ndarray, intr: CameraIntrinsics) -> np.ndarray:
    """
    Applies exact forward Brown-Conrady radial + tangential distortion.
    """
    if pts_px.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    pts = pts_px.astype(np.float64)
    x = (pts[:, 0] - intr.cx) / intr.fx
    y = (pts[:, 1] - intr.cy) / intr.fy
    
    r2 = x**2 + y**2
    r4 = r2**2
    
    radial = 1.0 + intr.k1 * r2 + intr.k2 * r4
    
    # Tangential distortion
    dx = 2.0 * intr.p1 * x * y + intr.p2 * (r2 + 2.0 * x**2)
    dy = intr.p1 * (r2 + 2.0 * y**2) + 2.0 * intr.p2 * x * y
    
    xd = x * radial + dx
    yd = y * radial + dy
    
    out = np.zeros_like(pts)
    out[:, 0] = xd * intr.fx + intr.cx
    out[:, 1] = yd * intr.fy + intr.cy
    return out


def undistort_points_brown_conrady(
    pts_px: np.ndarray, 
    intr: CameraIntrinsics, 
    max_iter: int = 12
) -> np.ndarray:
    """
    Iteratively inverts Brown-Conrady distortion using a fixed-point method.
    """
    if pts_px.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    # Convert to normalized coordinates
    pts = pts_px.astype(np.float64)
    x_distorted = (pts[:, 0] - intr.cx) / intr.fx
    y_distorted = (pts[:, 1] - intr.cy) / intr.fy
    
    # Initial guess: undistorted coordinates are the same as distorted
    x_undist = np.copy(x_distorted)
    y_undist = np.copy(y_distorted)

    for _ in range(max_iter):
        r2 = x_undist**2 + y_undist**2
        r4 = r2**2
        
        radial = 1.0 + intr.k1 * r2 + intr.k2 * r4
        dx = 2.0 * intr.p1 * x_undist * y_undist + intr.p2 * (r2 + 2.0 * x_undist**2)
        dy = intr.p1 * (r2 + 2.0 * y_undist**2) + 2.0 * intr.p2 * x_undist * y_undist
        
        # Calculate what the distorted point would be given current undistorted guess
        x_curr_dist = x_undist * radial + dx
        y_curr_dist = y_undist * radial + dy
        
        # Error in normalized space
        err_x = x_distorted - x_curr_dist
        err_y = y_distorted - y_curr_dist
        
        # Update using a simple Newton-like step (fixed point)
        # We use the error to nudge the undistorted coordinates
        x_undist += err_x
        y_undist += err_y
        
        if np.max(np.abs(err_x)) < 1e-7 and np.max(np.abs(err_y)) < 1e-7:
            break

    out = np.zeros_like(pts)
    out[:, 0] = x_undist * intr.fx + intr.cx
    out[:, 1] = y_undist * intr.fy + intr.cy
    return out


def undistort_image(
    image: np.ndarray, 
    intr: CameraIntrinsics, 
    alpha: float = 0.0
) -> Tuple[np.ndarray, CameraIntrinsics]:
    """
    Undistorts an image using OpenCV's optimal camera matrix.
    """
    h, w = image.shape[:2]
    dist_coeffs = intr.dist_coeffs()
    K = intr.K()
    
    new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
        K, dist_coeffs, (w, h), alpha
    )
    
    undistorted_img = cv2.undistort(image, K, dist_coeffs, None, new_camera_matrix)
    
    # Create new intrinsics from the optimized matrix
    new_intr = CameraIntrinsics(
        width=w,
        height=h,
        fx=new_camera_matrix[0, 0],
        fy=new_camera_matrix[1, 1],
        cx=new_camera_matrix[0, 2],
        cy=new_camera_matrix[1, 2],
        k1=0.0, k2=0.0, p1=0.0, p2=0.0,
        focal_source="cv2_optimized"
    )
    
    return undistorted_img, new_intr


def project_points(
    pts3d: np.ndarray, 
    R: np.ndarray, 
    t: np.ndarray, 
    intr: CameraIntrinsics
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Projects 3D points to 2D distorted pixel coordinates.
    
    Args:
        pts3d: (N, 3) array of world coordinates.
        R: (3, 3) rotation matrix.
        t: (3, 1) or (3,) translation vector.
        intr: CameraIntrinsics object.
        
    Returns:
        uv_distorted: (N, 2) array of distorted pixel coordinates.
        depths: (N,) array of Z-depths in camera frame.
    """
    if pts3d.size == 0:
        return np.empty((0, 2)), np.empty((0,), dtype=np.float64)

    # Ensure t is (3, 1)
    t_vec = t.reshape(3, 1)
    
    # Transform to camera frame: X_c = R @ X_w + t
    # pts3d.T is (3, N)
    pts_cam = (R @ pts3d.T) + t_vec
    
    # Extract depth (Z)
    depths = pts_cam[2, :]
    
    # Avoid division by zero for points behind camera
    depths_safe = np.where(np.abs(depths) < 1e-8, 1e-8, depths)
    
    # Project to normalized plane (x, y)
    x_norm = pts_cam[0, :] / depths_safe
    y_norm = pts_cam[1, :] / depths_safe
    
    # Convert to pixel coordinates (undistorted)
    u_undist = x_norm * intr.fx + intr.cx
    v_undist = y_norm * intr.fy + intr.cy
    
    pts_undist = np.stack([u_undist, v_undist], axis=1)
    
    # Apply distortion
    pts_distorted = distort_points_brown_conrady(pts_undist, intr)
    
    return pts_distorted, depths
