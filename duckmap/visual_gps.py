"""
Mode 2: Duck GPS — Real-Time (<80ms) Visual Self-Localization & Desk-Edge Cliff Geofence.

Matches a single MicroDuck camera frame against the persistent DuckPad 3D RootSIFT map
(fused with visible DuckPad ArUco corner landmarks) via `cv2.solvePnPRansac` + `solvePnPRefineLM`
to recover millimeter-accurate 6-DOF pose (X, Y, Z, yaw, pitch, roll) and enforce the
hard desk-edge cliff geofence.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from duckmap.geometry.calibration import (
    estimate_intrinsics_from_image,
    load_camera_profile,
    load_oriented_image_bgr,
    scale_intrinsics,
)
from duckmap.geometry.features import extract_rootsift
from duckmap.geometry.schemas import CameraIntrinsics, CameraPose, Track3D
from duckmap.duckpad import (
    detect_duckpad_aruco,
    estimate_camera_pose_from_duckpad,
    get_marker_corners_3d_yup,
    is_inside_geofence,
)

# Virtual charging dock location on the back edge of the DuckPad (meters)
CHARGING_DOCK_XZ = np.array([0.0, -0.155], dtype=np.float64)


@dataclass
class LocalizationResult:
    success: bool
    latency_ms: float
    center_xyz_m: np.ndarray
    R: np.ndarray
    t: np.ndarray
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    reproj_err_px: float
    num_sift_inliers: int
    num_aruco_markers: int
    geofence_safe: bool
    geofence_clearance_mm: float
    dock_distance_cm: float
    dock_bearing_deg: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "latency_ms": round(self.latency_ms, 2),
            "center_xyz_m": [round(float(v), 5) for v in self.center_xyz_m],
            "R": self.R.tolist(),
            "t": self.t.ravel().tolist(),
            "yaw_deg": round(self.yaw_deg, 2),
            "pitch_deg": round(self.pitch_deg, 2),
            "roll_deg": round(self.roll_deg, 2),
            "reproj_err_px": round(self.reproj_err_px, 3),
            "num_sift_inliers": int(self.num_sift_inliers),
            "num_aruco_markers": int(self.num_aruco_markers),
            "geofence_safe": bool(self.geofence_safe),
            "geofence_clearance_mm": round(self.geofence_clearance_mm, 2),
            "dock_distance_cm": round(self.dock_distance_cm, 2),
            "dock_bearing_deg": round(self.dock_bearing_deg, 1),
        }


def _rotation_to_ypr_deg(R: np.ndarray) -> Tuple[float, float, float]:
    """Extracts camera (yaw, pitch, roll) in degrees from OpenCV world->cam R in +Y-up world."""
    fwd = R[2, :]  # World forward direction
    right = R[0, :]
    yaw = math.degrees(math.atan2(float(fwd[0]), float(fwd[2])))
    pitch = math.degrees(math.asin(float(np.clip(fwd[1], -1.0, 1.0))))
    roll = math.degrees(math.atan2(float(right[1]), float(-R[1, 1])))
    return yaw, pitch, roll


class DuckGPSLocalizer:
    """Fast single-frame visual relocalizer fused with DuckPad metric landmarks."""

    def __init__(
        self,
        map_xyz: np.ndarray,
        map_descriptors: np.ndarray,
        intrinsics: CameraIntrinsics,
    ):
        self.map_xyz = np.asarray(map_xyz, dtype=np.float64)
        self.map_descriptors = np.asarray(map_descriptors, dtype=np.float32)
        self.intrinsics = intrinsics
        self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

        # Precompute undistortion remap LUT once for low-latency per-frame localization
        w, h = intrinsics.width, intrinsics.height
        K_raw = intrinsics.K()
        dist = intrinsics.dist_coeffs()
        new_K, _ = cv2.getOptimalNewCameraMatrix(K_raw, dist, (w, h), 0.0, (w, h))
        self._remap_1, self._remap_2 = cv2.initUndistortRectifyMap(
            K_raw, dist, None, new_K, (w, h), cv2.CV_16SC2
        )
        self._undist_intrinsics = CameraIntrinsics(
            fx=float(new_K[0, 0]),
            fy=float(new_K[1, 1]),
            cx=float(new_K[0, 2]),
            cy=float(new_K[1, 2]),
            width=w,
            height=h,
            k1=0.0,
            k2=0.0,
            p1=0.0,
            p2=0.0,
        )

    @classmethod
    def from_sfm_map(
        cls,
        tracks: List[Track3D],
        aligned_sparse_xyz: np.ndarray,
        features_list: List[dict],
        intrinsics: CameraIntrinsics,
    ) -> "DuckGPSLocalizer":
        """Builds a compact RootSIFT descriptor database over all triangulated 3D map tracks."""
        xyz_list = []
        desc_list = []
        for idx, track in enumerate(tracks):
            descs = []
            for cid, (kp_idx, _, _) in track.observations.items():
                if cid < len(features_list):
                    desc_arr = features_list[cid].get("des")
                    if desc_arr is not None and kp_idx < len(desc_arr):
                        descs.append(desc_arr[kp_idx])
            if not descs:
                continue
            mean_d = np.mean(descs, axis=0).astype(np.float32)
            norm = float(np.linalg.norm(mean_d))
            if norm > 1e-6:
                mean_d /= norm
            xyz_list.append(aligned_sparse_xyz[idx])
            desc_list.append(mean_d)

        return cls(
            map_xyz=np.array(xyz_list, dtype=np.float64) if xyz_list else np.empty((0, 3)),
            map_descriptors=np.array(desc_list, dtype=np.float32) if desc_list else np.empty((0, 128), dtype=np.float32),
            intrinsics=intrinsics,
        )

    def localize_frame(
        self,
        image_bgr: np.ndarray,
        is_already_undistorted: bool = False,
        undistorted_intrinsics: Optional[CameraIntrinsics] = None,
    ) -> LocalizationResult:
        """
        Relocalizes a single MicroDuck frame into the frozen DuckPad metric coordinate frame.
        Combines RootSIFT 2D-3D map correspondences + DuckPad ArUco corners in one PnP solve.
        """
        t0 = time.perf_counter()

        if is_already_undistorted:
            u_img = image_bgr
            u_intr = undistorted_intrinsics if undistorted_intrinsics is not None else self._undist_intrinsics
        else:
            u_img = cv2.remap(image_bgr, self._remap_1, self._remap_2, cv2.INTER_LINEAR)
            u_intr = self._undist_intrinsics

        K = u_intr.K()
        zero_dist = np.zeros(5, dtype=np.float64)

        obj_pts: List[np.ndarray] = []
        img_pts: List[np.ndarray] = []

        # 1. High-accuracy DuckPad ArUco corners (zero outlier rate, exact mm ground truth)
        aruco_hits = detect_duckpad_aruco(u_img)
        aruco_count = len(aruco_hits)
        for mid, corners_2d in aruco_hits.items():
            c3d = get_marker_corners_3d_yup(mid)
            for k in range(4):
                obj_pts.append(c3d[k])
                img_pts.append(corners_2d[k])

        # 2. Natural RootSIFT 2D-3D correspondences against the saved DuckPad 3D map
        if len(self.map_descriptors) >= 20:
            # Fast 800-feature extraction for low-latency live localization
            q_pts, q_desc, _ = extract_rootsift(u_img, max_features=800)
            if len(q_desc) >= 10:
                knn = self.matcher.knnMatch(q_desc, self.map_descriptors, k=2)
                for m_pair in knn:
                    if len(m_pair) < 2:
                        continue
                    m, n = m_pair
                    if m.distance < 0.78 * n.distance:
                        obj_pts.append(self.map_xyz[m.trainIdx])
                        img_pts.append(q_pts[m.queryIdx])

        if len(obj_pts) < 6:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return LocalizationResult(
                False, dt_ms, np.zeros(3), np.eye(3), np.zeros(3),
                0.0, 0.0, 0.0, 999.0, 0, aruco_count, False, -999.0, 0.0, 0.0
            )

        obj_arr = np.asarray(obj_pts, dtype=np.float64)
        img_arr = np.asarray(img_pts, dtype=np.float64)

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj_arr,
            img_arr,
            K,
            zero_dist,
            iterationsCount=600,
            reprojectionError=3.5,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < 6:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return LocalizationResult(
                False, dt_ms, np.zeros(3), np.eye(3), np.zeros(3),
                0.0, 0.0, 0.0, 999.0, 0, aruco_count, False, -999.0, 0.0, 0.0
            )

        inl = inliers.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(obj_arr[inl], img_arr[inl], K, zero_dist, rvec, tvec)
        R, _ = cv2.Rodrigues(rvec)
        t = tvec.ravel().astype(np.float64)
        center = -R.T @ t

        # Physical cheirality guard: camera must sit strictly above the Y=0 DuckPad surface
        if not np.all(np.isfinite(center)) or float(center[1]) <= 0.005:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return LocalizationResult(
                False, dt_ms, np.zeros(3), np.eye(3), np.zeros(3),
                0.0, 0.0, 0.0, 999.0, 0, aruco_count, False, -999.0, 0.0, 0.0
            )

        proj, _ = cv2.projectPoints(obj_arr[inl], rvec, tvec, K, zero_dist)
        errs = np.linalg.norm(proj.reshape(-1, 2) - img_arr[inl], axis=1)
        mean_err = float(np.mean(errs))

        yaw, pitch, roll = _rotation_to_ypr_deg(R)
        safe, clearance_m = is_inside_geofence(float(center[0]), float(center[2]))

        # Compute autonomous return vector to charging dock
        to_dock = CHARGING_DOCK_XZ - np.array([center[0], center[2]], dtype=np.float64)
        dock_dist_cm = float(np.linalg.norm(to_dock) * 100.0)
        dock_world_ang = math.degrees(math.atan2(float(to_dock[0]), float(to_dock[1])))
        dock_bearing = ((dock_world_ang - yaw + 180.0) % 360.0) - 180.0

        num_aruco_pts = aruco_count * 4
        sift_inliers = int(np.sum(inl >= num_aruco_pts))

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return LocalizationResult(
            success=True,
            latency_ms=dt_ms,
            center_xyz_m=center,
            R=R,
            t=t,
            yaw_deg=yaw,
            pitch_deg=pitch,
            roll_deg=roll,
            reproj_err_px=mean_err,
            num_sift_inliers=sift_inliers,
            num_aruco_markers=aruco_count,
            geofence_safe=safe,
            geofence_clearance_mm=clearance_m * 1000.0,
            dock_distance_cm=dock_dist_cm,
            dock_bearing_deg=dock_bearing,
        )


def localize_single_photo_on_duckpad(
    image_path: str,
    camera_rotation_deg: int = 0,
    max_edge: int = 1400,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Standalone real-time single-frame 6-DOF Duck GPS localizer for a real physical
    MicroDuck / smartphone photo taken on a printed DuckPad mat (solves directly
    from visible DuckPad ArUco landmarks + calibrated camera intrinsics).
    """
    t0 = time.perf_counter()
    bgr, _ = load_oriented_image_bgr(
        image_path, camera_rotation_deg=camera_rotation_deg, max_edge=max_edge
    )
    h, w = int(bgr.shape[0]), int(bgr.shape[1])
    saved = load_camera_profile(profile_path) if profile_path else None
    intr = (
        scale_intrinsics(saved, w, h)
        if saved is not None
        else estimate_intrinsics_from_image(image_path, w, h)
    )

    res = estimate_camera_pose_from_duckpad(bgr, intr.K(), intr.dist_coeffs())
    latency_ms = (time.perf_counter() - t0) * 1000.0
    if res is None:
        return {
            "success": False,
            "latency_ms": round(latency_ms, 2),
            "focal_source": intr.focal_source,
            "error": "No valid DuckPad ArUco markers detected (ensure >=1 mat corner marker is visible).",
        }

    R, t, reproj_px, n_markers = res
    center = (-R.T @ t.reshape(3, 1)).ravel()
    yaw_deg, pitch_deg, roll_deg = _rotation_to_ypr_deg(R)
    safe, clearance_m = is_inside_geofence(float(center[0]), float(center[2]))
    to_dock = CHARGING_DOCK_XZ - np.array([center[0], center[2]], dtype=np.float64)
    dock_dist_cm = float(np.linalg.norm(to_dock) * 100.0)
    dock_angle_world = math.degrees(math.atan2(float(to_dock[0]), float(to_dock[1])))
    dock_bearing_deg = ((dock_angle_world - yaw_deg + 180.0) % 360.0) - 180.0

    loc = LocalizationResult(
        success=True,
        latency_ms=latency_ms,
        center_xyz_m=center,
        R=R,
        t=t,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        reproj_err_px=reproj_px,
        num_sift_inliers=0,
        num_aruco_markers=n_markers,
        geofence_safe=safe,
        geofence_clearance_mm=clearance_m * 1000.0,
        dock_distance_cm=dock_dist_cm,
        dock_bearing_deg=dock_bearing_deg,
    )
    out = loc.to_dict()
    out["focal_source"] = intr.focal_source
    out["image_size"] = [w, h]
    out["camera_rotation_deg"] = int(camera_rotation_deg) % 360
    return out
