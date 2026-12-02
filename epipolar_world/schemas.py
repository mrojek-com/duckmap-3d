from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Any, Final


import numpy as np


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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CameraPose:
    """
    Represents the extrinsic pose (Rotation and Translation) of a camera
    relative to the world coordinate system.
    """
    image_id: int
    name: str
    R: np.ndarray  # 3x3 rotation matrix
    t: np.ndarray  # 3x1 translation vector
    intrinsics: CameraIntrinsics
    registered: bool = True
    mean_reproj_error: float = 0.0

    @property
    def center(self) -> np.ndarray:
        """Returns the camera center in world coordinates: C = -R^T * t."""
        return -self.R.T @ self.t

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_id": self.image_id,
            "name": self.name,
            "R": self.R.tolist(),
            "t": self.t.flatten().tolist(),
            "center": self.center.tolist(),
            "intrinsics": self.intrinsics.to_dict(),
            "registered": self.registered,
            "mean_reproj_error": self.mean_reproj_error,
        }


@dataclass
class PairMatch:
    """
    Stores geometric relationship data between two camera views,
    including fundamental/essential matrices and degeneracy scores.
    """
    i: int
    j: int
    pts1: np.ndarray
    pts2: np.ndarray
    kp_idx1: np.ndarray
    kp_idx2: np.ndarray
    F: Optional[np.ndarray]
    E: Optional[np.ndarray]
    H: Optional[np.ndarray]
    inlier_mask: np.ndarray
    sampson_error: float
    h_ratio: float
    median_parallax_deg: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "i": self.i,
            "j": self.j,
            "pts1": self.pts1.tolist(),
            "pts2": self.pts2.tolist(),
            "kp_idx1": self.kp_idx1.tolist(),
            "kp_idx2": self.kp_idx2.tolist(),
            "F": self.F.tolist() if self.F is not None else None,
            "E": self.E.tolist() if self.E is not None else None,
            "H": self.H.tolist() if self.H is not None else None,
            "inlier_mask": self.inlier_mask.tolist(),
            "sampson_error": self.sampson_error,
            "h_ratio": self.h_ratio,
            "median_parallax_deg": self.median_parallax_deg,
        }


@dataclass
class Track3D:
    """
    Represents a single 3D point reconstructed from multiple 2D observations.
    'observations' maps image_id -> (kp_index, u, v)
    """
    track_id: int
    xyz: np.ndarray
    rgb: np.ndarray
    observations: Dict[int, Tuple[int, float, float]]
    reproj_error: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "xyz": self.xyz.tolist(),
            "rgb": self.rgb.tolist(),
            "observations": self.observations,
            "reproj_error": self.reproj_error,
        }


@dataclass
class ArchitecturalPlane:
    """
    Represents a fitted geometric plane in the 3D world, used for
    perspective rectification and texture projection.
    """
    plane_id: int
    normal: np.ndarray
    d: float
    origin: np.ndarray
    u_axis: np.ndarray
    v_axis: np.ndarray
    bounds_uv: Tuple[float, float, float, float]  # (min_u, min_v, max_u, max_v)
    inlier_count: int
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


@dataclass
class ReconstructionMetrics:
    """
    Summary statistics for the SfM and MVS reconstruction process.
    """
    num_images: int
    num_registered: int
    num_sparse_points: int
    num_dense_points: int
    mean_reproj_error_px: float
    mean_sampson_error_px: float
    median_parallax_deg: float
    wedge_dihedral_deg: Optional[float]
    elapsed_sec: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WorldScene:
    """
    The root container for a complete EpipolarWorld3D reconstruction.
    """
    scene_id: str
    name: str
    cameras: List[CameraPose]
    sparse_points: List[Track3D]
    dense_points: List[Track3D]
    planes: List[ArchitecturalPlane]
    epipolar_pairs: List[PairMatch]
    metrics: ReconstructionMetrics

    def to_json_dict(self) -> Dict[str, Any]:
        """Serializes the entire scene into a JSON-compatible dictionary."""
        return {
            "scene_id": self.scene_id,
            "name": self.name,
            "cameras": [c.to_dict() for c in self.cameras],
            "sparse_points": [p.to_dict() for p in self.sparse_points],
            "dense_points": [p.to_dict() for p in self.dense_points],
            "planes": [pl.to_dict() for pl in self.planes],
            "epipolar_pairs": [ep.to_dict() if hasattr(ep, "to_dict") else ep for ep in self.epipolar_pairs],
            "metrics": self.metrics.to_dict(),
        }
