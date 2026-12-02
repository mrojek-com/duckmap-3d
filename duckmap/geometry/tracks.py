from __future__ import annotations

import numpy as np
from typing import Dict, List, Tuple, Optional, Any

from duckmap.geometry.schemas import CameraPose, PairMatch
from duckmap.geometry.calibration import undistort_points_brown_conrady, project_points


class UnionFind:
    """Disjoint-Set Union (DSU) for tracking feature connectivity."""
    def __init__(self, elements: List[Tuple[int, int]]):
        self.parent = {el: el for el in elements}

    def find(self, i: Tuple[int, int]) -> Tuple[int, int]:
        if self.parent[i] == i:
            return i
        self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union(self, i: Tuple[int, int], j: Tuple[int, int]):
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            self.parent[root_i] = root_j


def build_feature_tracks(
    num_images: int,
    features_list: List[dict],
    verified_pairs: List[PairMatch],
) -> List[Dict[int, Tuple[int, float, float]]]:
    """
    Groups feature matches into tracks using a Disjoint-Set Union approach.
    Enforces strict view-uniqueness: each track maps each image_id to at most one keypoint.
    """
    if not verified_pairs or not features_list:
        return []

    # 1. Collect all valid inlier nodes: (image_id, kp_index)
    nodes = []
    for pair in verified_pairs:
        mask = pair.inlier_mask.astype(bool)
        indices1 = pair.kp_idx1[mask]
        indices2 = pair.kp_idx2[mask]

        for idx1, idx2 in zip(indices1, indices2):
            nodes.append((pair.i, int(idx1)))
            nodes.append((pair.j, int(idx2)))

    if not nodes:
        return []

    # Deduplicate nodes for DSU initialization
    unique_nodes = list(set(nodes))
    uf = UnionFind(unique_nodes)

    # 2. Perform Unions based on verified pairs
    for pair in verified_pairs:
        mask = pair.inlier_mask.astype(bool)
        indices1 = pair.kp_idx1[mask]
        indices2 = pair.kp_idx2[mask]
        for idx1, idx2 in zip(indices1, indices2):
            node1 = (pair.i, int(idx1))
            node2 = (pair.j, int(idx2))
            if node1 in uf.parent and node2 in uf.parent:
                uf.union(node1, node2)

    # 3. Map every observation to its root component
    component_to_obs: Dict[Tuple[int, int], List[Tuple[int, int, float, float]]] = {}

    num_images = len(features_list)
    for img_idx in range(num_images):
        kpts = features_list[img_idx].get('pts', features_list[img_idx].get('keypoints', []))
        if len(kpts) == 0:
            continue
            
        for kp_idx in range(len(kpts)):
            node = (img_idx, kp_idx)
            if node in uf.parent:
                root = uf.find(node)
                if root not in component_to_obs:
                    component_to_obs[root] = []
                x, y = kpts[kp_idx]
                component_to_obs[root].append((img_idx, kp_idx, float(x), float(y)))

    # 4. Enforce strict view-uniqueness (at most 1 keypoint per image per track)
    final_tracks: List[Dict[int, Tuple[int, float, float]]] = []
    for root in component_to_obs:
        observations_list = component_to_obs[root]
        track_dict: Dict[int, Tuple[int, float, float]] = {}
        for img_id, kp_idx, x, y in observations_list:
            if img_id not in track_dict:
                track_dict[img_id] = (kp_idx, x, y)
        if len(track_dict) >= 2:
            final_tracks.append(track_dict)

    return final_tracks


def triangulate_multiview_dlt(
    poses: Dict[int, CameraPose], 
    observations: Dict[int, Tuple[int, float, float]]
) -> Optional[np.ndarray]:
    """
    Triangulates a 3D point from multiple views using Direct Linear Transform (DLT).
    Returns the 3D coordinate (x, y, z) or None if cheirality fails.
    """
    A = []
    
    for img_id, (kp_idx, x, y) in observations.items():
        if img_id not in poses:
            continue
            
        pose = poses[img_id]
        intr = pose.intrinsics
        
        # 1. Undistort the point using Brown-Conrady model
        pt_px = np.array([[x, y]], dtype=np.float64)
        undistorted_pts = undistort_points_brown_conrady(pt_px, intr)
        u_undist, v_undist = undistorted_pts[0]

        # 2. Convert to normalized camera coordinates (xn, yn)
        xn = (u_undist - intr.cx) / intr.fx
        yn = (v_undist - intr.cy) / intr.fy

        R = pose.R
        t = pose.t.reshape(3, 1)
        
        # Row for x coordinate: xn * (R[2] @ X + t[2]) - (R[0] @ X + t[0]) = 0
        row_x = np.concatenate([
            xn * R[2, :] - R[0, :],
            xn * t[2] - t[0, 0]
        ]).reshape(1, 4)
        
        # Row for y coordinate: yn * (R[2] @ X + t[2]) - (R[1] @ X + t[1]) = 0
        row_y = np.concatenate([
            yn * R[2, :] - R[1, :],
            yn * t[2] - t[1, 0]
        ]).reshape(1, 4)
        
        A.append(row_x)
        A.append(row_y)

    if len(A) < 2:
        return None

    A = np.vstack(A)
    
    # Solve A * X = 0 using SVD
    _, _, Vt = np.linalg.svd(A)
    X_homog = Vt[-1]
    
    if abs(X_homog[3]) < 1e-9:
        return None
        
    xyz = X_homog[:3] / X_homog[3]

    # Verify Cheirality: Point must be in front of all cameras (z > 0 in camera frame)
    for img_id in observations.keys():
        if img_id not in poses:
            continue
        pose = poses[img_id]
        X_cam = pose.R @ xyz + pose.t.flatten()
        if X_cam[2] <= 1e-4:
            return None

    return xyz.astype(np.float64)


def compute_track_reprojection_errors(
    xyz: np.ndarray, 
    poses: Dict[int, CameraPose], 
    observations: Dict[int, Tuple[int, float, float]]
) -> Dict[int, float]:
    """
    Computes the Euclidean reprojection error for a 3D point across all its observing cameras.
    Returns {image_id: error_px}.
    """
    errors: Dict[int, float] = {}

    for img_id, (kp_idx, x, y) in observations.items():
        if img_id not in poses:
            continue
            
        pose = poses[img_id]
        pts_proj, _ = project_points(xyz.reshape(1, 3), pose.R, pose.t, pose.intrinsics)
        u_proj, v_proj = pts_proj[0]
        err = np.sqrt((u_proj - x)**2 + (v_proj - y)**2)
        errors[img_id] = float(err)

    return errors
