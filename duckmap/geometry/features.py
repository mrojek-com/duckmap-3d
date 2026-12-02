import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
from duckmap.geometry.epipolar import verify_epipolar_pair
from duckmap.geometry.schemas import CameraIntrinsics, PairMatch

def extract_rootsift(image_bgr: np.ndarray, max_features: int = 4000) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracts SIFT features and corresponding RGB colors."""
    if image_bgr is None or image_bgr.size == 0:
        return (np.empty((0, 2), dtype=np.float64), 
                np.empty((0, 128), dtype=np.float32), 
                np.empty((0, 3), dtype=np.uint8))

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=max_features)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    
    if descriptors is None or len(keypoints) == 0:
        return (np.empty((0, 2), dtype=np.float64), 
                np.empty((0, 128), dtype=np.float32), 
                np.empty((0, 3), dtype=np.uint8))
    
    pts_xy = np.array([kp.pt for kp in keypoints], dtype=np.float64)
    des = descriptors.copy()
    
    # Normalize descriptors
    norm = np.linalg.norm(des, axis=1, keepdims=True)
    des = des / (norm + 1e-7)
    des = des.astype(np.float32)
    
    pts_x = pts_xy[:, 0].astype(int)
    pts_y = pts_xy[:, 1].astype(int)
    
    # Ensure indices are within bounds for color extraction
    h, w = image_bgr.shape[:2]
    pts_x = np.clip(pts_x, 0, w - 1)
    pts_y = np.clip(pts_y, 0, h - 1)
    
    # Extract colors using the clipped integer coordinates
    colors_rgb = image_bgr[pts_y, pts_x, ::-1]
    return pts_xy, des, colors_rgb

def match_descriptors_mutual(des1: np.ndarray, des2: np.ndarray, ratio: float = 0.78) -> Tuple[np.ndarray, np.ndarray]:
    """Performs mutual nearest neighbor matching with Lowe's ratio test."""
    if des1 is None or des2 is None or des1.size == 0 or des2.size == 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)

    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    try:
        matches1 = matcher.knnMatch(des1, des2, k=2)
    except cv2.error:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)
    
    good1 = []
    for m in matches1:
        if len(m) >= 2 and m[0].distance < ratio * m[1].distance:
            good1.append((m[0].queryIdx, m[0].trainIdx))
    
    # To ensure mutual matching, we check if the match is reciprocal
    # We need to find matches in reverse as well
    try:
        matches2 = matcher.knnMatch(des2, des1, k=2)
    except cv2.error:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)

    good2 = []
    for m in matches2:
        if len(m) >= 2 and m[0].distance < ratio * m[1].distance:
            # Note: queryIdx is index in des2, trainIdx is index in des1
            good2.append((m[0].trainIdx, m[0].queryIdx))
    
    mutual = set(good1) & set(good2)
    if not mutual:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)
        
    # Sort to maintain consistency if needed, though sets are unordered
    sorted_mutual = sorted(list(mutual))
    idx1 = np.array([m[0] for m in sorted_mutual], dtype=np.int32)
    idx2 = np.array([m[1] for m in sorted_mutual], dtype=np.int32)
    return idx1, idx2

def build_view_graph(
    images_bgr: List[np.ndarray], 
    intrinsics_list: List[CameraIntrinsics], 
    max_features: int = 3500, 
    ratio: float = 0.78, 
    ransac_thresh: float = 2.5
) -> Tuple[List[dict], List[PairMatch]]:
    """
    Builds the view graph by extracting features and verifying epipolar geometry 
    between all candidate image pairs.
    """
    features_per_image = []
    for img in images_bgr:
        pts, des, colors = extract_rootsift(img, max_features)
        features_per_image.append({'pts': pts, 'des': des, 'colors': colors})
    
    verified_pairs = []
    n = len(images_bgr)
    for i in range(n):
        for j in range(i + 1, n):
            des1 = features_per_image[i]['des']
            des2 = features_per_image[j]['des']
            if des1 is None or des2 is None or des1.size == 0 or des2.size == 0:
                continue
                
            idx1, idx2 = match_descriptors_mutual(des1, des2, ratio)
            # Require a minimum number of matches to attempt epipolar verification
            if len(idx1) < 15:
                continue
            
            pts1 = features_per_image[i]['pts'][idx1]
            pts2 = features_per_image[j]['pts'][idx2]
            
            # Extract intrinsic matrices K1 and K2 from the schema objects
            K1 = intrinsics_list[i].K()
            K2 = intrinsics_list[j].K()
            
            # Signature: verify_epipolar_pair(i, j, pts1, pts2, kp_idx1, kp_idx2, K1, K2, ransac_thresh=2.0)
            pair_match = verify_epipolar_pair(
                i, 
                j,
                pts1,
                pts2,
                idx1,
                idx2,
                K1,
                K2,
                ransac_thresh
            )
            
            if pair_match is not None:
                verified_pairs.append(pair_match)
    
    return features_per_image, verified_pairs
