import cv2
import numpy as np
from typing import Optional, Tuple, List

from duckmap.geometry.schemas import PairMatch


def compute_sampson_error(F: np.ndarray, pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """Computes the Sampson distance for each pair of points."""
    x1_h = np.hstack([pts1, np.ones((pts1.shape[0], 1), dtype=pts1.dtype)])
    x2_h = np.hstack([pts2, np.ones((pts2.shape[0], 1), dtype=pts2.dtype)])

    Fx1 = F @ x1_h.T
    FTx2 = F.T @ x2_h.T

    num = (x2_h * Fx1.T).sum(axis=1)**2
    den = Fx1[0]**2 + Fx1[1]**2 + FTx2[0]**2 + FTx2[1]**2 + 1e-12

    return np.sqrt(num / den)


def enforce_essential_constraints(E: np.ndarray) -> np.ndarray:
    """Enforces the essential matrix constraints."""
    U, S, Vt = np.linalg.svd(E)
    s = 0.5 * (S[0] + S[1])
    S = np.diag([s, s, 0])
    E = U @ S @ Vt
    if np.linalg.det(U @ Vt) < 0:
        E = -E
    return E


def triangulate_two_view(P1: np.ndarray, P2: np.ndarray, pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """Triangulates points from two views."""
    pts4d = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
    pts3d = pts4d[:3] / (pts4d[3] + 1e-12)
    return pts3d.T


def compute_parallax_angles(pts3d: np.ndarray, c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    """Computes the parallax angles between rays."""
    # FIX: Use row broadcasting (1, 3) for subtraction from (N, 3) pts3d
    v1 = pts3d - c1.reshape(1, 3)
    v2 = pts3d - c2.reshape(1, 3)
    norms = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
    norms[norms < 1e-9] = 1e-9
    cos_angles = np.sum(v1 * v2, axis=1) / norms
    angles = np.degrees(np.arccos(np.clip(cos_angles, -1.0, 1.0)))
    return angles


def verify_epipolar_pair(i: int, j: int, pts1: np.ndarray, pts2: np.ndarray, kp_idx1: np.ndarray, kp_idx2: np.ndarray, K1: np.ndarray, K2: np.ndarray, ransac_thresh: float = 2.0) -> Optional[PairMatch]:
    """Verifies an epipolar pair and returns a PairMatch object."""
    if len(pts1) < 8:
        return None

    F, mask_f = cv2.findFundamentalMat(pts1, pts2, cv2.USAC_MAGSAC, ransac_thresh, 0.999, 5000)
    if F is None or np.sum(mask_f) < 8:
        F, mask_f = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, ransac_thresh, 0.999, 5000)

    if F is None or np.sum(mask_f) < 8:
        return None

    H, mask_h = cv2.findHomography(pts1, pts2, cv2.USAC_MAGSAC, ransac_thresh * 1.5)
    if H is None:
        H, mask_h = cv2.findHomography(pts1, pts2, cv2.RANSAC, ransac_thresh * 1.5)

    inl_f = np.sum(mask_f)
    inl_h = np.sum(mask_h) if mask_h is not None else 0
    h_ratio = inl_h / max(1, inl_h + inl_f)

    # FIX: Normalized coordinates MUST multiply by inv(K) and pass 2D (N, 2) float64
    pts1_n = (np.linalg.inv(K1) @ np.hstack([pts1, np.ones((pts1.shape[0], 1))]).T).T
    pts2_n = (np.linalg.inv(K2) @ np.hstack([pts2, np.ones((pts2.shape[0], 1))]).T).T
    
    # Ensure they are 2D float64 for findEssentialMat
    pts1_n_2d = pts1_n[:, :2].astype(np.float64)
    pts2_n_2d = pts2_n[:, :2].astype(np.float64)

    f_avg = np.mean(np.linalg.norm(K1[:2, :2], axis=0))
    E, mask_e = cv2.findEssentialMat(pts1_n_2d, pts2_n_2d, cameraMatrix=np.eye(3), method=cv2.USAC_MAGSAC, prob=0.999, threshold=ransac_thresh / f_avg)
    
    if E is None:
        E = enforce_essential_constraints(K2.T @ F @ K1)
    else:
        # FIX: Always enforce constraints and normalize before storing
        E = enforce_essential_constraints(E)
        E /= (np.linalg.norm(E) + 1e-12)

    R, t, pts3d, valid_mask = recover_relative_pose(E, pts1, pts2, K1, K2)

    if valid_mask is None or np.sum(valid_mask) == 0:
        median_parallax_deg = 0.0
    else:
        c1 = np.zeros((3, 1))
        c2 = -R.T @ t.reshape(3, 1)
        median_parallax_deg = np.median(compute_parallax_angles(pts3d[valid_mask], c1, c2))

    sampson_err_vals = compute_sampson_error(F, pts1, pts2)
    mask_f_bool = mask_f.astype(bool).flatten()
    sampson_error = sampson_err_vals[mask_f_bool].mean() if np.sum(mask_f_bool) > 0 else 0.0

    return PairMatch(
        i=i, j=j, pts1=pts1, pts2=pts2, kp_idx1=kp_idx1, kp_idx2=kp_idx2,
        F=F, E=E, H=H, inlier_mask=mask_f_bool,
        sampson_error=float(sampson_error), h_ratio=float(h_ratio),
        median_parallax_deg=float(median_parallax_deg)
    )


def recover_relative_pose(E: np.ndarray, pts1: np.ndarray, pts2: np.ndarray, K1: np.ndarray, K2: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Recovers the relative pose from the essential matrix."""
    E = enforce_essential_constraints(E)
    # Decompose E into 4 possible R, t combinations
    # cv2.decomposeEssentialMat returns (R1, R2, t) where t is a single vector
    # The four candidates are (R1, t), (R1, -t), (R2, t), (R2, -t)
    # However, OpenCV's decomposeEssentialMat actually returns 4 sets of (R, t) if you use the right logic.
    # Let's manually handle the decomposition to be safe and robust.
    U, S, Vt = np.linalg.svd(E)
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    
    # One possible R is U @ W @ Vt
    R_base = U @ W @ Vt
    # The translation vector t can be any of the columns of U (or -U)
    t_base = U[:, 2]

    # We'll test all combinations of signs for the singular values and rotation/translation
    # But standard practice is to use cv2.decomposeEssentialMat which returns R1, R2, t
    res = cv2.decomposeEssentialMat(E)
    R_list = [res[0], res[1]]
    t_vec = res[2].reshape(3, 1)
    candidates = [(R_list[0], t_vec), (R_list[0], -t_vec), (R_list[1], t_vec), (R_list[1], -t_vec)]

    P1 = K1 @ np.hstack([np.eye(3), np.zeros((3, 1))])
    best_inliers = -1
    best_R = np.eye(3)
    best_t = np.zeros((3,), dtype=np.float64)
    best_pts3d = np.zeros((len(pts1), 3))
    best_valid_mask = np.zeros(len(pts1), dtype=bool)

    for Ri, ti in candidates:
        ti_vec = ti.reshape(3, 1)
        P2 = K2 @ np.hstack([Ri, ti_vec])
        pts3d = triangulate_two_view(P1, P2, pts1, pts2)

        # Check depth for both cameras
        z1 = pts3d[:, 2]
        z2 = (Ri @ pts3d.T + ti_vec)[2, :]

        valid_mask = (z1 > 1e-4) & (z2 > 1e-4)

        if np.any(valid_mask):
            pts3d_v = pts3d[valid_mask].T
            p1_h = K1 @ pts3d_v
            p2_h = K2 @ (Ri @ pts3d_v + ti_vec)

            p1_u = p1_h[0, :] / (p1_h[2, :] + 1e-9)
            p1_v = p1_h[1, :] / (p1_h[2, :] + 1e-9)
            p2_u = p2_h[0, :] / (p2_h[2, :] + 1e-9)
            p2_v = p2_h[1, :] / (p2_h[2, :] + 1e-9)

            err1 = np.linalg.norm(np.stack([p1_u, p1_v], axis=1) - pts1[valid_mask], axis=1)
            err2 = np.linalg.norm(np.stack([p2_u, p2_v], axis=1) - pts2[valid_mask], axis=1)

            total_err = err1 + err2
            refined_mask = valid_mask.copy()
            # FIX: Ensure indexing is correct for boolean mask assignment
            indices_to_remove = np.where(total_err > 5.0)[0]
            if len(indices_to_remove) > 0:
                actual_indices = np.where(valid_mask)[0][indices_to_remove]
                refined_mask[actual_indices] = False

            inliers = np.sum(refined_mask)
            if inliers > best_inliers:
                best_inliers = inliers
                best_R = Ri
                best_t = ti_vec.flatten().astype(np.float64)
                best_pts3d = pts3d
                best_valid_mask = refined_mask

    return best_R, best_t, best_pts3d, best_valid_mask


def select_seed_pair(pairs: List[PairMatch], min_inliers: int = 20) -> Optional[PairMatch]:
    """
    Selects the optimal wide-baseline, high-inlier, non-planar seed pair (P0-14 fix).
    Inside the 4.0-50.0 deg parallax & h_ratio < 0.78 gate, maximizes epipolar geometric
    quality: inliers * (1 - h_ratio) / (1 + sampson_error).
    """
    eligible = [p for p in pairs if int(np.sum(p.inlier_mask)) >= min_inliers]
    if not eligible:
        return None

    def quality_score(p: PairMatch) -> float:
        inliers = float(np.sum(p.inlier_mask))
        non_planar = max(0.05, 1.0 - float(p.h_ratio))
        sampson = max(0.0, float(p.sampson_error))
        return inliers * non_planar / (1.0 + sampson)

    def fallback_score(p: PairMatch) -> float:
        inliers = float(np.sum(p.inlier_mask))
        par_rad = np.radians(min(max(float(p.median_parallax_deg), 0.1), 45.0))
        return inliers * float(np.sin(par_rad)) * max(0.05, 1.0 - float(p.h_ratio))

    good = [p for p in eligible if 4.0 <= p.median_parallax_deg <= 50.0 and p.h_ratio < 0.78]
    if good:
        return max(good, key=quality_score)
    return max(eligible, key=fallback_score)
