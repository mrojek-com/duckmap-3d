import numpy as np
from typing import Dict, List, Tuple
from duckmap.geometry.schemas import CameraPose


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Exact Umeyama (1991) closed-form least-squares Sim(3) alignment."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape[0] < 3 or dst.shape[0] < 3:
        raise ValueError("At least 3 points are required for Umeyama alignment.")

    src_center = src.mean(axis=0)
    dst_center = dst.mean(axis=0)

    src_centered = src - src_center
    dst_centered = dst - dst_center

    H = np.dot(src_centered.T, dst_centered) / src_centered.shape[0]
    U, S, Vt = np.linalg.svd(H)

    d = np.ones(3, dtype=np.float64)
    if np.linalg.det(np.dot(Vt.T, U.T)) < 0:
        d[2] = -1.0

    R_mat = np.dot(Vt.T, np.dot(np.diag(d), U.T))

    var_src = float(np.sum(np.square(src_centered)) / src_centered.shape[0])
    if var_src < 1e-12:
        scale = 1.0
    else:
        scale = float(np.sum(S * d) / var_src)

    t = dst_center - scale * np.dot(R_mat, src_center)
    return scale, R_mat, t


def rotation_angle_error_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    """Exact geodesic SO(3) angle error in degrees."""
    trace_value = np.trace(np.dot(R1.T, R2))
    angle = np.arccos(np.clip((trace_value - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(angle))


def evaluate_reconstruction_against_gt(
    est_poses: Dict[str, CameraPose],
    gt_poses: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, float]:
    """Evaluate reconstruction against ground truth via exact Sim(3) alignment."""
    common_names = sorted(set(est_poses.keys()).intersection(gt_poses.keys()))
    if len(common_names) < 2:
        return {
            "num_matched": len(common_names),
            "mean_rot_err_deg": 180.0,
            "max_rot_err_deg": 180.0,
            "mean_pos_err": 0.0,
            "rel_pos_err_pct": 100.0,
            "scale": 1.0,
        }

    C_est = np.array([est_poses[name].center for name in common_names], dtype=np.float64)
    R_gts = [np.asarray(gt_poses[name][0], dtype=np.float64) for name in common_names]
    t_gts = [np.asarray(gt_poses[name][1], dtype=np.float64).ravel() for name in common_names]
    # Exact ground-truth camera center: C_gt = -R_gt^T @ t_gt
    C_gt = np.array([-Rg.T @ tg for Rg, tg in zip(R_gts, t_gts)], dtype=np.float64)

    s, R_align, _ = umeyama_sim3(C_est, C_gt)

    # Optimal SO(3) rotation from camera orientations resolves planar-arc 180° flip ambiguity:
    # R_gt ≈ R_est @ R_align^T  =>  R_align ≈ R_gt^T @ R_est
    M_rot = sum(Rg.T @ est_poses[name].R for name, Rg in zip(common_names, R_gts))
    Ur, _, Vtr = np.linalg.svd(M_rot)
    dr = np.ones(3, dtype=np.float64)
    if np.linalg.det(Ur @ Vtr) < 0:
        dr[2] = -1.0
    R_from_orient = Ur @ np.diag(dr) @ Vtr

    def eval_with_R(R_cand: np.ndarray):
        src_c = C_est - C_est.mean(axis=0)
        dst_c = C_gt - C_gt.mean(axis=0)
        rot_src = (R_cand @ src_c.T).T
        denom = float(np.sum(src_c ** 2))
        s_c = float(np.sum(rot_src * dst_c) / denom) if denom > 1e-12 else 1.0
        s_c = max(s_c, 1e-6)
        t_c = C_gt.mean(axis=0) - s_c * (R_cand @ C_est.mean(axis=0))
        C_al = s_c * (R_cand @ C_est.T).T + t_c
        R_al = [est_poses[name].R @ R_cand.T for name in common_names]
        r_errs = np.array([rotation_angle_error_deg(Re, Rg) for Re, Rg in zip(R_al, R_gts)])
        p_errs = np.linalg.norm(C_al - C_gt, axis=1)
        return s_c, r_errs, p_errs

    s1, r_err1, p_err1 = eval_with_R(R_align)
    s2, r_err2, p_err2 = eval_with_R(R_from_orient)
    if np.mean(r_err2) < np.mean(r_err1) and np.mean(p_err2) <= np.mean(p_err1) * 1.5 + 1e-3:
        s, rot_errors, pos_errors = s2, r_err2, p_err2
    else:
        s, rot_errors, pos_errors = s1, r_err1, p_err1

    mean_rot_err_deg = float(np.mean(rot_errors))
    max_rot_err_deg = float(np.max(rot_errors))
    mean_pos_err = float(np.mean(pos_errors))
    gt_radius = float(np.max(np.linalg.norm(C_gt - C_gt.mean(axis=0), axis=1)))
    if gt_radius < 1e-6:
        gt_radius = float(np.max(np.linalg.norm(C_gt, axis=1)))
    rel_pos_err_pct = float(mean_pos_err / gt_radius * 100.0) if gt_radius > 1e-6 else 0.0

    return {
        "num_matched": len(common_names),
        "mean_rot_err_deg": mean_rot_err_deg,
        "max_rot_err_deg": max_rot_err_deg,
        "mean_pos_err": mean_pos_err,
        "rel_pos_err_pct": rel_pos_err_pct,
        "scale": float(s),
    }


def align_world_to_gravity_and_scale(
    cameras: List[CameraPose],
    points3d: np.ndarray,
) -> Tuple[List[CameraPose], np.ndarray, np.ndarray]:
    """Align world to gravity (+Y up) and canonical metric scale while strictly preserving 2D projections."""
    up_vectors = []
    for camera in cameras:
        if camera.registered:
            up_vec = -camera.R.T @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
            up_vectors.append(up_vec)

    if len(up_vectors) == 0:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        world_up = np.mean(up_vectors, axis=0)
        world_up /= (np.linalg.norm(world_up) + 1e-9)

    y_axis = world_up
    z_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(np.dot(y_axis, z_ref)) > 0.99:
        z_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    x_axis = np.cross(y_axis, z_ref)
    x_axis /= (np.linalg.norm(x_axis) + 1e-9)
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= (np.linalg.norm(z_axis) + 1e-9)

    # Right-handed rotation mapping world_up -> [0, 1, 0]^T
    R_world = np.vstack([x_axis, y_axis, z_axis])
    if np.linalg.det(R_world) < 0:
        z_axis = -z_axis
        R_world = np.vstack([x_axis, y_axis, z_axis])

    median_point = np.median(points3d, axis=0)
    norms = np.linalg.norm(points3d - median_point, axis=1)
    if len(norms) > 0 and np.percentile(norms, 95) > 1e-6:
        scale = float(20.0 / np.percentile(norms, 95))
    else:
        scale = 1.0

    t_shift = -scale * (R_world @ median_point)

    aligned_cameras = []
    for camera in cameras:
        # Exact projection invariance: R_new @ X_new + t_new = scale * (R @ X + t)
        R_new = camera.R @ R_world.T
        t_new = scale * camera.t - R_new @ t_shift
        aligned_cameras.append(
            CameraPose(
                image_id=camera.image_id,
                name=camera.name,
                R=R_new,
                t=t_new.astype(np.float64).flatten(),
                intrinsics=camera.intrinsics,
                registered=camera.registered,
                mean_reproj_error=camera.mean_reproj_error,
            )
        )

    aligned_points3d = scale * (R_world @ points3d.T).T + t_shift

    transform_4x4 = np.eye(4, dtype=np.float64)
    transform_4x4[:3, :3] = scale * R_world
    transform_4x4[:3, 3] = t_shift
    return aligned_cameras, aligned_points3d, transform_4x4
