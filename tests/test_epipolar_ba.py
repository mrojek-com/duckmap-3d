"""Outside Judge Tests T03 & T04: Epipolar Geometry, Pose Recovery, Sparse BA & Alignment."""

import cv2
import numpy as np

from duckmap.geometry.schemas import CameraIntrinsics, CameraPose, Track3D
from duckmap.geometry.calibration import project_points
from duckmap.geometry.epipolar import (
    verify_epipolar_pair,
    recover_relative_pose,
    compute_sampson_error,
)
from duckmap.geometry.bundle_adjustment import run_bundle_adjustment
from duckmap.geometry.alignment import (
    align_world_to_gravity_and_scale,
    rotation_angle_error_deg,
)


def _look_at_opencv(center: np.ndarray, target: np.ndarray, world_up=np.array([0.0, 1.0, 0.0])):
    """Builds OpenCV world-to-camera (R, t) where +Z looks at target and +Y points down."""
    fwd = target - center
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, world_up)
    right = right / np.linalg.norm(right)
    down = np.cross(fwd, right)
    down = down / np.linalg.norm(down)
    R = np.vstack([right, down, fwd])
    t = -R @ center
    return R, t


def _generate_wedge_3d_points(n_per_wall: int = 80, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    half = np.radians(12.5)
    u1 = rng.uniform(0.5, 16.0, n_per_wall)
    v1 = rng.uniform(1.0, 22.0, n_per_wall)
    w1 = np.stack([-u1 * np.sin(half), v1, -u1 * np.cos(half)], axis=1)

    u2 = rng.uniform(0.5, 16.0, n_per_wall)
    v2 = rng.uniform(1.0, 22.0, n_per_wall)
    w2 = np.stack([u2 * np.sin(half), v2, -u2 * np.cos(half)], axis=1)
    return np.vstack([w1, w2])


def test_t03_epipolar_essential_and_pose_recovery():
    """T03: Essential matrix rank-2/equal-singular-values, Sampson error, R/t recovery & cheirality."""
    rng = np.random.default_rng(101)
    intr = CameraIntrinsics(800, 600, 750.0, 750.0, 400.0, 300.0)
    K = intr.K()

    pts3d = _generate_wedge_3d_points(80, seed=10)
    target = np.array([0.0, 11.0, -5.0])
    R1, t1 = _look_at_opencv(np.array([-6.0, 4.0, 24.0]), target)
    R2, t2 = _look_at_opencv(np.array([6.0, 4.5, 24.0]), target)

    uv1, z1 = project_points(pts3d, R1, t1, intr)
    uv2, z2 = project_points(pts3d, R2, t2, intr)
    assert np.all(z1 > 0) and np.all(z2 > 0)

    pts1 = uv1 + rng.normal(0.0, 0.15, uv1.shape)
    pts2 = uv2 + rng.normal(0.0, 0.15, uv2.shape)
    kp_idx = np.arange(len(pts1), dtype=np.int32)

    pm = verify_epipolar_pair(0, 1, pts1, pts2, kp_idx, kp_idx, K, K, ransac_thresh=2.0)
    assert pm is not None, "verify_epipolar_pair returned None on clean synthetic pair"
    assert pm.E is not None and pm.F is not None

    # Essential matrix algebraic invariants
    det_e = abs(float(np.linalg.det(pm.E)))
    s = np.linalg.svd(pm.E, compute_uv=False)
    assert det_e < 1e-4, f"det(E)={det_e} not ~0"
    assert 0.99 <= (s[0] / s[1]) <= 1.01, f"Essential singular values not equal: {s}"
    assert pm.sampson_error < 0.6, f"Mean Sampson error {pm.sampson_error:.3f}px >= 0.6px"

    inl = pm.inlier_mask.astype(bool)
    assert int(inl.sum()) >= 120

    R_rec, t_rec, tri_pts, valid = recover_relative_pose(pm.E, pts1[inl], pts2[inl], K, K)

    # Ground truth relative pose from cam1 to cam2
    R_gt = R2 @ R1.T
    t_gt = t2 - R_gt @ t1
    t_gt_unit = t_gt / np.linalg.norm(t_gt)
    t_rec_unit = t_rec / (np.linalg.norm(t_rec) + 1e-12)

    rot_err = rotation_angle_error_deg(R_rec, R_gt)
    t_err = float(np.degrees(np.arccos(np.clip(np.dot(t_rec_unit, t_gt_unit), -1.0, 1.0))))
    assert rot_err < 0.8, f"Relative rotation error {rot_err:.3f} deg >= 0.8 deg"
    assert t_err < 1.5, f"Relative translation direction error {t_err:.3f} deg >= 1.5 deg"

    # Cheirality: all valid triangulated points must have strictly positive depth in both cameras
    assert int(valid.sum()) >= 100
    pts_v = tri_pts[valid]
    z_c1 = pts_v[:, 2]
    z_c2 = ((R_rec @ pts_v.T).T + t_rec)[:, 2]
    assert np.all(z_c1 > 0) and np.all(z_c2 > 0), "Cheirality violated!"


def test_t04_sparse_bundle_adjustment_convergence():
    """T04: Sparse LM Bundle Adjustment reduces reprojection RMSE >90% and recovers k1."""
    rng = np.random.default_rng(202)
    num_cams = 8
    true_k1, true_k2 = -0.15, 0.04
    pts3d_gt = _generate_wedge_3d_points(65, seed=22)  # 130 3D points
    target = np.array([0.0, 11.0, -5.0])

    # Create GT cameras along an arc
    gt_cameras = {}
    for i in range(num_cams):
        az = np.radians(-35.0 + 70.0 * i / (num_cams - 1))
        center = np.array([24.0 * np.sin(az), 3.0 + 1.5 * np.sin(i), 24.0 * np.cos(az)])
        R, t = _look_at_opencv(center, target)
        intr = CameraIntrinsics(800, 600, 720.0, 720.0, 400.0, 300.0, k1=true_k1, k2=true_k2)
        gt_cameras[i] = CameraPose(i, f"cam_{i}", R, t, intr)

    # Project observations (with tiny 0.05 px measurement noise)
    tracks = []
    for tid, X in enumerate(pts3d_gt):
        obs = {}
        for cid, cam in gt_cameras.items():
            uv, z = project_points(X.reshape(1, 3), cam.R, cam.t, cam.intrinsics)
            u, v = float(uv[0, 0]), float(uv[0, 1])
            if z[0] > 0.5 and 10 <= u <= 790 and 10 <= v <= 590:
                u += float(rng.normal(0, 0.05))
                v += float(rng.normal(0, 0.05))
                obs[cid] = (tid, u, v)
        if len(obs) >= 3:
            # Perturb 3D point
            X_noisy = X + rng.normal(0, 0.12, size=3)
            tracks.append(Track3D(tid, X_noisy, np.array([180, 170, 160], dtype=np.uint8), obs))

    assert len(tracks) >= 100

    # Perturb cameras (keep cam 0 extrinsics fixed as gauge anchor; perturb k1 on all cams)
    noisy_cameras = {}
    for cid, cam in gt_cameras.items():
        if cid == 0:
            R_n, t_n = cam.R.copy(), cam.t.copy()
        else:
            drot = rng.normal(0, np.radians(1.5), size=3)
            dR, _ = cv2.Rodrigues(drot)
            R_n = dR @ cam.R
            t_n = cam.t + rng.normal(0, 0.12, size=3)
        intr_n = CameraIntrinsics(
            cam.intrinsics.width, cam.intrinsics.height,
            cam.intrinsics.fx * 1.03, cam.intrinsics.fy * 1.03,
            cam.intrinsics.cx, cam.intrinsics.cy,
            k1=true_k1 + 0.06, k2=0.0,
        )
        noisy_cameras[cid] = CameraPose(cid, cam.name, R_n, t_n, intr_n)

    opt_cams, opt_tracks, stats = run_bundle_adjustment(
        noisy_cameras, tracks, optimize_intrinsics=True, max_nfev=80
    )

    assert stats["rmse_before_px"] > 5.0, f"Expected large initial perturbation error, got {stats['rmse_before_px']}"
    assert stats["rmse_after_px"] < 0.35, f"BA failed to converge: rmse_after={stats['rmse_after_px']:.3f}px"
    assert stats["rmse_after_px"] < 0.1 * stats["rmse_before_px"], "BA did not reduce RMSE by >90%"

    est_k1_med = float(np.median([c.intrinsics.k1 for c in opt_cams.values()]))
    assert abs(est_k1_med - true_k1) < 0.035, f"Recovered k1={est_k1_med:.4f} far from true {true_k1}"


def test_alignment_projection_invariance():
    """Verify gravity/scale Sim(3) world alignment preserves 2D pixel projections to <1e-4 px."""
    pts3d = _generate_wedge_3d_points(40, seed=5)
    target = np.array([0.0, 10.0, -5.0])
    # Tilted world-up to force non-trivial alignment rotation
    tilted_up = np.array([0.3, 0.92, 0.25])
    tilted_up /= np.linalg.norm(tilted_up)
    cams = []
    for i in range(4):
        az = np.radians(-20 + 15 * i)
        c = np.array([20 * np.sin(az), 4.0, 20 * np.cos(az)])
        R, t = _look_at_opencv(c, target, world_up=tilted_up)
        intr = CameraIntrinsics(800, 600, 700.0, 700.0, 400.0, 300.0, k1=-0.1, k2=0.02)
        cams.append(CameraPose(i, f"c{i}", R, t, intr))

    proj_before = [project_points(pts3d, c.R, c.t, c.intrinsics)[0] for c in cams]
    aligned_cams, aligned_pts, T = align_world_to_gravity_and_scale(cams, pts3d)
    assert T.shape == (4, 4)

    for i, c in enumerate(aligned_cams):
        proj_after, depths = project_points(aligned_pts, c.R, c.t, c.intrinsics)
        assert np.all(depths > 0)
        max_diff = float(np.max(np.linalg.norm(proj_after - proj_before[i], axis=1)))
        assert max_diff < 1e-4, f"Alignment broke projection invariance on cam {i}: {max_diff:.6f}px"
