from __future__ import annotations

import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy import sparse
from typing import Dict, List, Optional, Tuple

from duckmap.geometry.schemas import CameraIntrinsics, CameraPose, Track3D
from duckmap.geometry.calibration import project_points as calib_project_points


def get_reproj_error(cam: CameraPose, xyz_vec: np.ndarray, obs_uv: np.ndarray) -> Tuple[float, float]:
    """Calculates Euclidean reprojection error in pixels and camera depth."""
    pts_proj, depths = calib_project_points(
        np.asarray(xyz_vec, dtype=np.float64).reshape(1, 3),
        cam.R,
        cam.t.ravel(),
        cam.intrinsics,
    )
    err = float(np.linalg.norm(pts_proj[0] - obs_uv))
    return err, float(depths[0])


def run_bundle_adjustment(
    cameras: Dict[int, CameraPose],
    tracks: List[Track3D],
    optimize_intrinsics: bool = True,
    max_nfev: int = 250,
    fix_first_two_scale: bool = True,
    share_intrinsics_by_resolution: bool = True,
    optimize_fx: Optional[bool] = None,
    optimize_k1: Optional[bool] = None,
    optimize_k2: Optional[bool] = None,
    fx_priors: Optional[Dict[Tuple[int, int], float]] = None,
) -> Tuple[Dict[int, CameraPose], List[Track3D], dict]:
    """
    Global Sparse Non-Linear Bundle Adjustment with COLMAP-style Sensor-Group Shared Intrinsics
    and True Free-Parameter Gauge Elimination.

    Instead of pinning gauge variables with degenerate ±1e-7 box bounds (which degrades TRF
    step scaling and stalls convergence), fixed gauge parameters (camera 0 pose, camera 1
    dominant translation component, and disabled intrinsic parameters) are excluded from the
    optimization vector via `free_indices`.
    """
    opt_fx = optimize_intrinsics if optimize_fx is None else optimize_fx
    opt_k1 = optimize_intrinsics if optimize_k1 is None else optimize_k1
    opt_k2 = optimize_intrinsics if optimize_k2 is None else optimize_k2
    any_intr_opt = opt_fx or opt_k1 or opt_k2

    cam_ids = sorted(cameras.keys())
    num_cams = len(cam_ids)
    cam_id_to_local = {cid: i for i, cid in enumerate(cam_ids)}

    valid_tracks = []
    for t in tracks:
        obs_in_set = [(cid, val) for cid, val in t.observations.items() if cid in cameras]
        if len(obs_in_set) >= 2:
            valid_tracks.append((t, obs_in_set))

    num_tracks = len(valid_tracks)
    if num_cams == 0 or num_tracks == 0:
        return cameras, tracks, {
            "success": False,
            "status": 0,
            "message": "empty input",
            "rmse_before_px": 0.0,
            "rmse_after_px": 0.0,
            "num_obs": 0,
            "nfev": 0,
        }

    # Build sensor-resolution intrinsic groups
    group_keys: List[Tuple] = []
    cam_group_idx = np.zeros(num_cams, dtype=np.int32)
    group_to_cams: Dict[int, List[int]] = {}
    for i, cid in enumerate(cam_ids):
        intr = cameras[cid].intrinsics
        key = (intr.width, intr.height) if share_intrinsics_by_resolution else (cid,)
        if key not in group_keys:
            group_keys.append(key)
        gid = group_keys.index(key)
        cam_group_idx[i] = gid
        group_to_cams.setdefault(gid, []).append(i)

    num_groups = len(group_keys)
    intr_offset = num_cams * 6
    pts_offset = intr_offset + num_groups * 3
    num_full_params = pts_offset + num_tracks * 3

    full_x0 = np.zeros(num_full_params, dtype=np.float64)
    cam_cx = np.zeros(num_cams, dtype=np.float64)
    cam_cy = np.zeros(num_cams, dtype=np.float64)
    cam_aspect = np.ones(num_cams, dtype=np.float64)
    group_max_dim = np.zeros(num_groups, dtype=np.float64)
    group_fx_prior = np.zeros(num_groups, dtype=np.float64)

    for i, cid in enumerate(cam_ids):
        cam = cameras[cid]
        intr = cam.intrinsics
        cam_cx[i] = intr.cx
        cam_cy[i] = intr.cy
        cam_aspect[i] = intr.fy / max(intr.fx, 1e-6)
        rvec, _ = cv2.Rodrigues(cam.R)
        full_x0[i * 6 : i * 6 + 3] = rvec.ravel()
        full_x0[i * 6 + 3 : i * 6 + 6] = cam.t.astype(np.float64).ravel()

    for gid in range(num_groups):
        member_cams = [cameras[cam_ids[i]].intrinsics for i in group_to_cams[gid]]
        group_max_dim[gid] = float(max(member_cams[0].width, member_cams[0].height))
        fx_med = float(np.median([m.fx for m in member_cams]))
        full_x0[intr_offset + gid * 3 + 0] = fx_med
        full_x0[intr_offset + gid * 3 + 1] = float(np.median([m.k1 for m in member_cams]))
        full_x0[intr_offset + gid * 3 + 2] = float(np.median([m.k2 for m in member_cams]))
        res_key = (member_cams[0].width, member_cams[0].height)
        if fx_priors and res_key in fx_priors:
            group_fx_prior[gid] = float(fx_priors[res_key])
        else:
            group_fx_prior[gid] = fx_med

    obs_cam_local = []
    obs_track_local = []
    obs_uv = []
    for j, (track, obs_list) in enumerate(valid_tracks):
        full_x0[pts_offset + j * 3 : pts_offset + j * 3 + 3] = track.xyz.astype(np.float64)
        for cid, (_, u, v) in obs_list:
            obs_cam_local.append(cam_id_to_local[cid])
            obs_track_local.append(j)
            obs_uv.append([u, v])

    obs_cam_local = np.array(obs_cam_local, dtype=np.int32)
    obs_track_local = np.array(obs_track_local, dtype=np.int32)
    obs_uv = np.array(obs_uv, dtype=np.float64)
    cam_obs_indices = [np.where(obs_cam_local == c)[0] for c in range(num_cams)]

    # True gauge elimination: mark fixed parameters so TRF only solves free variables
    fixed_mask = np.zeros(num_full_params, dtype=bool)
    fixed_mask[0:6] = True  # Camera 0 extrinsics fix 6-DOF Euclidean gauge
    if fix_first_two_scale and num_cams > 1:
        t1 = full_x0[6 + 3 : 6 + 6]
        dom = int(np.argmax(np.abs(t1)))
        if abs(t1[dom]) > 1e-4:
            fixed_mask[6 + 3 + dom] = True  # 1-DOF scale gauge

    for gid in range(num_groups):
        base = intr_offset + gid * 3
        if not opt_fx:
            fixed_mask[base + 0] = True
        if not opt_k1:
            fixed_mask[base + 1] = True
        if not opt_k2:
            fixed_mask[base + 2] = True

    free_indices = np.where(~fixed_mask)[0]
    full_to_free = np.full(num_full_params, -1, dtype=np.int32)
    full_to_free[free_indices] = np.arange(len(free_indices), dtype=np.int32)

    n_obs = len(obs_uv)
    n_reg = num_groups * 3 if any_intr_opt else 0
    n_res = n_obs * 2 + n_reg

    def residuals_func(x_free: np.ndarray) -> np.ndarray:
        params = full_x0.copy()
        params[free_indices] = x_free

        ext_p = params[:intr_offset].reshape((num_cams, 6))
        intr_p = params[intr_offset:pts_offset].reshape((num_groups, 3))
        pts_p = params[pts_offset:].reshape((num_tracks, 3))

        out = np.zeros(n_res, dtype=np.float64)
        res = out[: n_obs * 2].reshape((n_obs, 2))
        for c_local in range(num_cams):
            idxs = cam_obs_indices[c_local]
            if len(idxs) == 0:
                continue
            R_mat, _ = cv2.Rodrigues(ext_p[c_local, 0:3])
            tvec = ext_p[c_local, 3:6]
            gid = cam_group_idx[c_local]
            fx = intr_p[gid, 0]
            fy = fx * cam_aspect[c_local]
            k1 = intr_p[gid, 1]
            k2 = intr_p[gid, 2]

            xyz = pts_p[obs_track_local[idxs]]
            X_c = (xyz @ R_mat.T) + tvec
            z = np.where(X_c[:, 2] > 1e-4, X_c[:, 2], 1e-4)
            x_n = X_c[:, 0] / z
            y_n = X_c[:, 1] / z
            r2 = x_n * x_n + y_n * y_n
            radial = 1.0 + k1 * r2 + k2 * (r2 * r2)
            u_proj = fx * (x_n * radial) + cam_cx[c_local]
            v_proj = fy * (y_n * radial) + cam_cy[c_local]

            res[idxs, 0] = u_proj - obs_uv[idxs, 0]
            res[idxs, 1] = v_proj - obs_uv[idxs, 1]

        if any_intr_opt:
            # Mild COLMAP/OpenSfM intrinsic regularizer breaking planar focal/distortion collinearity
            for gid in range(num_groups):
                base_r = n_obs * 2 + gid * 3
                out[base_r + 0] = 6.0 * (intr_p[gid, 0] - group_fx_prior[gid]) / max(group_fx_prior[gid], 1.0)
                out[base_r + 1] = 1.0 * intr_p[gid, 1]
                out[base_r + 2] = 4.0 * intr_p[gid, 2]
        return out

    # Exact block-sparse Jacobian sparsity over free variables only
    A = sparse.lil_matrix((n_res, len(free_indices)), dtype=np.int8)
    for idx in range(n_obs):
        c_loc = int(obs_cam_local[idx])
        g_loc = int(cam_group_idx[c_loc])
        t_loc = int(obs_track_local[idx])
        r0, r1 = 2 * idx, 2 * idx + 1

        for fp in range(c_loc * 6, c_loc * 6 + 6):
            fi = int(full_to_free[fp])
            if fi >= 0:
                A[r0, fi] = 1
                A[r1, fi] = 1
        if any_intr_opt:
            for fp in range(intr_offset + g_loc * 3, intr_offset + g_loc * 3 + 3):
                fi = int(full_to_free[fp])
                if fi >= 0:
                    A[r0, fi] = 1
                    A[r1, fi] = 1
        for fp in range(pts_offset + t_loc * 3, pts_offset + t_loc * 3 + 3):
            fi = int(full_to_free[fp])
            if fi >= 0:
                A[r0, fi] = 1
                A[r1, fi] = 1

    if any_intr_opt:
        for gid in range(num_groups):
            for offset_k in range(3):
                fi = int(full_to_free[intr_offset + gid * 3 + offset_k])
                if fi >= 0:
                    A[n_obs * 2 + gid * 3 + offset_k, fi] = 1

    lower = np.full(len(free_indices), -np.inf, dtype=np.float64)
    upper = np.full(len(free_indices), np.inf, dtype=np.float64)
    for gid in range(num_groups):
        base = intr_offset + gid * 3
        md = group_max_dim[gid]
        fi_f = int(full_to_free[base + 0])
        if fi_f >= 0:
            lower[fi_f] = 0.45 * md
            upper[fi_f] = 3.2 * md
        fi_k1 = int(full_to_free[base + 1])
        if fi_k1 >= 0:
            lower[fi_k1] = -0.55
            upper[fi_k1] = 0.55
        fi_k2 = int(full_to_free[base + 2])
        if fi_k2 >= 0:
            lower[fi_k2] = -0.40
            upper[fi_k2] = 0.40

    x0_free = full_x0[free_indices].copy()
    # Guard against EXIF telephoto/ultra-wide initial values falling outside TRF bounds (P1-R3-3)
    finite_lo = np.isfinite(lower)
    finite_hi = np.isfinite(upper)
    x0_free[finite_lo] = np.maximum(x0_free[finite_lo], lower[finite_lo] + 1e-6)
    x0_free[finite_hi] = np.minimum(x0_free[finite_hi], upper[finite_hi] - 1e-6)
    pre_res = residuals_func(x0_free)[: n_obs * 2].reshape(-1, 2)
    rmse_before = float(np.sqrt(np.mean(np.sum(pre_res ** 2, axis=1)))) if len(pre_res) else 0.0

    sol = least_squares(
        residuals_func,
        x0_free,
        jac_sparsity=A,
        method="trf",
        x_scale="jac",
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=1.5,
        ftol=1e-6,
        xtol=1e-6,
        max_nfev=max_nfev,
    )

    final_params = full_x0.copy()
    final_params[free_indices] = sol.x

    updated_cameras: Dict[int, CameraPose] = {}
    for i, cid in enumerate(cam_ids):
        rvec_opt = final_params[i * 6 : i * 6 + 3]
        R_opt, _ = cv2.Rodrigues(rvec_opt)
        t_opt = final_params[i * 6 + 3 : i * 6 + 6].astype(np.float64).ravel()
        gid = int(cam_group_idx[i])
        base = intr_offset + gid * 3
        intr = cameras[cid].intrinsics
        fx_opt = float(final_params[base + 0])
        new_intr = CameraIntrinsics(
            width=intr.width,
            height=intr.height,
            fx=fx_opt,
            fy=float(fx_opt * cam_aspect[i]),
            cx=intr.cx,
            cy=intr.cy,
            k1=float(final_params[base + 1]),
            k2=float(final_params[base + 2]),
            focal_source="optimized" if any_intr_opt else intr.focal_source,
        )
        updated_cameras[cid] = CameraPose(
            image_id=cid,
            name=cameras[cid].name,
            R=R_opt,
            t=t_opt,
            intrinsics=new_intr,
            registered=True,
        )

    post_raw_res = residuals_func(sol.x)[: n_obs * 2].reshape(-1, 2)
    raw_rmse_after = float(np.sqrt(np.mean(np.sum(post_raw_res ** 2, axis=1)))) if len(post_raw_res) else 0.0

    updated_tracks: List[Track3D] = []
    post_obs_errors: List[float] = []
    cam_err_accum: Dict[int, List[float]] = {cid: [] for cid in cam_ids}
    for j, (track, obs_list) in enumerate(valid_tracks):
        xyz = final_params[pts_offset + j * 3 : pts_offset + j * 3 + 3].astype(np.float64)
        if not np.all(np.isfinite(xyz)):
            continue
        is_valid = True
        errs_cur = []
        for cid, (_, u, v) in obs_list:
            err, depth = get_reproj_error(updated_cameras[cid], xyz, np.array([u, v], dtype=np.float64))
            if depth <= 1e-4 or err > 8.0 or not np.isfinite(err):
                is_valid = False
                break
            errs_cur.append((cid, err))

        if is_valid and len(errs_cur) >= 2:
            vals = [e for _, e in errs_cur]
            mean_e = float(np.mean(vals))
            for cid, e in errs_cur:
                cam_err_accum[cid].append(e)
                post_obs_errors.append(e)
            updated_tracks.append(
                Track3D(
                    track_id=track.track_id,
                    xyz=xyz,
                    rgb=track.rgb,
                    observations=track.observations,
                    reproj_error=mean_e,
                )
            )

    for cid, errs in cam_err_accum.items():
        if errs:
            updated_cameras[cid].mean_reproj_error = float(np.mean(errs))

    stats = {
        "success": bool(sol.success),
        "status": int(sol.status),
        "message": str(sol.message),
        "nfev": int(sol.nfev),
        "num_obs": int(n_obs),
        "rmse_before_px": rmse_before,
        "raw_rmse_after_px": raw_rmse_after,
        "rmse_after_px": float(np.sqrt(np.mean(np.square(post_obs_errors))) if post_obs_errors else 0.0),
    }
    return updated_cameras, updated_tracks, stats
