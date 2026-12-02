import os
import math
import json
import numpy as np
import cv2
from typing import Dict, Any

from epipolar_world.schemas import CameraIntrinsics
from epipolar_world.calibration import undistort_points_brown_conrady as calib_undistort_points


def create_flatiron_textures(rng: np.random.Generator):
    """Generates rich, unique 1024x1024 BGR Beaux-Arts textures for West and East facades."""
    res = 1024
    floors = 18
    bays = 9
    h_floor = res // floors
    w_bay = res // bays

    def gen_facade(base_color: np.ndarray, wall_seed: int):
        local_rng = np.random.default_rng(wall_seed)
        tex = np.full((res, res, 3), base_color, dtype=np.float32)
        # Multi-scale limestone ashlar texture & subtle weathering
        coarse = cv2.resize(local_rng.uniform(-18, 18, (64, 64, 3)).astype(np.float32), (res, res))
        fine = local_rng.uniform(-10, 10, (res, res, 1)).astype(np.float32)
        tex = np.clip(tex + coarse + fine, 0, 255).astype(np.uint8)

        # Horizontal ashlar joints
        for y in range(0, res, 16):
            cv2.line(tex, (0, y), (res, y), (int(base_color[0]*0.78), int(base_color[1]*0.78), int(base_color[2]*0.78)), 1)

        for f in range(floors):
            y_top = f * h_floor
            y_bot = (f + 1) * h_floor

            # Ornate belt courses & cornice bands (tripartite Beaux-Arts)
            if f in (0, 1, 2, 14, 15):
                cv2.rectangle(tex, (0, y_top), (res, y_top + 7), (125, 150, 175), -1)
                cv2.rectangle(tex, (0, y_top + 7), (res, y_top + 10), (75, 90, 105), -1)

            for b in range(bays):
                x_left = b * w_bay
                x_right = (b + 1) * w_bay

                # Unique subtle bay stone tint
                tint = local_rng.integers(-16, 17, size=3)
                bay_col = np.clip(base_color.astype(int) + tint, 40, 245).tolist()
                cv2.rectangle(tex, (x_left + 3, y_top + 4), (x_right - 3, y_bot - 2), bay_col, -1)

                # Pilaster divider
                cv2.rectangle(tex, (x_left, y_top), (x_left + 7, y_bot), (140, 162, 182), -1)

                # Recessed Beaux-Arts window (dark blue-grey glass + mullion + unique blind/reflection)
                wx0, wx1 = x_left + 18, x_right - 16
                wy0, wy1 = y_top + 13, y_bot - 10
                glass_col = (
                    int(local_rng.integers(32, 72)),
                    int(local_rng.integers(36, 70)),
                    int(local_rng.integers(42, 78)),
                )
                cv2.rectangle(tex, (wx0, wy0), (wx1, wy1), glass_col, -1)
                # Arch / keystone / unique geometric ornament per (f, b) for unambiguous RootSIFT corners
                cx_w, cy_w = (wx0 + wx1) // 2, (wy0 + wy1) // 2
                cv2.line(tex, (cx_w, wy0), (cx_w, wy1), (165, 185, 200), 2)
                cv2.line(tex, (wx0, cy_w), (wx1, cy_w), (165, 185, 200), 2)
                # Unique blind height + unique decorative keystone shape
                blind_h = int(local_rng.integers(4, max(6, (wy1 - wy0) // 2)))
                blind_col = (
                    int(local_rng.integers(130, 215)),
                    int(local_rng.integers(145, 220)),
                    int(local_rng.integers(160, 230)),
                )
                cv2.rectangle(tex, (wx0 + 2, wy0 + 2), (wx1 - 2, wy0 + blind_h), blind_col, -1)
                # Unique corner ornament / shadow diagonal
                shape_kind = (f * 13 + b * 7 + wall_seed) % 4
                if shape_kind == 0:
                    cv2.circle(tex, (cx_w, y_top + 7), 5, (70, 82, 96), -1)
                elif shape_kind == 1:
                    pts_tri = np.array([[cx_w, y_top + 2], [cx_w - 9, y_top + 11], [cx_w + 9, y_top + 11]], np.int32)
                    cv2.fillPoly(tex, [pts_tri], (85, 100, 118))
                elif shape_kind == 2:
                    cv2.line(tex, (wx0, wy1), (wx1, wy0), (110, 130, 148), 2)
                else:
                    cv2.rectangle(tex, (cx_w - 10, y_top + 3), (cx_w + 10, y_top + 10), (95, 115, 138), -1)

                # Stone window sill
                cv2.rectangle(tex, (wx0 - 4, wy1), (wx1 + 4, wy1 + 4), (210, 224, 236), -1)

        # Large unique multi-scale Beaux-Arts banners, historic plaques & stone reliefs so RootSIFT has zero repetitive ambiguity across floors
        for k in range(28):
            bx = int(local_rng.integers(30, res - 150))
            by = int(local_rng.integers(30, res - 150))
            bw = int(local_rng.integers(55, 130))
            bh = int(local_rng.integers(45, 110))
            accent = tuple(int(v) for v in local_rng.integers(45, 225, size=3))
            cv2.rectangle(tex, (bx, by), (bx + bw, by + bh), accent, 3)
            cv2.line(tex, (bx, by), (bx + bw, by + bh), accent, 2)
            cv2.circle(tex, (bx + bw // 2, by + bh // 2), min(bw, bh) // 4, accent, 2)

        return tex

    # Warm sunlit Indiana limestone (BGR) on West facade, cooler shaded limestone on East facade
    west_tex = gen_facade(np.array([176, 204, 226], dtype=np.uint8), wall_seed=101)
    east_tex = gen_facade(np.array([154, 178, 198], dtype=np.uint8), wall_seed=202)

    # Rich unique Madison Square Park plaza ground (BGR) — unique seeded plaza tiles/medallions bridge views around the prow
    ground = np.full((512, 512, 3), (118, 122, 126), dtype=np.uint8)
    g_rng = np.random.default_rng(303)
    g_coarse = cv2.resize(g_rng.integers(-22, 23, size=(32, 32, 3)).astype(np.float32), (512, 512))
    g_fine = g_rng.integers(-12, 13, size=(512, 512, 3))
    ground = np.clip(ground.astype(np.float32) + g_coarse + g_fine, 35, 240).astype(np.uint8)
    for row in range(0, 512, 32):
        for col in range(0, 512, 32):
            tile_col = tuple(int(v) for v in g_rng.integers(85, 165, size=3))
            cv2.rectangle(ground, (col + 2, row + 2), (col + 30, row + 30), tile_col, -1)
            cv2.rectangle(ground, (col + 2, row + 2), (col + 30, row + 30), (65, 68, 72), 1)
            kind = int(g_rng.integers(0, 4))
            cx_t, cy_t = col + 16, row + 16
            accent = tuple(int(v) for v in g_rng.integers(170, 240, size=3))
            if kind == 0:
                cv2.circle(ground, (cx_t, cy_t), int(g_rng.integers(4, 10)), accent, -1)
            elif kind == 1:
                cv2.line(ground, (col + 5, row + 5), (col + 27, row + 27), accent, 2)
            elif kind == 2:
                cv2.rectangle(ground, (col + 8, row + 10), (col + 24, row + 22), accent, 2)
            else:
                pts_d = np.array([[cx_t, row + 5], [col + 27, cy_t], [cx_t, row + 27], [col + 5, cy_t]], np.int32)
                cv2.polylines(ground, [pts_d], True, accent, 2)

    return west_tex, east_tex, ground

def generate_synthetic_flatiron_dataset(output_dir: str, num_views: int = 10, width: int = 800, height: int = 600, k1: float = -0.18, k2: float = 0.05) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(42)
    half = math.radians(12.5)
    
    # Textures
    west_tex, east_tex, ground_tex = create_flatiron_textures(rng)

    # Intrinsics
    fx = fy = 0.92 * max(width, height)
    cx, cy = width / 2.0, height / 2.0
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

    # Geometry Constants
    n_W = np.array([-math.cos(half), 0.0, math.sin(half)])
    n_E = np.array([math.cos(half), 0.0, math.sin(half)])
    target = np.array([0.0, 9.0, -4.0])

    # Prepare Pixel Grid for Raycasting
    u_grid, v_grid = np.meshgrid(np.arange(width), np.arange(height))
    pixels = np.stack([u_grid.ravel(), v_grid.ravel()], axis=1).astype(np.float64)

    # Exact undistorted rays for every distorted pixel (u_px, v_px) using true Brown-Conrady inverse
    intr_gt = CameraIntrinsics(width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy, k1=k1, k2=k2)
    undist_pts = calib_undistort_points(pixels, intr_gt)
    d_cam_base = np.stack([(undist_pts[:, 0] - cx) / fx, (undist_pts[:, 1] - cy) / fy, np.ones(len(pixels))], axis=1)

    dataset_meta = {"K": K.tolist(), "fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy), 
                    "k1": k1, "k2": k2, "wedge_dihedral_deg": 25.0, 
                    "plane_normals": [n_W.tolist(), n_E.tolist()], "cameras": []}

    azimuths = np.linspace(-24.0, 24.0, num_views)
    radius = 25.0

    for i in range(num_views):
        az = math.radians(azimuths[i])
        eye_y = 4.2 + 2.2 * np.sin(np.linspace(0, np.pi, num_views)[i])
        eye = np.array([radius * np.sin(az), eye_y, radius * np.cos(az)])

        # Camera Basis (OpenCV)
        fwd = (target - eye); fwd /= np.linalg.norm(fwd)
        world_up = np.array([0.0, 1.0, 0.0])
        right = np.cross(fwd, world_up); right /= np.linalg.norm(right)
        down = np.cross(fwd, right); down /= np.linalg.norm(down)
        R = np.vstack([right, down, fwd]) # R maps camera to world
        t = -R @ eye

        # Raycasting
        d_world = (R.T @ d_cam_base.T).T 
        zbuf = np.full(len(pixels), np.inf)
        img_bgr = np.zeros((height, width, 3), dtype=np.uint8)
        # Sky Gradient
        for row in range(height):
            alpha = row / height
            sky_color = (1 - alpha) * np.array([235, 190, 130]) + alpha * np.array([248, 236, 220])
            img_bgr[row, :] = sky_color.astype(np.uint8)

        # 1. West Wall
        denom_w = d_world @ n_W
        s_w = -(eye @ n_W) / np.where(np.abs(denom_w) > 1e-9, denom_w, 1e-9)
        p_w = eye + s_w[:, None] * d_world
        u_w = -p_w[:, 0] / math.sin(half)
        v_w = p_w[:, 1]
        valid_w = (s_w > 0.1) & (denom_w < -1e-6) & (u_w >= 0.0) & (u_w <= 18.0) & (v_w >= 0.0) & (v_w <= 26.0)
        
        # 2. East Wall
        denom_e = d_world @ n_E
        s_e = -(eye @ n_E) / np.where(np.abs(denom_e) > 1e-9, denom_e, 1e-9)
        p_e = eye + s_e[:, None] * d_world
        u_e = p_e[:, 0] / math.sin(half)
        v_e = p_e[:, 1]
        valid_e = (s_e > 0.1) & (denom_e < -1e-6) & (u_e >= 0.0) & (u_e <= 18.0) & (v_e >= 0.0) & (v_e <= 26.0)

        # 3. Ground
        s_g = -eye[1] / np.where(np.abs(d_world[:, 1]) > 1e-9, d_world[:, 1], 1e-9)
        p_g = eye + s_g[:, None] * d_world
        valid_g = (s_g > 0.1) & (d_world[:, 1] < -1e-6) & (np.abs(p_g[:, 0]) <= 32.0) & (p_g[:, 2] >= -28.0) & (p_g[:, 2] <= 38.0)

        # Vectorized Z-Buffer Composite
        z_vals = np.full(len(pixels), np.inf)
        z_vals[valid_g] = s_g[valid_g]
        z_vals[valid_w] = np.minimum(z_vals[valid_w], s_w[valid_w])
        z_vals[valid_e] = np.minimum(z_vals[valid_e], s_e[valid_e])

        # Helper for clean 2D bilinear texture sampling (stays well under SHRT_MAX)
        def sample_bilinear_2d(tex: np.ndarray, mask_flat: np.ndarray, u_f: np.ndarray, v_f: np.ndarray):
            m2d = mask_flat.reshape(height, width)
            if not np.any(m2d):
                return
            u2d = np.zeros((height, width), dtype=np.float32)
            v2d = np.zeros((height, width), dtype=np.float32)
            u2d[m2d] = u_f
            v2d[m2d] = v_f
            remapped = cv2.remap(tex, u2d, v2d, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            img_bgr[m2d] = remapped[m2d]

        # Apply Ground
        m_g = valid_g & (s_g <= z_vals + 1e-6)
        if np.any(m_g):
            u_map = np.mod((p_g[m_g, 0] + 32.0) / 64.0 * 511.0, 511.0).astype(np.float32)
            v_map = np.mod((p_g[m_g, 2] + 28.0) / 66.0 * 511.0, 511.0).astype(np.float32)
            sample_bilinear_2d(ground_tex, m_g, u_map, v_map)

        # Apply West Wall
        m_w = valid_w & (s_w <= z_vals + 1e-6)
        if np.any(m_w):
            u_map = np.clip((u_w[m_w] / 18.0) * 1023.0, 0.0, 1023.0).astype(np.float32)
            v_map = np.clip(((26.0 - v_w[m_w]) / 26.0) * 1023.0, 0.0, 1023.0).astype(np.float32)
            sample_bilinear_2d(west_tex, m_w, u_map, v_map)

        # Apply East Wall
        m_e = valid_e & (s_e <= z_vals + 1e-6)
        if np.any(m_e):
            u_map = np.clip((u_e[m_e] / 18.0) * 1023.0, 0.0, 1023.0).astype(np.float32)
            v_map = np.clip(((26.0 - v_e[m_e]) / 26.0) * 1023.0, 0.0, 1023.0).astype(np.float32)
            sample_bilinear_2d(east_tex, m_e, u_map, v_map)

        name = f"view_{i:02d}.jpg"
        cv2.imwrite(os.path.join(output_dir, name), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        
        dataset_meta["cameras"].append({
            "image_id": i, "name": name, "R": R.tolist(), "t": t.tolist(), 
            "center": eye.tolist(), "intrinsics": K.tolist()
        })

    with open(os.path.join(output_dir, "ground_truth.json"), "w") as f:
        json.dump(dataset_meta, f)

    return dataset_meta

if __name__ == "__main__":
    # Test run
    generate_synthetic_flatiron_dataset("./flatiron_data", num_views=10)
