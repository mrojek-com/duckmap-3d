import os
import cv2
import numpy as np
import trimesh
from PIL import Image
import io
from typing import List, Tuple, Optional
from duckmap.geometry.schemas import ArchitecturalPlane, CameraPose


def export_ply(filepath: str, points_xyz: np.ndarray, colors_rgb: np.ndarray) -> str:
    """
    Exports a point cloud to a PLY file.
    """
    if len(points_xyz) == 0:
        with open(filepath, 'w') as f:
            f.write("ply\nformat ascii 1.0\nend_header\n")
        return filepath

    vertex_count = points_xyz.shape[0]
    with open(filepath, 'w') as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {vertex_count}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for i in range(vertex_count):
            f.write(f"{points_xyz[i, 0]} {points_xyz[i, 1]} {points_xyz[i, 2]} "
                    f"{int(colors_rgb[i, 0])} {int(colors_rgb[i, 1])} {int(colors_rgb[i, 2])}\n")
    return filepath


def export_glb(
    filepath: str, 
    planes: List[ArchitecturalPlane], 
    output_dir: str, 
    cameras: List[CameraPose], 
    dense_xyz: np.ndarray, 
    dense_rgb: np.ndarray
) -> str:
    """
    Exports a GLB scene containing textured planes and a subsampled point cloud.
    """
    scene = trimesh.Scene()

    # 1. Add Planes as exact world-space textured quads
    for plane in planes:
        u_min, u_max, v_min, v_max = plane.bounds_uv
        # Bottom-left, bottom-right, top-right, top-left matching standard glTF UVs (v=0 bottom, v=1 top)
        pts = np.array([
            plane.origin + u_min * plane.u_axis + v_min * plane.v_axis,
            plane.origin + u_max * plane.u_axis + v_min * plane.v_axis,
            plane.origin + u_max * plane.u_axis + v_max * plane.v_axis,
            plane.origin + u_min * plane.u_axis + v_max * plane.v_axis,
        ], dtype=np.float64)

        mesh = trimesh.Trimesh(vertices=pts, faces=[[0, 1, 2], [0, 2, 3]], process=False)

        tex_path = os.path.join(output_dir, plane.texture_file) if plane.texture_file else None
        if tex_path and os.path.exists(tex_path):
            try:
                img = Image.open(tex_path).convert("RGB")
                uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
                mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uvs, image=img)
            except Exception:
                pass
        
        scene.add_geometry(mesh)

    # 2. Add Point Cloud (subsampled to 40k)
    if len(dense_xyz) > 0:
        num_pts = len(dense_xyz)
        if num_pts > 40000:
            indices = np.linspace(0, num_pts - 1, 40000, dtype=int)
            dense_xyz = dense_xyz[indices]
            dense_rgb = dense_rgb[indices]
        
        pc = trimesh.points.PointCloud(vertices=dense_xyz, colors=dense_rgb)
        scene.add_geometry(pc)

    # 3. Add Cameras as small cones/pyramids
    for cam in cameras:
        # Camera center
        center = cam.center
        # Rotation: R is world-to-camera, so R.T is camera-to-world
        # The Z axis of the camera points forward
        z_dir = cam.R[2, :] # Third row of R is the z-axis in camera coords
        # Actually, in OpenCV R, the 3rd row is the z-axis direction in world coords
        # Let's use the standard: camera looks down +Z in its local frame
        # The 3rd row of R is the z-axis of the camera in world coordinates
        z_axis = cam.R[2, :] 
        x_axis = np.cross(np.array([0, 1, 0]), z_axis)
        if np.linalg.norm(x_axis) < 1e-6:
            x_axis = np.cross(np.array([0, 0, 1]), z_axis)
        y_axis = np.cross(z_axis, x_axis)
        
        # Create a small cone to represent camera
        cone = trimesh.creation.cone(radius=0.1, height=0.3)
        # Rotate cone to align with camera orientation
        # Trimesh cone points up (+Z), we want it to point along z_axis
        rot_mat = np.eye(4)
        rot_mat[:3, 0] = x_axis
        rot_mat[:3, 1] = y_axis
        rot_mat[:3, 2] = z_axis
        cone.apply_transform(rot_mat)
        cone.apply_translation(center)
        scene.add_geometry(cone)

    scene.export(filepath)
    return filepath


def render_epipolar_visualization(
    img1_bgr: np.ndarray, 
    img2_bgr: np.ndarray, 
    pts1: np.ndarray, 
    pts2: np.ndarray, 
    F: np.ndarray, 
    out_path: str, 
    max_lines: int = 24, 
    sampson_error: float = 0.0
) -> str:
    """
    Renders a side-by-side visualization of epipolar geometry.
    """
    h_target = 540
    w1, h1 = img1_bgr.shape[1], img1_bgr.shape[0]
    w2, h2 = img2_bgr.shape[1], img2_bgr.shape[0]

    # Resize images to common height
    img1 = cv2.resize(img1_bgr, (int(w1 * h_target / h1), h_target))
    img2 = cv2.resize(img2_bgr, (int(w2 * h_target / h2), h_target))
    
    # Scale points and F
    scale1 = h_target / h1
    scale2 = h_target / h2
    
    header_h = 44
    gap = 8
    w1_s = img1.shape[1]
    w2_s = img2.shape[1]

    # Exact scaled Fundamental matrix: x_s = S @ x -> x2_s^T (S2^{-T} F S1^{-1}) x1_s = 0
    S1_inv = np.diag([1.0 / scale1, 1.0 / scale1, 1.0])
    S2_inv = np.diag([1.0 / scale2, 1.0 / scale2, 1.0])
    F_scaled = S2_inv.T @ F @ S1_inv

    canvas = np.full((h_target + header_h, w1_s + w2_s + gap, 3), (14, 19, 28), dtype=np.uint8)
    canvas[header_h:header_h + h_target, 0:w1_s] = img1
    canvas[header_h:header_h + h_target, w1_s + gap:w1_s + gap + w2_s] = img2

    cv2.putText(
        canvas,
        f"Epipolar Geometry  |  Verified Inliers: {len(pts1)}  |  Mean Sampson Error: {sampson_error:.3f} px",
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (248, 220, 120),
        2,
        cv2.LINE_AA,
    )

    num_to_draw = min(len(pts1), max_lines)
    if num_to_draw > 0:
        order = np.argsort(pts1[:, 1] + 0.5 * pts1[:, 0])
        sample_idx = order[np.linspace(0, len(pts1) - 1, num_to_draw, dtype=int)]
    else:
        sample_idx = []

    palette = [
        (255, 210, 56), (90, 235, 160), (80, 185, 255),
        (255, 140, 90), (220, 130, 255), (120, 255, 230),
    ]

    def clip_line_to_rect(a, b, c, w_box, h_box):
        pts_hit = []
        if abs(b) > 1e-8:
            for xv in (0.0, float(w_box - 1)):
                yv = -(a * xv + c) / b
                if 0.0 <= yv <= h_box - 1:
                    pts_hit.append((int(round(xv)), int(round(yv))))
        if abs(a) > 1e-8:
            for yv in (0.0, float(h_box - 1)):
                xv = -(b * yv + c) / a
                if 0.0 <= xv <= w_box - 1:
                    pts_hit.append((int(round(xv)), int(round(yv))))
        if len(pts_hit) >= 2:
            return pts_hit[0], pts_hit[-1]
        return None

    x_off = w1_s + gap
    for ci, k in enumerate(sample_idx):
        col = palette[ci % len(palette)]
        p1 = pts1[k] * scale1
        p2 = pts2[k] * scale2

        l1 = F_scaled.T @ np.array([p2[0], p2[1], 1.0])
        seg1 = clip_line_to_rect(l1[0], l1[1], l1[2], w1_s, h_target)
        if seg1:
            cv2.line(canvas, (seg1[0][0], seg1[0][1] + header_h), (seg1[1][0], seg1[1][1] + header_h), col, 1, cv2.LINE_AA)

        l2 = F_scaled @ np.array([p1[0], p1[1], 1.0])
        seg2 = clip_line_to_rect(l2[0], l2[1], l2[2], w2_s, h_target)
        if seg2:
            cv2.line(canvas, (seg2[0][0] + x_off, seg2[0][1] + header_h), (seg2[1][0] + x_off, seg2[1][1] + header_h), col, 1, cv2.LINE_AA)

        pt1_c = (int(round(p1[0])), int(round(p1[1])) + header_h)
        pt2_c = (int(round(p2[0])) + x_off, int(round(p2[1])) + header_h)
        cv2.circle(canvas, pt1_c, 5, (15, 20, 30), -1, cv2.LINE_AA)
        cv2.circle(canvas, pt1_c, 3, col, -1, cv2.LINE_AA)
        cv2.circle(canvas, pt2_c, 5, (15, 20, 30), -1, cv2.LINE_AA)
        cv2.circle(canvas, pt2_c, 3, col, -1, cv2.LINE_AA)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, canvas)
    return out_path


def render_distortion_comparison(
    orig_bgr: np.ndarray, 
    undist_bgr: np.ndarray, 
    k1: float, 
    k2: float, 
    out_path: str
) -> str:
    """
    Renders a side-by-side comparison of distorted vs undistorted images.
    """
    h_target = 540
    img1 = cv2.resize(orig_bgr, (int(orig_bgr.shape[1] * h_target / orig_bgr.shape[0]), h_target))
    img2 = cv2.resize(undist_bgr, (int(undist_bgr.shape[1] * h_target / undist_bgr.shape[0]), h_target))

    canvas = np.zeros((h_target, img1.shape[1] + img2.shape[1] + 10, 3), dtype=np.uint8)
    canvas[0:h_target, 0:img1.shape[1]] = img1
    canvas[0:h_target, img1.shape[1]+10:img1.shape[1]+10+img2.shape[1]] = img2

    # Header
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 40), (30, 30, 30), -1)
    cv2.putText(canvas, f"Distortion Comparison | k1: {k1:.4f}, k2: {k2:.4f}", (20, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Add faint cyan grid to undistorted image
    grid_color = (255, 255, 255) # Cyan in BGR is (255, 255, 0)
    grid_color = (255, 255, 0)
    offset = img1.shape[1] + 10
    
    # Vertical lines
    for x in range(0, img2.shape[1], 50):
        cv2.line(canvas, (offset + x, 40), (offset + x, h_target), grid_color, 1)
    # Horizontal lines
    for y in range(40, h_target, 50):
        cv2.line(canvas, (offset, y), (offset + img2.shape[1], y), grid_color, 1)

    cv2.imwrite(out_path, canvas)
    return out_path
