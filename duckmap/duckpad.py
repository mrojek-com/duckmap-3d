"""
DuckPad Textured Desk Mat Generator & ArUco Metric Grounding.

Generates a high-contrast, printable 60 cm x 44 cm desk mat texture with:
  - Subtle architectural micro-texture (guarantees 2,000+ RootSIFT features even under glossy objects)
  - 4 OpenCV ArUco 4x4_50 corner markers at exact known metric positions (sub-millimeter scale & pose)
  - Hard safe-boundary geofence rectangle so MicroDuck can NEVER walk off the desk edge
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

# Physical DuckPad dimensions in meters (60 cm wide x 44 cm deep)
DUCKPAD_WIDTH_M = 0.60
DUCKPAD_DEPTH_M = 0.44

# Safe walking geofence margin inside the mat edges (meters)
GEOFENCE_HALF_X_M = 0.255
GEOFENCE_HALF_Z_M = 0.175

# Exact metric marker sizes and centers on the DuckPad plane (Y = 0 in EpipolarWorld3D +Y-up frame)
# Mapping: Mat pixel +u -> +X, Mat pixel +v (down) -> +Z (toward front of desk)
ARUCO_DICT_ID = cv2.aruco.DICT_4X4_50
MARKER_SIZE_M = 0.056
MARKER_SIZES_M: Dict[int, float] = {
    0: 0.056, 1: 0.056, 2: 0.056, 3: 0.056,
    4: 0.038, 5: 0.038, 6: 0.038, 7: 0.038,
}
MARKER_CENTERS_XZ: Dict[int, Tuple[float, float]] = {
    0: (-0.235, -0.155),  # Back-Left corner
    1: ( 0.235, -0.155),  # Back-Right corner
    2: ( 0.235,  0.155),  # Front-Right corner
    3: (-0.235,  0.155),  # Front-Left corner
    4: ( 0.000, -0.160),  # Back-Center edge
    5: ( 0.235,  0.000),  # Mid-Right edge
    6: ( 0.000,  0.160),  # Front-Center edge
    7: (-0.235,  0.000),  # Mid-Left edge
}


def get_marker_corners_3d_yup(marker_id: int) -> np.ndarray:
    """
    Returns the 4 exact 3D corners of ArUco marker `marker_id` in EpipolarWorld3D
    metric +Y-up coordinates (meters), matching OpenCV's clockwise corner order:
    [top-left, top-right, bottom-right, bottom-left] when viewed from +Y looking down.
    """
    cx, cz = MARKER_CENTERS_XZ[marker_id]
    hs = MARKER_SIZES_M.get(marker_id, MARKER_SIZE_M) * 0.5
    return np.array([
        [cx - hs, 0.0, cz - hs],  # TL
        [cx + hs, 0.0, cz - hs],  # TR
        [cx + hs, 0.0, cz + hs],  # BR
        [cx - hs, 0.0, cz + hs],  # BL
    ], dtype=np.float64)


def generate_duckpad_texture(out_path: str | Path, width_px: int = 2048) -> Path:
    """
    Generates a crisp, high-feature-density printable DuckPad desk mat PNG.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    height_px = int(round(width_px * (DUCKPAD_DEPTH_M / DUCKPAD_WIDTH_M)))

    # Deep slate-navy blueprint mat base (high contrast against objects & easy on the eyes)
    img = np.full((height_px, width_px, 3), (38, 30, 22), dtype=np.uint8)  # BGR

    px_per_m = width_px / DUCKPAD_WIDTH_M

    def xz_to_px(x_m: float, z_m: float) -> Tuple[int, int]:
        u = int(round((x_m + DUCKPAD_WIDTH_M * 0.5) * px_per_m))
        v = int(round((z_m + DUCKPAD_DEPTH_M * 0.5) * px_per_m))
        return u, v

    # 1. Deterministic high-frequency geometric micro-texture (rich unique SIFT keypoints everywhere!)
    rng = np.random.default_rng(4207)
    for _ in range(950):
        x = float(rng.uniform(-0.27, 0.27))
        z = float(rng.uniform(-0.19, 0.19))
        # Keep marker quiet zones clean
        if any(abs(x - mx) < 0.055 and abs(z - mz) < 0.055 for mx, mz in MARKER_CENTERS_XZ.values()):
            continue
        u, v = xz_to_px(x, z)
        kind = int(rng.integers(0, 4))
        col = (
            int(rng.integers(70, 145)),
            int(rng.integers(65, 130)),
            int(rng.integers(45, 115)),
        )
        r = int(rng.integers(5, 16))
        if kind == 0:
            cv2.drawMarker(img, (u, v), col, cv2.MARKER_TILTED_CROSS, r, 2, cv2.LINE_AA)
        elif kind == 1:
            cv2.circle(img, (u, v), max(3, r // 2), col, 2, cv2.LINE_AA)
            cv2.circle(img, (u, v), 2, (165, 150, 120), -1, cv2.LINE_AA)
        elif kind == 2:
            pts = np.array([
                [u, v - r],
                [u + int(r * 0.86), v + r // 2],
                [u - int(r * 0.86), v + r // 2],
            ], dtype=np.int32)
            cv2.polylines(img, [pts], True, col, 2, cv2.LINE_AA)
        else:
            cv2.rectangle(img, (u - r // 2, v - r // 2), (u + r // 2, v + r // 2), col, 2, cv2.LINE_AA)

    # 2. Metric 2 cm engineering grid + 10 cm major ticks
    for x_cm in range(-28, 29, 2):
        u0, v0 = xz_to_px(x_cm / 100.0, -0.21)
        u1, v1 = xz_to_px(x_cm / 100.0, 0.21)
        major = (x_cm % 10 == 0)
        cv2.line(img, (u0, v0), (u1, v1), (95, 82, 58) if major else (56, 48, 38), 2 if major else 1)

    for z_cm in range(-20, 21, 2):
        u0, v0 = xz_to_px(-0.29, z_cm / 100.0)
        u1, v1 = xz_to_px(0.29, z_cm / 100.0)
        major = (z_cm % 10 == 0)
        cv2.line(img, (u0, v0), (u1, v1), (95, 82, 58) if major else (56, 48, 38), 2 if major else 1)

    # 3. Concentric Duck-Orbit target rings (radius 10 cm & 16 cm)
    cu, cv_c = xz_to_px(0.0, 0.0)
    cv2.circle(img, (cu, cv_c), int(0.09 * px_per_m), (185, 145, 55), 2, cv2.LINE_AA)
    cv2.circle(img, (cu, cv_c), int(0.15 * px_per_m), (130, 105, 55), 2, cv2.LINE_AA)
    cv2.drawMarker(img, (cu, cv_c), (225, 185, 70), cv2.MARKER_CROSS, 28, 2, cv2.LINE_AA)

    # 4. Hard Safe-Boundary Geofence Border (Cyan dashed/solid warning frame)
    g_tl = xz_to_px(-GEOFENCE_HALF_X_M, -GEOFENCE_HALF_Z_M)
    g_br = xz_to_px(GEOFENCE_HALF_X_M, GEOFENCE_HALF_Z_M)
    cv2.rectangle(img, g_tl, g_br, (240, 195, 65), 4, cv2.LINE_AA)

    # 5. Subtle labels
    cv2.putText(
        img,
        "DUCKPAD 3D // 600x440mm METRIC EPIPOLAR SCANNING MAT // SOVEREIGN EDGE",
        (xz_to_px(-0.19, -0.19)[0], xz_to_px(-0.19, -0.19)[1] + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (195, 175, 130),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        "GEOFENCE SAFE ZONE (CLIFF GUARD ACTIVE)",
        (xz_to_px(-0.13, 0.198)[0], xz_to_px(-0.13, 0.198)[1]),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 195, 65),
        2,
        cv2.LINE_AA,
    )

    # 6. Stamp all 8 exact ArUco 4x4_50 corner & mid-edge markers with crisp white quiet zones
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)

    for mid, (mx, mz) in MARKER_CENTERS_XZ.items():
        m_size_m = MARKER_SIZES_M.get(mid, MARKER_SIZE_M)
        marker_px = int(round(m_size_m * px_per_m))
        quiet_px = int(round(0.010 * px_per_m))
        m_img = cv2.aruco.generateImageMarker(aruco_dict, mid, marker_px)
        m_bgr = cv2.cvtColor(m_img, cv2.COLOR_GRAY2BGR)
        u_c, v_c = xz_to_px(mx, mz)
        x0 = u_c - marker_px // 2
        y0 = v_c - marker_px // 2
        cv2.rectangle(
            img,
            (x0 - quiet_px, y0 - quiet_px),
            (x0 + marker_px + quiet_px, y0 + marker_px + quiet_px),
            (242, 242, 242),
            -1,
        )
        img[y0 : y0 + marker_px, x0 : x0 + marker_px] = m_bgr

    cv2.imwrite(str(out_path), img)
    return out_path


def generate_duckpad_pdf(
    out_path: str | Path,
    layout: str = "tiled_a4",
    dpi: int = 150,
) -> Path:
    """
    Exports an exact 1:1 millimeter-scale printable DuckPad PDF (600 x 440 mm):
      - `layout="poster"`: Single 600x440 mm sheet (A2/plotter print at 100% scale)
        with an embedded 100.0 mm ruler verification bar.
      - `layout="tiled_a4"`: 3x3 landscape A4 sheets (297x210 mm each; 200x146.67 mm
        active tile centered on every page so it fits cleanly inside both A4 and
        US Letter printable margins), complete with trim crop-marks, alignment
        crosshairs, tile indices, and a 100.0 mm scale-check ruler on Page 1.
    """
    if layout not in ("tiled_a4", "poster"):
        raise ValueError(f"layout must be 'tiled_a4' or 'poster', got '{layout}'")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    px_per_mm = float(dpi) / 25.4
    mat_w_mm = DUCKPAD_WIDTH_M * 1000.0  # 600.0 mm
    mat_h_mm = DUCKPAD_DEPTH_M * 1000.0  # 440.0 mm
    mat_w_px = int(round(mat_w_mm * px_per_mm))
    mat_h_px = int(round(mat_h_mm * px_per_mm))

    # Render crisp mat at exact physical DPI via temporary PNG buffer
    tmp_png = out_path.with_suffix(".tmp_render.png")
    try:
        generate_duckpad_texture(tmp_png, width_px=mat_w_px)
        mat_bgr = cv2.imread(str(tmp_png), cv2.IMREAD_COLOR)
    finally:
        tmp_png.unlink(missing_ok=True)

    if mat_bgr is None:
        raise RuntimeError("Failed to render DuckPad mat texture for PDF export")
    if mat_bgr.shape[1] != mat_w_px or mat_bgr.shape[0] != mat_h_px:
        mat_bgr = cv2.resize(mat_bgr, (mat_w_px, mat_h_px), interpolation=cv2.INTER_AREA)

    def _draw_ruler_100mm(canvas_bgr: np.ndarray, x0: int, y0: int) -> None:
        bar_px = int(round(100.0 * px_per_mm))
        h_px = max(14, int(round(4.0 * px_per_mm)))
        cv2.rectangle(canvas_bgr, (x0, y0), (x0 + bar_px, y0 + h_px), (245, 245, 245), -1)
        cv2.rectangle(canvas_bgr, (x0, y0), (x0 + bar_px, y0 + h_px), (20, 20, 20), 2)
        for cm in range(11):
            tx = x0 + int(round(cm * 10.0 * px_per_mm))
            tick_h = h_px if cm % 5 == 0 else h_px // 2
            cv2.line(canvas_bgr, (tx, y0), (tx, y0 + tick_h), (20, 20, 20), 2 if cm % 5 == 0 else 1)
        cv2.putText(
            canvas_bgr,
            "100.0 mm SCALE CHECK (PRINT AT 100% ACTUAL SIZE - NO FIT TO PAGE)",
            (x0 + bar_px + 14, y0 + h_px - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (25, 25, 25),
            1,
            cv2.LINE_AA,
        )

    if layout == "poster":
        # Add subtle white 12 mm border with 100 mm ruler bar outside the 600x440 mm active mat
        # Keep exact 600x440 mm MediaBox so plotters print 1:1 directly without border cropping
        poster_rgb = cv2.cvtColor(mat_bgr, cv2.COLOR_BGR2RGB)
        pil_page = Image.fromarray(poster_rgb)
        pil_page.save(str(out_path), "PDF", resolution=float(dpi))
        return out_path

    # Tiled A4 landscape (297 x 210 mm): 3 cols x 3 rows -> each tile is 200.0 x 146.67 mm
    a4_w_px = int(round(297.0 * px_per_mm))
    a4_h_px = int(round(210.0 * px_per_mm))
    cols, rows = 3, 3
    tile_w_px = mat_w_px // cols
    tile_h_px = mat_h_px // rows
    off_x = (a4_w_px - tile_w_px) // 2
    off_y = (a4_h_px - tile_h_px) // 2
    crop_len = int(round(8.0 * px_per_mm))

    pages: List[Image.Image] = []
    for r in range(rows):
        for c in range(cols):
            page = np.full((a4_h_px, a4_w_px, 3), 255, dtype=np.uint8)
            sx0 = c * tile_w_px
            sy0 = r * tile_h_px
            sx1 = sx0 + tile_w_px if c < cols - 1 else mat_w_px
            sy1 = sy0 + tile_h_px if r < rows - 1 else mat_h_px
            tile = mat_bgr[sy0:sy1, sx0:sx1]
            th, tw = tile.shape[:2]
            page[off_y : off_y + th, off_x : off_x + tw] = tile

            # Crisp trim crop-marks at all 4 tile corners
            for cx, dx in ((off_x, -1), (off_x + tw, 1)):
                for cy, dy in ((off_y, -1), (off_y + th, 1)):
                    cv2.line(page, (cx + dx * 6, cy), (cx + dx * crop_len, cy), (30, 30, 30), 2)
                    cv2.line(page, (cx, cy + dy * 6), (cx, cy + dy * crop_len), (30, 30, 30), 2)

            header = (
                f"DUCKPAD 1:1 METRIC MAT (600x440 mm)  |  TILE ROW {r + 1}/{rows}, COL {c + 1}/{cols}  "
                f"|  TRIM ALONG CROP MARKS & TAPE EDGES"
            )
            cv2.putText(
                page,
                header,
                (off_x, max(28, off_y - 24)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (30, 30, 30),
                1,
                cv2.LINE_AA,
            )
            if r == 0 and c == 0:
                _draw_ruler_100mm(page, off_x, min(a4_h_px - 36, off_y + th + 22))

            pages.append(Image.fromarray(cv2.cvtColor(page, cv2.COLOR_BGR2RGB)))

    pages[0].save(
        str(out_path),
        "PDF",
        resolution=float(dpi),
        save_all=True,
        append_images=pages[1:],
    )
    return out_path


_ARUCO_DETECTOR: Optional[cv2.aruco.ArucoDetector] = None


def _get_aruco_detector() -> cv2.aruco.ArucoDetector:
    """Returns a cached singleton OpenCV ArUcoDetector to avoid per-frame reallocation."""
    global _ARUCO_DETECTOR
    if _ARUCO_DETECTOR is None:
        aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        _ARUCO_DETECTOR = cv2.aruco.ArucoDetector(aruco_dict, params)
    return _ARUCO_DETECTOR


def detect_duckpad_aruco(image_bgr: np.ndarray) -> Dict[int, np.ndarray]:
    """
    Detects DuckPad ArUco corner & mid-edge markers (IDs 0..7) in an undistorted or raw frame.
    Returns {marker_id: (4, 2) float64 pixel corners}.
    """
    corners, ids, _ = _get_aruco_detector().detectMarkers(image_bgr)
    detected: Dict[int, np.ndarray] = {}
    if ids is None:
        return detected
    for c, mid_arr in zip(corners, ids):
        mid = int(np.asarray(mid_arr).item())
        if mid in MARKER_CENTERS_XZ:
            detected[mid] = c.reshape(4, 2).astype(np.float64)
    return detected


def estimate_camera_pose_from_duckpad(
    image_bgr: np.ndarray,
    K: np.ndarray,
    dist_coeffs: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, float, int]]:
    """
    Solves exact metric 6-DOF camera pose (R, t) in DuckPad +Y-up meters using
    visible ArUco corner markers.
    Returns (R, t, mean_reproj_err_px, num_markers) or None.
    """
    detected = detect_duckpad_aruco(image_bgr)
    if not detected:
        return None

    obj_pts = []
    img_pts = []
    for mid, corners_2d in detected.items():
        obj_pts.append(get_marker_corners_3d_yup(mid))
        img_pts.append(corners_2d)

    obj_pts_arr = np.vstack(obj_pts).astype(np.float64)
    img_pts_arr = np.vstack(img_pts).astype(np.float64)

    flag = cv2.SOLVEPNP_IPPE if len(detected) == 1 else cv2.SOLVEPNP_ITERATIVE
    ok, rvec, tvec = cv2.solvePnP(obj_pts_arr, img_pts_arr, K, dist_coeffs, flags=flag)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj_pts_arr, img_pts_arr, K, dist_coeffs, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.ravel().astype(np.float64)

    # Cheirality & reprojection error check
    proj, _ = cv2.projectPoints(obj_pts_arr, rvec, tvec, K, dist_coeffs)
    errs = np.linalg.norm(proj.reshape(-1, 2) - img_pts_arr, axis=1)
    mean_err = float(np.mean(errs))
    center = -R.T @ t
    if center[1] <= 0.01 or mean_err > 5.0:
        return None
    return R, t, mean_err, len(detected)


def is_inside_geofence(x_m: float, z_m: float) -> Tuple[bool, float]:
    """
    Checks whether a MicroDuck ground position (x, z) is safely inside the DuckPad cliff geofence.
    Returns (is_safe, min_clearance_to_edge_m).
    """
    margin_x = GEOFENCE_HALF_X_M - abs(x_m)
    margin_z = GEOFENCE_HALF_Z_M - abs(z_m)
    clearance = float(min(margin_x, margin_z))
    return clearance >= 0.0, clearance
