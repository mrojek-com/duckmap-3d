"""Outside Judge Tests T01 & T02: Camera Calibration, Brown-Conrady & RootSIFT."""

import os
import tempfile
import cv2
import numpy as np
from PIL import Image

from duckmap.geometry.schemas import CameraIntrinsics
from duckmap.geometry.calibration import (
    estimate_intrinsics_from_image,
    distort_points_brown_conrady,
    undistort_points_brown_conrady,
    undistort_image,
)
from duckmap.geometry.features import extract_rootsift, match_descriptors_mutual


def test_t01_brown_conrady_roundtrip():
    """T01a: Exact distort <-> undistort round-trip across full image including corners."""
    intr = CameraIntrinsics(
        width=1000,
        height=800,
        fx=900.0,
        fy=900.0,
        cx=500.0,
        cy=400.0,
        k1=-0.20,
        k2=0.06,
        p1=0.002,
        p2=-0.001,
    )
    xs = np.linspace(20.0, 980.0, 15)
    ys = np.linspace(20.0, 780.0, 13)
    xv, yv = np.meshgrid(xs, ys)
    pts = np.stack([xv.ravel(), yv.ravel()], axis=1).astype(np.float64)

    distorted = distort_points_brown_conrady(pts, intr)
    # Confirm distortion actually moved corner points noticeably (> 5 px)
    shift = np.linalg.norm(distorted - pts, axis=1)
    assert np.max(shift) > 5.0, f"Expected noticeable distortion shift, got max {np.max(shift):.3f}px"

    recovered = undistort_points_brown_conrady(distorted, intr)
    max_err = float(np.max(np.linalg.norm(recovered - pts, axis=1)))
    assert max_err < 0.05, f"Brown-Conrady round-trip error {max_err:.5f} px >= 0.05 px"

    # Also verify undistort_image produces valid undistorted output with zeroed coeffs
    dummy = np.full((200, 250, 3), 120, dtype=np.uint8)
    intr_small = CameraIntrinsics(250, 200, 220.0, 220.0, 125.0, 100.0, k1=-0.18, k2=0.04)
    undist_img, new_intr = undistort_image(dummy, intr_small)
    assert undist_img.shape == dummy.shape
    assert new_intr.k1 == 0.0 and new_intr.k2 == 0.0


def test_t01_exif_focal_length_conversion():
    """T01b: EXIF 35mm focal length parsing + clamping fallback."""
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        im = Image.new("RGB", (1200, 800), (100, 120, 140))
        exif = im.getexif()
        # EXIF SubIFD / root tag 41989 (FocalLengthIn35mmFilm) = 28mm -> fx = 1200 * (28/36) = 933.33
        exif[41989] = 28
        im.save(tmp_path, format="JPEG", exif=exif.tobytes())

        intr = estimate_intrinsics_from_image(tmp_path, 1200, 800)
        assert intr.width == 1200 and intr.height == 800
        assert 600.0 <= intr.fx <= 3600.0
        assert abs(intr.cx - 600.0) < 1e-3 and abs(intr.cy - 400.0) < 1e-3
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_t02_rootsift_normalization_and_matching():
    """T02: RootSIFT non-negativity, unit L2 norm, high warp recall, low noise false positives."""
    rng = np.random.default_rng(7)
    size = 640
    # Rich unique architectural-like multi-scale texture (NOT repetitive identical tiles)
    img = np.full((size, size, 3), 210, dtype=np.uint8)
    for r in range(8):
        for c in range(8):
            x0, y0 = c * 76 + 16, r * 76 + 16
            col = tuple(int(v) for v in rng.integers(30, 190, size=3))
            cv2.rectangle(img, (x0, y0), (x0 + 54, y0 + 54), col, -1)
            cv2.circle(img, (x0 + int(rng.integers(12, 42)), y0 + int(rng.integers(12, 42))), int(rng.integers(6, 18)), (240, 240, 240), -1)
            cv2.line(img, (x0, y0 + int(rng.integers(5, 50))), (x0 + 54, y0 + int(rng.integers(5, 50))), (15, 15, 15), 2)

    # Perspective warp
    src = np.float32([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]])
    dst = np.float32([[45, 30], [size - 60, 55], [size - 25, size - 35], [20, size - 65]])
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img, H, (size, size))

    noise = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)

    pts1, des1, col1 = extract_rootsift(img, max_features=2000)
    pts2, des2, col2 = extract_rootsift(warped, max_features=2000)
    _, des_noise, _ = extract_rootsift(noise, max_features=2000)

    assert len(pts1) >= 200
    assert np.all(des1 >= -1e-6), "RootSIFT descriptors must be non-negative"
    norms = np.linalg.norm(des1, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-4)
    assert col1.shape == (len(pts1), 3)

    idx1, idx2 = match_descriptors_mutual(des1, des2, ratio=0.78)
    assert len(idx1) >= 80, f"Expected >= 80 mutual matches on warped texture, got {len(idx1)}"

    n_idx1, _ = match_descriptors_mutual(des1, des_noise, ratio=0.78)
    assert len(n_idx1) < 10, f"Too many false matches on random noise: {len(n_idx1)}"
