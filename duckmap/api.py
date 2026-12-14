"""
FastAPI Router for DuckMap 3D (Sovereign Local-Only MicroDuck Spatial Engine).

Endpoints:
  GET  /api/duckmap/status          - Returns cached Mode 1 + Modes 2/3/5 results & asset flags
  GET  /api/duckmap/duckpad.pdf     - Downloads exact 1:1 mm printable DuckPad PDF (tiled_a4 or poster)
  POST /api/duckmap/run/orbit       - Runs Mode 1 MuJoCo Duck-Orbit 3D Scanner -> watertight .stl & .glb
  POST /api/duckmap/scan/real       - Ingests real desk photos on a printed DuckPad -> watertight .stl & .glb
  POST /api/duckmap/calibrate       - Calibrates physical MicroDuck / phone camera lens from DuckPad photos
  POST /api/duckmap/gps/localize    - Live single-frame 6-DOF Duck GPS + cliff geofence check (~20 ms)
  POST /api/duckmap/run/patrol      - Runs Modes 2, 3 & 5 (Duck GPS, Spatial Memory, 3D Diff-World)
  GET  /api/duckmap/memory/query    - Queries Mode 3 local Spatial Memory + v0.24.2 robot.do target packet
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from PIL import Image

from duckmap.duckpad import generate_duckpad_pdf, generate_duckpad_texture
from duckmap.geometry.calibration import calibrate_camera_from_duckpad_images
from duckmap.scanner import run_duck_orbit_scan, run_real_duck_scan
from duckmap.spatial_sentinel import query_spatial_memory, run_patrol_gps_memory_and_diff
from duckmap.visual_gps import localize_single_photo_on_duckpad

ROOT = Path(__file__).resolve().parent.parent
DUCKMAP_OUT = ROOT / "outputs" / "duckmap"
ORBIT_OUT = DUCKMAP_OUT / "orbit_scan"
ASSETS_OUT = DUCKMAP_OUT / "assets"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_REAL_UPLOAD_FILES = 40
MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MB per image
MAX_IMAGE_PIXELS = 50_000_000

router = APIRouter(prefix="/api/duckmap", tags=["duckmap"])
_DUCKMAP_LOCK = asyncio.Lock()


@router.get("/status")
async def duckmap_status() -> Dict[str, Any]:
    orbit_json = ORBIT_OUT / "orbit_result.json"
    patrol_json = DUCKMAP_OUT / "patrol_sentinel_result.json"
    mat_png = ASSETS_OUT / "duckpad_mat.png"
    if not mat_png.exists():
        ASSETS_OUT.mkdir(parents=True, exist_ok=True)
        await run_in_threadpool(generate_duckpad_texture, str(mat_png))
    cad_glb = ASSETS_OUT / "microduck_cad_articulated.glb"
    raw_stl = ASSETS_OUT / "microduck_3d_print.stl"
    cam_profile = ASSETS_OUT / "camera_profile.json"
    return {
        "sovereign_local_only": True,
        "orbit_ready": orbit_json.exists(),
        "patrol_ready": patrol_json.exists(),
        "camera_profile_ready": cam_profile.exists(),
        "duckpad_mat_url": "/outputs/duckmap/assets/duckpad_mat.png",
        "duckpad_pdf_tiled_url": "/api/duckmap/duckpad.pdf?layout=tiled_a4",
        "duckpad_pdf_poster_url": "/api/duckmap/duckpad.pdf?layout=poster",
        "assets": {
            "cad_glb_available": cad_glb.exists(),
            "cad_glb_url": "/outputs/duckmap/assets/microduck_cad_articulated.glb" if cad_glb.exists() else None,
            "raw_stl_available": raw_stl.exists(),
            "raw_stl_url": "/outputs/duckmap/assets/microduck_3d_print.stl" if raw_stl.exists() else None,
        },
        "orbit": json.loads(orbit_json.read_text(encoding="utf-8")) if orbit_json.exists() else None,
        "patrol": json.loads(patrol_json.read_text(encoding="utf-8")) if patrol_json.exists() else None,
    }


@router.get("/duckpad.pdf")
async def download_duckpad_pdf(
    layout: str = Query("tiled_a4", pattern="^(tiled_a4|poster)$"),
) -> FileResponse:
    """Downloads an exact 1:1 millimeter-scale printable DuckPad PDF (tiled A4 or 600x440 mm poster)."""
    pdf_path = ASSETS_OUT / f"duckpad_{layout}.pdf"
    if not pdf_path.exists():
        ASSETS_OUT.mkdir(parents=True, exist_ok=True)
        await run_in_threadpool(generate_duckpad_pdf, str(pdf_path), layout, 150)
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=f"duckpad_600x440mm_{layout}.pdf",
    )


async def _stage_uploaded_images(files: List[UploadFile], staging_dir: Path) -> List[Path]:
    saved_paths: List[Path] = []
    for idx, up in enumerate(files):
        raw_name = Path(up.filename or "").name
        ext = Path(raw_name).suffix.lower()
        if not raw_name or ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"Unsupported image filename: '{up.filename}'")
        safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(raw_name).stem)[:48] or f"frame_{idx:03d}"
        dest = (staging_dir / f"{idx:03d}_{safe_stem}{ext}").resolve()
        if not dest.is_relative_to(staging_dir):
            raise HTTPException(status_code=400, detail="Invalid upload path")

        total = 0
        with open(dest, "wb") as out_f:
            while True:
                chunk = await up.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_FILE_BYTES:
                    out_f.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail=f"File '{raw_name}' exceeds 25 MB limit")
                out_f.write(chunk)

        try:
            with Image.open(dest) as pil_im:
                pw, ph = pil_im.size
                if pw <= 0 or ph <= 0 or (pw * ph) > MAX_IMAGE_PIXELS:
                    raise HTTPException(status_code=400, detail=f"Image '{raw_name}' exceeds pixel limit")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Corrupt or unreadable image '{raw_name}'") from exc

        saved_paths.append(dest)
    return saved_paths


@router.post("/run/orbit")
async def trigger_duck_orbit(
    mesh_mode: str = Query("polar", pattern="^(polar|voxel)$"),
) -> Dict[str, Any]:
    async with _DUCKMAP_LOCK:
        try:
            return await run_in_threadpool(run_duck_orbit_scan, str(ORBIT_OUT), 12, True, mesh_mode)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Duck-Orbit scan failed: {exc}") from exc


@router.post("/scan/real")
async def upload_real_duck_scan(
    files: List[UploadFile] = File(...),
    camera_rotation_deg: int = Form(0),
    mesh_mode: str = Form("polar"),
) -> Dict[str, Any]:
    """
    Sim-to-real Mode 1 endpoint: uploads 4..40 real photos taken around an object placed
    on a printed DuckPad mat and runs millimeter-grounded watertight .STL & .GLB reconstruction.
    Supports per-board MicroDuck camera rotation (0/90/180/270) and 'polar' or 'voxel' mesher.
    """
    if len(files) < 4:
        raise HTTPException(status_code=400, detail="Please upload at least 4 overlapping photos of the DuckPad.")
    if len(files) > MAX_REAL_UPLOAD_FILES:
        raise HTTPException(status_code=400, detail=f"Too many files (max {MAX_REAL_UPLOAD_FILES}).")
    if mesh_mode not in ("polar", "voxel"):
        raise HTTPException(status_code=400, detail="mesh_mode must be 'polar' or 'voxel'")
    if int(camera_rotation_deg) % 360 not in (0, 90, 180, 270):
        raise HTTPException(status_code=400, detail="camera_rotation_deg must be 0, 90, 180, or 270")

    staging_dir = (DUCKMAP_OUT / f"_real_upload_{uuid.uuid4().hex[:8]}").resolve()
    staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        saved_paths = await _stage_uploaded_images(files, staging_dir)
        async with _DUCKMAP_LOCK:
            return await run_in_threadpool(
                run_real_duck_scan,
                saved_paths,
                str(ORBIT_OUT),
                None,
                False,
                int(camera_rotation_deg),
                1400,
                mesh_mode,
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Real DuckPad scan failed: {exc}") from exc
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


@router.post("/calibrate")
async def calibrate_duck_camera(
    files: List[UploadFile] = File(...),
    camera_rotation_deg: int = Form(0),
) -> Dict[str, Any]:
    """
    Calibrates exact camera intrinsics (fx, fy, cx, cy, k1, k2, p1, p2) from 4+ real
    photos of a printed DuckPad mat and persists `outputs/duckmap/assets/camera_profile.json`.
    """
    if len(files) < 4:
        raise HTTPException(status_code=400, detail="Upload at least 4 DuckPad views for lens calibration.")
    if len(files) > MAX_REAL_UPLOAD_FILES:
        raise HTTPException(status_code=400, detail=f"Too many files (max {MAX_REAL_UPLOAD_FILES}).")

    staging_dir = (DUCKMAP_OUT / f"_cal_upload_{uuid.uuid4().hex[:8]}").resolve()
    staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        saved_paths = await _stage_uploaded_images(files, staging_dir)
        profile_out = ASSETS_OUT / "camera_profile.json"
        async with _DUCKMAP_LOCK:
            return await run_in_threadpool(
                calibrate_camera_from_duckpad_images,
                saved_paths,
                int(camera_rotation_deg),
                1400,
                str(profile_out),
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"DuckPad calibration failed: {exc}") from exc
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


@router.post("/gps/localize")
async def localize_real_frame(
    file: UploadFile = File(...),
    camera_rotation_deg: int = Form(0),
) -> Dict[str, Any]:
    """
    Live single-frame Mode 2 Duck GPS endpoint (~20 ms): upload 1 real photo from
    MicroDuck / smartphone to recover 6-DOF pose, cliff geofence clearance, and dock bearing.
    """
    staging_dir = (DUCKMAP_OUT / f"_gps_upload_{uuid.uuid4().hex[:8]}").resolve()
    staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        saved_paths = await _stage_uploaded_images([file], staging_dir)
        profile_path = ASSETS_OUT / "camera_profile.json"
        return await run_in_threadpool(
            localize_single_photo_on_duckpad,
            str(saved_paths[0]),
            int(camera_rotation_deg),
            1400,
            str(profile_path) if profile_path.exists() else None,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Live Duck GPS failed: {exc}") from exc
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


@router.post("/run/patrol")
async def trigger_mac_lock_patrol() -> Dict[str, Any]:
    async with _DUCKMAP_LOCK:
        try:
            return await run_in_threadpool(run_patrol_gps_memory_and_diff, str(DUCKMAP_OUT))
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"DuckMap patrol failed: {exc}") from exc


@router.get("/memory/query")
async def query_memory(q: str = Query(..., min_length=1, max_length=120)) -> Dict[str, Any]:
    patrol_json = DUCKMAP_OUT / "patrol_sentinel_result.json"
    if not patrol_json.exists():
        raise HTTPException(status_code=404, detail="No patrol memory found yet. Run patrol first.")
    data = json.loads(patrol_json.read_text(encoding="utf-8"))
    objs = data.get("spatial_memory", {}).get("objects", [])
    return query_spatial_memory(objs, q)
