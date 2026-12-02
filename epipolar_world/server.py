"""FastAPI Studio Backend for EpipolarWorld3D (Hardened per Claude Endgegner Audit)."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image

from epipolar_world.pipeline import EpipolarWorldPipeline
from epipolar_world.synthetic_flatiron import generate_synthetic_flatiron_dataset
from duckmap.api import router as duckmap_router

# Guard against decompression bombs (P0-11)
Image.MAX_IMAGE_PIXELS = 50_000_000

ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT / "datasets"
OUTPUTS_DIR = ROOT / "outputs"
WEB_DIR = ROOT / "web"

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
DATASETS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_UPLOAD_FILES = 60
MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MB per image
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")

BUILTIN_DATASETS = [
    {
        "id": "flatiron_nyc",
        "name": "Flatiron Building — NYC (Real Multi-Angle)",
    },
    {
        "id": "flatiron_synthetic",
        "name": "Flatiron Building — 25° Synthetic Ground-Truth",
    },
]

_SCENE_LOCKS: Dict[str, asyncio.Lock] = {}


def _get_lock(key: str) -> asyncio.Lock:
    if key not in _SCENE_LOCKS:
        _SCENE_LOCKS[key] = asyncio.Lock()
    return _SCENE_LOCKS[key]


def _validate_safe_id(value: str, label: str = "id") -> str:
    if not value or not SAFE_ID_RE.fullmatch(value):
        raise HTTPException(status_code=400, detail=f"Invalid {label}: must match [A-Za-z0-9_-]{{1,64}}")
    return value


def _safe_child_dir(base: Path, child_id: str) -> Path:
    resolved_base = base.resolve()
    target = (resolved_base / child_id).resolve()
    if not target.is_relative_to(resolved_base) or target == resolved_base:
        raise HTTPException(status_code=400, detail="Path escapes allowed workspace directory")
    return target


def _list_images(directory: Path) -> List[Path]:
    if not directory.exists():
        return []
    files = [
        p for p in sorted(directory.iterdir())
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
    ]
    return files


app = FastAPI(title="EpipolarWorld3D Studio", version="0.2.0")

# Restricted local & private-LAN studio CORS (P1-8)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8765",
        "http://localhost:8765",
        "http://127.0.0.1:8766",
        "http://localhost:8766",
        "http://127.0.0.1:8768",
        "http://localhost:8768",
    ],
    allow_origin_regex=r"^http://(127\.0\.0\.1|localhost|[a-zA-Z0-9-]+\.(local|fritz\.box|lan)|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


app.include_router(duckmap_router)


@app.get("/api/health")
async def health() -> Dict[str, str]:
    return {"status": "ok", "version": "0.2.0"}


@app.get("/api/datasets")
async def list_datasets() -> List[Dict[str, Any]]:
    results = []
    for ds in BUILTIN_DATASETS:
        ds_id = ds["id"]
        ds_dir = DATASETS_DIR / ds_id
        out_json = OUTPUTS_DIR / ds_id / "world_scene.json"
        imgs = _list_images(ds_dir)
        results.append({
            "id": ds_id,
            "name": ds["name"],
            "num_images": len(imgs) if imgs else (10 if ds_id == "flatiron_synthetic" else 0),
            "reconstructed": out_json.exists(),
            "scene_url": f"/api/scenes/{ds_id}" if out_json.exists() else None,
        })
    return results


@app.get("/api/scenes")
async def list_scenes() -> List[Dict[str, Any]]:
    scenes = []
    for scene_dir in sorted(OUTPUTS_DIR.iterdir()):
        if not scene_dir.is_dir() or scene_dir.name.startswith("_"):
            continue
        json_path = scene_dir / "world_scene.json"
        if not json_path.exists():
            continue
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            scenes.append({
                "scene_id": data.get("scene_id", scene_dir.name),
                "name": data.get("name", scene_dir.name),
                "metrics": data.get("metrics", {}),
            })
        except Exception:
            continue
    return scenes


@app.get("/api/scenes/{scene_id}")
async def get_scene(scene_id: str) -> Dict[str, Any]:
    _validate_safe_id(scene_id, "scene_id")
    scene_dir = _safe_child_dir(OUTPUTS_DIR, scene_id)
    json_path = scene_dir / "world_scene.json"
    if not json_path.exists():
        raise HTTPException(status_code=404, detail=f"Scene '{scene_id}' not found")
    return json.loads(json_path.read_text(encoding="utf-8"))


@app.get("/api/scenes/{scene_id}/epipolar")
async def get_scene_epipolar(scene_id: str) -> List[Dict[str, Any]]:
    data = await get_scene(scene_id)
    return data.get("epipolar_pairs", [])


@app.post("/api/reconstruct/dataset/{dataset_id}")
async def reconstruct_dataset(dataset_id: str) -> Dict[str, Any]:
    _validate_safe_id(dataset_id, "dataset_id")
    ds_dir = _safe_child_dir(DATASETS_DIR, dataset_id)
    out_dir = _safe_child_dir(OUTPUTS_DIR, dataset_id)

    async with _get_lock(dataset_id):
        if dataset_id == "flatiron_synthetic":
            imgs = _list_images(ds_dir)
            if len(imgs) < 8:
                await run_in_threadpool(
                    generate_synthetic_flatiron_dataset,
                    str(ds_dir), 10, 800, 600, -0.18, 0.05
                )

        image_files = _list_images(ds_dir)
        if len(image_files) < 2:
            raise HTTPException(
                status_code=422,
                detail=f"Dataset '{dataset_id}' needs at least 2 images, found {len(image_files)}."
            )

        ds_meta = next((d for d in BUILTIN_DATASETS if d["id"] == dataset_id), None)
        scene_name = ds_meta["name"] if ds_meta else dataset_id
        max_dim = 800 if dataset_id == "flatiron_synthetic" else 1024

        try:
            pipeline = EpipolarWorldPipeline()
            await run_in_threadpool(
                pipeline.reconstruct,
                [str(p) for p in image_files],
                str(out_dir),
                dataset_id,
                scene_name,
                max_dim,
            )
        except (RuntimeError, FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Reconstruction failed: {exc}") from exc

        json_path = out_dir / "world_scene.json"
        if not json_path.exists():
            raise HTTPException(status_code=500, detail="Reconstruction completed without world_scene.json")
        return json.loads(json_path.read_text(encoding="utf-8"))


_UPLOAD_SEMAPHORE = asyncio.Semaphore(2)


@app.post("/api/reconstruct/upload")
async def reconstruct_upload(
    files: List[UploadFile] = File(...),
    scene_name: str = Form("Custom 3D World"),
) -> Dict[str, Any]:
    if len(files) < 2:
        raise HTTPException(status_code=400, detail="Please upload at least 2 overlapping photos.")
    if len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(status_code=400, detail=f"Too many files (max {MAX_UPLOAD_FILES}).")

    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", scene_name.strip().lower()).strip("_")[:28] or "custom"
    scene_id = f"{slug}_{uuid.uuid4().hex[:8]}"
    out_dir = _safe_child_dir(OUTPUTS_DIR, scene_id)
    upload_dir = (out_dir / "uploads").resolve()
    upload_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: List[str] = []
    try:
        for idx, up in enumerate(files):
            raw_name = Path(up.filename or "").name
            ext = Path(raw_name).suffix.lower()
            if not raw_name or ext not in ALLOWED_EXTENSIONS:
                raise HTTPException(status_code=400, detail=f"Unsupported or invalid image filename: '{up.filename}'")
            safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(raw_name).stem)[:48] or f"img_{idx:03d}"
            dest = (upload_dir / f"{idx:03d}_{safe_stem}{ext}").resolve()
            if not dest.is_relative_to(upload_dir):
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

            # P1-N4: Validate image header dimensions BEFORE OpenCV pixel decoding (guards decompression bombs)
            try:
                with Image.open(dest) as pil_im:
                    pw, ph = pil_im.size
                    if pw <= 0 or ph <= 0 or (pw * ph) > 50_000_000:
                        raise HTTPException(status_code=400, detail=f"Image '{raw_name}' exceeds pixel limit")
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Corrupt or unreadable image '{raw_name}'") from exc

            saved_paths.append(str(dest))

        async with _UPLOAD_SEMAPHORE:
            pipeline = EpipolarWorldPipeline()
            await run_in_threadpool(
                pipeline.reconstruct,
                saved_paths,
                str(out_dir),
                scene_id,
                scene_name.strip()[:80] or "Custom 3D World",
                1024,
            )
    except HTTPException:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise HTTPException(status_code=422, detail=f"Reconstruction failed: {exc}") from exc

    json_path = out_dir / "world_scene.json"
    if not json_path.exists():
        raise HTTPException(status_code=500, detail="Reconstruction completed without world_scene.json")
    return json.loads(json_path.read_text(encoding="utf-8"))


# Mount static directories LAST so /api/* routes always take precedence
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
app.mount("/datasets", StaticFiles(directory=str(DATASETS_DIR)), name="datasets")
if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765)
