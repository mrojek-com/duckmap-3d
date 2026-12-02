"""
FastAPI Router for DuckMap 3D (Sovereign Local-Only MicroDuck Spatial Engine).

Endpoints:
  GET  /api/duckmap/status          - Returns cached Mode 1 + Modes 2/3/5 results & privacy flag
  POST /api/duckmap/run/orbit       - Runs Mode 1 Duck-Orbit 3D Scanner -> watertight .stl & .glb
  POST /api/duckmap/run/patrol      - Runs Modes 2, 3 & 5 (Duck GPS, Spatial Memory, 3D Diff-World)
  GET  /api/duckmap/memory/query    - Queries Mode 3 local Spatial Memory ("Where are my keys?")
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Query
from fastapi.concurrency import run_in_threadpool

from duckmap.duckpad import generate_duckpad_texture
from duckmap.scanner import run_duck_orbit_scan
from duckmap.spatial_sentinel import query_spatial_memory, run_patrol_gps_memory_and_diff

ROOT = Path(__file__).resolve().parent.parent
DUCKMAP_OUT = ROOT / "outputs" / "duckmap"
ORBIT_OUT = DUCKMAP_OUT / "orbit_scan"
ASSETS_OUT = DUCKMAP_OUT / "assets"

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
    return {
        "sovereign_local_only": True,
        "orbit_ready": orbit_json.exists(),
        "patrol_ready": patrol_json.exists(),
        "duckpad_mat_url": "/outputs/duckmap/assets/duckpad_mat.png",
        "assets": {
            "cad_glb_available": cad_glb.exists(),
            "cad_glb_url": "/outputs/duckmap/assets/microduck_cad_articulated.glb" if cad_glb.exists() else None,
            "raw_stl_available": raw_stl.exists(),
            "raw_stl_url": "/outputs/duckmap/assets/microduck_3d_print.stl" if raw_stl.exists() else None,
        },
        "orbit": json.loads(orbit_json.read_text(encoding="utf-8")) if orbit_json.exists() else None,
        "patrol": json.loads(patrol_json.read_text(encoding="utf-8")) if patrol_json.exists() else None,
    }


@router.post("/run/orbit")
async def trigger_duck_orbit() -> Dict[str, Any]:
    async with _DUCKMAP_LOCK:
        try:
            return await run_in_threadpool(run_duck_orbit_scan, str(ORBIT_OUT), 12, True)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Duck-Orbit scan failed: {exc}") from exc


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
        raise HTTPException(status_code=404, detail="No Mac-Lock patrol memory found yet. Run patrol first.")
    data = json.loads(patrol_json.read_text(encoding="utf-8"))
    objs = data.get("spatial_memory", {}).get("objects", [])
    return query_spatial_memory(objs, q)
