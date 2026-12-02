"""FastAPI Server for DuckMap 3D — Sovereign Local-Only MicroDuck Spatial Studio."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from duckmap.api import router as duckmap_router

# Guard against decompression bombs
Image.MAX_IMAGE_PIXELS = 50_000_000

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = ROOT / "outputs"
WEB_DIR = ROOT / "web"

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="DuckMap 3D Studio", version="0.2.0")

# Restricted local & private-LAN studio CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8765",
        "http://localhost:8765",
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
    return {"status": "ok", "service": "duckmap-3d", "version": "0.2.0"}


@app.get("/duckmap.html", include_in_schema=False)
async def duckmap_html_alias() -> FileResponse:
    """Backward-compatible alias serving DuckMap 3D Studio at /duckmap.html as well as /."""
    return FileResponse(WEB_DIR / "index.html")


# Mount static directories LAST so /api/* routes always take precedence
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8768)
