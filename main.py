"""
Image Captioning Web API — comparative demo + static UI.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.inference_hf import caption_image_key, compare_two, list_models  # noqa: E402

app = FastAPI(
    title="Image Captioning — Comparative Demo",
    description="Encoder–decoder image captioning (web demo with pretrained COCO models).",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = ROOT / "static"
if static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    index_path = static_dir / "index.html"
    if not index_path.is_file():
        return "<h1>Missing static/index.html</h1>"
    return index_path.read_text(encoding="utf-8")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/models")
def api_models() -> dict:
    return {"models": list_models()}


@app.post("/api/caption")
async def api_caption(
    file: UploadFile = File(...),
    model: str = Query("blip", description="blip or git"),
) -> dict:
    try:
        raw = await file.read()
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}") from e
    try:
        caption = caption_image_key(image, model.lower().strip())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}") from e
    return {"model": model, "caption": caption}


@app.post("/api/compare")
async def api_compare(file: UploadFile = File(...)) -> dict:
    try:
        raw = await file.read()
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}") from e
    try:
        results = compare_two(image)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}") from e
    return {"captions": results}
