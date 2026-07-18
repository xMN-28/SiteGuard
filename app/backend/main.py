from __future__ import annotations

import os
import shutil
import uuid
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse

from .ppe_detector import DISPLAY_GROUPS, PPEDetector
from .report import build_report

ROOT = Path(__file__).resolve().parents[2]
UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
DEFAULT_MODEL = ROOT / "models" / "best.pt"
FALLBACK_MODEL = ROOT / "dataset" / "results_yolov8n_100e" / "kaggle" / "working" / "runs" / "detect" / "train" / "weights" / "best.pt"

app = FastAPI(title="SiteGuard AI API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_detector() -> PPEDetector:
    model_path = Path(os.getenv("SITEGUARD_MODEL", DEFAULT_MODEL))
    if not model_path.exists() and FALLBACK_MODEL.exists():
        model_path = FALLBACK_MODEL
    if not model_path.exists():
        raise RuntimeError(f"No model found. Train first or set SITEGUARD_MODEL. Expected {DEFAULT_MODEL}")
    return PPEDetector(model_path=model_path, conf=float(os.getenv("SITEGUARD_CONF", "0.25")))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    show_people: bool = Form(True),
    show_helmets: bool = Form(True),
    show_vests: bool = Form(True),
    show_masks: bool = Form(False),
) -> dict:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload an image file.")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
    image_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    with image_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        display_classes = set()
        if show_people:
            display_classes.update(DISPLAY_GROUPS["people"])
        if show_helmets:
            display_classes.update(DISPLAY_GROUPS["helmets"])
        if show_vests:
            display_classes.update(DISPLAY_GROUPS["vests"])
        if show_masks:
            display_classes.update(DISPLAY_GROUPS["masks"])
        return get_detector().predict_image(image_path, OUTPUT_DIR, display_classes=display_classes)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/report", response_class=PlainTextResponse)
async def report(payload: dict) -> str:
    return build_report(payload)


@app.get("/outputs/{filename}")
def output_file(filename: str) -> FileResponse:
    path = OUTPUT_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Output not found.")
    return FileResponse(path)
