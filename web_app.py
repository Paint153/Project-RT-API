from __future__ import annotations

from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

from detector import RTDETRDetector, Renderer

BASE_DIR = Path(__file__).parent
DEFAULT_MODEL = BASE_DIR / "models" / "rtdetr_model.pt"

app = FastAPI(
    title="Car Detection Portal",
    version="1.0"
)

detector = RTDETRDetector(
    DEFAULT_MODEL,
    conf_threshold=0.5,
    imgsz=480
)

renderer = Renderer()

history: deque[dict] = deque(maxlen=300)


def add_history(
    channel: str,
    source: str,
    cars: int,
    status: str,
    confidences: list[float],
) -> None:

    history.appendleft(
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "channel": channel,
            "source": source,
            "cars": cars,
            "confidences": confidences,
            "status": status,
        }
    )


def ensure_model_loaded() -> None:

    if detector.status.value == "Loaded":
        return

    detector.load()


@app.on_event("startup")
async def startup() -> None:

    add_history(
        "System",
        "RT-DETR",
        0,
        "Ready",
        [],
    )


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:

    return HTMLResponse(
        (
            BASE_DIR /
            "web" /
            "index.html"
        ).read_text(
            encoding="utf-8"
        )
    )


@app.get("/api/history")
async def get_history() -> dict:

    return {
        "items": list(history)
    }


@app.post("/api/detect/upload")
async def detect_upload(
    file: UploadFile = File(...),
    conf: float = 0.5,
) -> JSONResponse:

    if conf < 0.05 or conf > 0.95:
        raise HTTPException(
            status_code=400,
            detail="Confidence must be between 0.05 and 0.95",
        )

    data = await file.read()

    encoded = np.frombuffer(
        data,
        dtype=np.uint8
    )

    frame = cv2.imdecode(
        encoded,
        cv2.IMREAD_COLOR
    )

    if frame is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid image",
        )

    detector.conf_threshold = conf

    try:

        ensure_model_loaded()

        detections = detector.detect_cars(
            frame
        )

    except Exception as exc:

        add_history(
            "Upload",
            file.filename or "image",
            0,
            f"Error: {exc}",
            [],
        )

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )

    add_history(
        "Upload",
        file.filename or "image",
        len(detections),
        "Completed",
        [
            round(item.confidence, 3)
            for item in detections
        ],
    )

    return JSONResponse(
        {
            "carCount": len(detections),
            "detections": [
                {
                    "x1": item.x1,
                    "y1": item.y1,
                    "x2": item.x2,
                    "y2": item.y2,
                    "confidence": round(
                        item.confidence,
                        3,
                    ),
                }
                for item in detections
            ],
        }
    )