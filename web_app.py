from __future__ import annotations

import ipaddress
import json
import logging
import math
import os
import sqlite3
import tempfile
import uuid
import zipfile
from collections import deque
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, StrictStr, validator
from starlette.background import BackgroundTask

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response

from detector import RTDETRDetector, Renderer
from dataset_store import (
    DatasetAnnotationConflictError,
    DatasetClassNotFoundError,
    DatasetImageNotFoundError,
    DatasetImagesNotFoundError,
    DatasetStore,
    DEFAULT_CLASS_COLOR,
    DetectionObjectNotFoundError,
    DetectionResultNotFoundError,
    DuplicateClassError,
    InvalidDatasetAnnotationError,
    InvalidDetectionReviewError,
    InspectionNotFoundError,
    InvalidInspectionTransitionError,
    InvalidInspectionUpdateError,
    NewDatasetAnnotation,
    NewDetectionObject,
    NewImage,
)
BASE_DIR = Path(__file__).parent
DEFAULT_MODEL = BASE_DIR / "models" / "rtdetr_model.pt"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_DATASET_UPLOAD_COUNT = 50
MAX_DATASET_BATCH_BYTES = 100 * 1024 * 1024
MAX_DATASET_DELETE_COUNT = 100
MAX_IMAGE_PIXELS = 40_000_000
IMAGE_FORMATS = {
    "JPEG": (".jpg", "image/jpeg"),
    "PNG": (".png", "image/png"),
    "WEBP": (".webp", "image/webp"),
}
DATA_DIRECTORY = Path(
    os.getenv("DATA_DIRECTORY", str(BASE_DIR / "data"))
).expanduser()
DATABASE_PATH = Path(
    os.getenv("DATASET_DB_PATH", str(DATA_DIRECTORY / "gallery.sqlite3"))
).expanduser()
STORAGE_DIRECTORY = Path(
    os.getenv("DATASET_STORAGE_DIR", str(DATA_DIRECTORY / "images"))
).expanduser()
dataset_store = DatasetStore(DATABASE_PATH, STORAGE_DIRECTORY)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Car Detection API",
    version="1.0"
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    logger.debug("Request validation failed for %s", request.url.path)
    details = "; ".join(str(error["msg"]) for error in exc.errors())
    return JSONResponse(
        status_code=422,
        content={"detail": details or "Invalid request parameters"},
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        "Unhandled API error for %s",
        request.url.path,
        exc_info=(type(exc), exc, exc.__traceback__),
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


frontend_origins = [
    origin.strip()
    for origin in os.getenv(
        "FRONTEND_ORIGINS",
        "http://localhost:5500,http://127.0.0.1:5500,http://localhost:5173,http://127.0.0.1:5173,http://localhost:5222,http://127.0.0.1:5222",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=frontend_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["*"],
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
    *,
    inspection_id: str | None = None,
    inspection_status: str | None = None,
    review_outcome: str | None = None,
    record_time: str | None = None,
    persist: bool = True,
) -> None:
    if inspection_status is None:
        inspection_status = {
            "Ready": "pending",
            "สำเร็จ": "completed",
            "ล้มเหลว": "failed",
        }.get(status)
    item_id = inspection_id or uuid.uuid4().hex
    item_time = record_time or datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    history.appendleft(
        {
            "id": item_id,
            "time": item_time,
            "channel": channel,
            "source": source,
            "cars": cars,
            "confidences": confidences,
            "status": status,
            "inspectionStatus": inspection_status,
            "reviewOutcome": review_outcome,
        }
    )
    if persist and channel != "System":
        dataset_store.create_inspection(
            inspection_id=item_id,
            time=item_time,
            channel=channel,
            source=source,
            cars=cars,
            confidences=confidences,
            legacy_status=status,
            status=inspection_status,
        )


def ensure_model_loaded() -> None:

    if detector.status.value == "Loaded":
        return

    detector.load()

def decode_supported_image(data: bytes) -> tuple[np.ndarray, str, str, int, int]:
    try:
        with Image.open(BytesIO(data)) as image:
            image_format = image.format
            image_width, image_height = image.size
            if image_format not in IMAGE_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail="Only JPEG, PNG, and WebP images are supported",
                )
            if image_width * image_height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions are too large",
                )
            image.verify()
    except HTTPException:
        raise
    except (
        Image.DecompressionBombError,
        OSError,
        UnidentifiedImageError,
        ValueError,
    ) as exc:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid supported image",
        ) from exc

    encoded = np.frombuffer(data, dtype=np.uint8)
    try:
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file could not be decoded as an image",
        ) from exc
    if frame is None or frame.size == 0:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file could not be decoded as an image",
        )

    extension, content_type = IMAGE_FORMATS[image_format]
    return frame, extension, content_type, image_width, image_height


def safe_original_filename(filename: str | None) -> str:
    basename = (filename or "image").replace("\\", "/").rsplit("/", 1)[-1].strip()
    printable = "".join(character for character in basename if character.isprintable())
    return printable[:255] or "image"


def serialize_dataset_image(image: dict, request: Request) -> dict:
    return {
        "id": image["id"],
        "filename": image["filename"],
        "imageUrl": str(
            request.url_for("get_dataset_image", image_id=image["id"])
        ),
        "source": image["source"],
        "status": image["status"],
        "labels": image["labels"],
        "width": image["width"],
        "height": image["height"],
        "updatedAt": image["updatedAt"],
    }


def serialize_detection_result(result: dict, request: Request) -> dict:
    image = result["image"]
    image_deleted = image["imageDeleted"]
    detections = [
        {**item, "reviewStatus": item["status"]}
        for item in result["objects"]
    ]
    image_url = (
        None
        if image_deleted
        else str(
            request.url_for("get_dataset_image", image_id=image["id"])
        )
    )
    return {
        "id": result["id"],
        "status": result["status"],
        "reviewStatus": result["status"],
        "createdAt": result["createdAt"],
        "reviewedAt": result["reviewedAt"],
        "feedbackExportedAt": result["feedbackExportedAt"],
        "modelName": "RT-DETR",
        "modelVersion": None,
        "imageDeleted": image_deleted,
        "imageUrl": image_url,
        "image": {
            "id": image["id"],
            "filename": image["filename"],
            "imageUrl": image_url,
            "imageDeleted": image_deleted,
            "contentType": image["contentType"],
            "width": image["width"],
            "height": image["height"],
        },
        "objects": detections,
        "detections": detections,
    }


class DatasetClassPayload(BaseModel):
    name: str
    color: StrictStr = DEFAULT_CLASS_COLOR


class DatasetAnnotationPayload(BaseModel):
    id: StrictStr | None = Field(default=None, min_length=1, max_length=64)
    classId: StrictStr = Field(min_length=1, max_length=64)
    x: float = Field(ge=0, le=1, allow_inf_nan=False)
    y: float = Field(ge=0, le=1, allow_inf_nan=False)
    width: float = Field(gt=0, le=1, allow_inf_nan=False)
    height: float = Field(gt=0, le=1, allow_inf_nan=False)

    @validator("x", "y", "width", "height", pre=True)
    def validate_numeric_coordinate(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Coordinates must be numbers")
        return value

    class Config:
        extra = "forbid"


class DatasetAnnotationsPayload(BaseModel):
    annotations: list[DatasetAnnotationPayload]

    class Config:
        extra = "forbid"


class DeleteDatasetImagesPayload(BaseModel):
    imageIds: list[str]


class CocoExportPayload(BaseModel):
    imageIds: list[StrictStr]

    class Config:
        extra = "forbid"


class InspectionUpdatePayload(BaseModel):
    status: Literal["pending", "processing", "completed", "failed"] | None = None
    review_outcome: Literal[
        "no_observations",
        "observations_found",
        "needs_more_information",
    ] | None = Field(default=None, alias="reviewOutcome")


class DetectionObjectReviewPayload(BaseModel):
    id: StrictStr = Field(min_length=1, max_length=64)
    status: Literal["accepted", "rejected", "corrected"]
    class_id: StrictStr | None = Field(
        default=None,
        alias="classId",
        min_length=1,
        max_length=64,
    )
    x: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    y: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    width: float | None = Field(default=None, gt=0, le=1, allow_inf_nan=False)
    height: float | None = Field(default=None, gt=0, le=1, allow_inf_nan=False)

    @validator("x", "y", "width", "height", pre=True)
    def validate_optional_numeric_coordinate(cls, value: object) -> object:
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float))
        ):
            raise ValueError("Coordinates must be numbers")
        return value

    class Config:
        extra = "forbid"


class DetectionReviewPayload(BaseModel):
    objects: list[DetectionObjectReviewPayload]

    class Config:
        extra = "forbid"


class LiveFrameDetection(BaseModel):
    className: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int


class LiveFrameDetectionResponse(BaseModel):
    detections: list[LiveFrameDetection]
    carCount: int


def ensure_local_caller(request: Request) -> None:
    client = request.client
    try:
        is_local = client is not None and ipaddress.ip_address(client.host).is_loopback
    except ValueError:
        is_local = False
    if not is_local:
        raise HTTPException(
            status_code=403,
            detail="This operation is only available to local API clients",
        )


@app.on_event("startup")
async def startup() -> None:

    dataset_store.initialize()
    add_history(
        "System",
        "RT-DETR",
        0,
        "Ready",
        [],
    )


@app.get("/api/history")
async def get_history(
    request: Request,
    search: str | None = Query(default=None, max_length=255),
    status: Literal["pending", "approved", "corrected"] | None = None,
    source: Literal["image", "video", "rtsp"] | None = None,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=300, ge=1, le=300),
) -> dict:
    fallback_statuses = {
        "pending": "Ready",
        "processing": "กำลังประมวลผล",
        "completed": "สำเร็จ",
        "failed": "ล้มเหลว",
    }
    ephemeral_items = [
        item
        for item in history
        if item["channel"] == "System"
        and status is None
        and source is None
        and (
            not search
            or search.casefold() in item["channel"].casefold()
            or search.casefold() in item["source"].casefold()
        )
    ]
    persistent_offset = max(offset - len(ephemeral_items), 0)
    persisted = dataset_store.search_inspection_history(
        search=search,
        status=status,
        source=source,
        offset=persistent_offset,
        limit=limit + len(ephemeral_items),
    )

    items = []
    for row in persisted["items"]:
        inspection_status = row["status"]
        if inspection_status is None and row["legacy_status"] == "Ready":
            inspection_status = "pending"
        image_deleted = row["image_deleted"]
        image_url = (
            str(
                request.url_for(
                    "get_dataset_image",
                    image_id=row["image_id"],
                )
            )
            if row["image_id"] is not None and not image_deleted
            else None
        )
        item = {
            "id": row["id"],
            "time": row["time"],
            "channel": row["channel"],
            "source": row["source"],
            "cars": row["cars"],
            "confidences": row["confidences"],
            "status": row["legacy_status"]
            or fallback_statuses.get(inspection_status, ""),
            "inspectionStatus": inspection_status,
            "reviewOutcome": row["review_outcome"],
            "detectionId": row["detection_id"],
            "thumbnailUrl": image_url,
            "fileName": row["filename"]
            or (
                row["source"]
                if row["source_type"] in ("image", "video")
                else None
            ),
            "sourceType": row["source_type"],
            "createdAt": row["time"],
            "detectedClasses": row["detected_classes"],
            "avgConfidence": row["avg_confidence"],
            "reviewStatus": row["detection_status"],
            "imageDeleted": image_deleted,
        }
        if row["detection_id"] is not None:
            item.update(
                {
                    "imageId": row["image_id"],
                    "imageUrl": image_url,
                }
            )
        items.append(item)

    for item in ephemeral_items:
        items.append(
            {
                **item,
                "detectionId": None,
                "thumbnailUrl": None,
                "fileName": None,
                "sourceType": None,
                "createdAt": item["time"],
                "detectedClasses": [],
                "avgConfidence": None,
                "reviewStatus": None,
            }
        )
    history_order = {
        item["id"]: index for index, item in enumerate(history)
    }
    items.sort(
        key=lambda item: (
            item["time"],
            -history_order.get(item["id"], len(history) + 1),
            item["id"],
        ),
        reverse=True,
    )
    relative_offset = offset - persistent_offset
    return {
        "items": items[relative_offset:relative_offset + limit],
        "total": persisted["total"] + len(ephemeral_items),
    }


@app.get("/api/monitoring/summary")
async def get_monitoring_summary() -> dict:
    return dataset_store.get_monitoring_summary()


@app.get("/api/dashboard/summary")
async def get_dashboard_summary(
    limit: int = Query(default=20, ge=1, le=100),
) -> dict:
    return dataset_store.get_dashboard_summary(limit=limit)


@app.patch("/api/history/{inspection_id}")
async def update_inspection(
    inspection_id: str,
    payload: InspectionUpdatePayload,
) -> dict:
    changes = payload.dict(exclude_unset=True)
    try:
        updated = dataset_store.update_inspection(
            inspection_id,
            status=changes.get("status"),
            review_outcome=changes.get("review_outcome"),
            update_status="status" in changes,
            update_review_outcome="review_outcome" in changes,
        )
    except InspectionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InvalidInspectionTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except InvalidInspectionUpdateError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    for item in history:
        if item["id"] == inspection_id:
            item["inspectionStatus"] = updated["status"]
            item["reviewOutcome"] = updated["review_outcome"]
            break
    return {
        "id": updated["id"],
        "status": updated["status"],
        "reviewOutcome": updated["review_outcome"],
    }


@app.get("/api/detections/{detection_id}")
async def get_detection_result(
    detection_id: str,
    request: Request,
) -> dict:
    result = dataset_store.get_detection_result(detection_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Detection result not found")
    return serialize_detection_result(result, request)


@app.delete("/api/detections/{detection_id}", status_code=204)
async def delete_detection_task(detection_id: str) -> Response:
    try:
        dataset_store.delete_detection_result(detection_id)
    except DetectionResultNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(status_code=204)


@app.put("/api/detections/{detection_id}/review")
async def review_detection_result(
    detection_id: str,
    payload: DetectionReviewPayload,
    request: Request,
) -> dict:
    objects = [
        item.model_dump(exclude_unset=True)
        if hasattr(item, "model_dump")
        else item.dict(exclude_unset=True)
        for item in payload.objects
    ]
    try:
        result = dataset_store.update_detection_review(
            detection_id,
            objects,
        )
    except (DetectionResultNotFoundError, DetectionObjectNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DatasetClassNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InvalidDetectionReviewError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return serialize_detection_result(result, request)


@app.post("/api/detections/{detection_id}/export-feedback")
async def export_detection_feedback(
    detection_id: str,
    request: Request,
) -> dict:
    try:
        exported = dataset_store.export_detection_feedback(detection_id)
    except DetectionResultNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DatasetClassNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InvalidDetectionReviewError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    image = dataset_store.get_image(exported["imageId"])
    if image is None:
        raise HTTPException(status_code=404, detail="Feedback image not found")
    return {
        **exported,
        "image": {
            "id": image["id"],
            "filename": image["filename"],
            "imageUrl": str(
                request.url_for("get_dataset_image", image_id=image["id"])
            ),
            "source": image["source"],
            "labels": image["labels"],
            "status": "labeled" if image["labels"] else "unlabeled",
            "width": image["width"],
            "height": image["height"],
        },
    }


@app.get("/api/dataset/images")
async def get_dataset_images(
    request: Request,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=12, ge=1, le=100),
    status: Literal["", "labeled", "unlabeled"] = "",
    search: str = Query(default="", max_length=200),
    source: Literal["", "upload", "feedback"] = "",
    class_id: str = Query(default="", alias="classId", max_length=64),
) -> dict:
    images, total = dataset_store.list_images(
        offset=offset,
        limit=limit,
        search=search,
        status=status,
        source=source,
        class_id=class_id,
    )
    return {
        "items": [
            serialize_dataset_image(image, request)
            for image in images
        ],
        "total": total,
    }


def create_coco_export_response(export_data: dict) -> FileResponse:
    category_ids = {
        category["id"]: index
        for index, category in enumerate(export_data["categories"], start=1)
    }
    image_ids = {
        image["id"]: index
        for index, image in enumerate(export_data["images"], start=1)
    }
    images_by_id = {
        image["id"]: image
        for image in export_data["images"]
    }
    coco = {
        "info": {"description": "Project RT dataset", "version": "1.0"},
        "licenses": [],
        "images": [
            {
                "id": image_ids[image["id"]],
                "file_name": f"images/{image['storage_name']}",
                "width": image["width"],
                "height": image["height"],
            }
            for image in export_data["images"]
        ],
        "annotations": [
            {
                "id": index,
                "image_id": image_ids[annotation["image_id"]],
                "category_id": category_ids[annotation["class_id"]],
                "bbox": [
                    annotation["x"]
                    * images_by_id[annotation["image_id"]]["width"],
                    annotation["y"]
                    * images_by_id[annotation["image_id"]]["height"],
                    annotation["width"]
                    * images_by_id[annotation["image_id"]]["width"],
                    annotation["height"]
                    * images_by_id[annotation["image_id"]]["height"],
                ],
                "area": (
                    annotation["width"]
                    * images_by_id[annotation["image_id"]]["width"]
                    * annotation["height"]
                    * images_by_id[annotation["image_id"]]["height"]
                ),
                "iscrowd": 0,
            }
            for index, annotation in enumerate(export_data["annotations"], start=1)
        ],
        "categories": [
            {
                "id": category_ids[category["id"]],
                "name": category["name"],
                "supercategory": "",
            }
            for category in export_data["categories"]
        ],
    }

    temporary_file = tempfile.NamedTemporaryFile(
        suffix=".zip",
        delete=False,
    )
    archive_path = Path(temporary_file.name)
    temporary_file.close()
    try:
        with zipfile.ZipFile(
            archive_path,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
        ) as archive:
            for image in export_data["images"]:
                image_path = dataset_store.image_path(image["storage_name"])
                if not image_path.is_file():
                    logger.error(
                        "Stored dataset image is missing during COCO export: %s",
                        image["id"],
                    )
                    raise HTTPException(
                        status_code=500,
                        detail="Stored dataset image is unavailable",
                    )
                archive.write(
                    image_path,
                    arcname=f"images/{image['storage_name']}",
                )
            archive.writestr(
                "annotations.json",
                json.dumps(coco, ensure_ascii=False, indent=2),
            )
    except Exception:
        archive_path.unlink(missing_ok=True)
        raise

    return FileResponse(
        archive_path,
        media_type="application/zip",
        filename="dataset-coco.zip",
        background=BackgroundTask(archive_path.unlink, missing_ok=True),
    )


@app.get("/api/dataset/export/coco")
async def export_dataset_coco() -> FileResponse:
    return create_coco_export_response(dataset_store.get_coco_export_data())


@app.post("/api/dataset/export/coco")
async def export_selected_dataset_coco(
    payload: CocoExportPayload,
) -> FileResponse:
    image_ids = payload.imageIds
    if not image_ids:
        raise HTTPException(status_code=422, detail="imageIds must not be empty")
    if any(not image_id.strip() or len(image_id) > 64 for image_id in image_ids):
        raise HTTPException(status_code=422, detail="imageIds contains an invalid ID")
    if len(set(image_ids)) != len(image_ids):
        raise HTTPException(status_code=422, detail="imageIds must be unique")

    try:
        export_data = dataset_store.get_coco_export_data(image_ids)
    except DatasetImagesNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    exportable_image_ids = {image["id"] for image in export_data["images"]}
    if exportable_image_ids != set(image_ids):
        raise HTTPException(
            status_code=422,
            detail=(
                "Each selected image must have bounding-box annotations or be "
                "an exported negative feedback image"
            ),
        )
    return create_coco_export_response(export_data)


@app.get("/images/{image_id}", name="get_dataset_image")
async def get_dataset_image(image_id: str) -> FileResponse:
    image = dataset_store.get_image(image_id)
    if image is None:
        raise HTTPException(status_code=404, detail="Image not found")
    image_path = dataset_store.image_path(image["storage_name"])
    if not image_path.is_file():
        logger.error("Stored dataset image is missing: %s", image_id)
        raise HTTPException(status_code=500, detail="Stored image is unavailable")
    return FileResponse(
        image_path,
        media_type=image["content_type"],
        headers={"Cache-Control": "no-cache"},
    )


@app.post("/api/dataset/images", status_code=201)
async def upload_dataset_images(
    request: Request,
    files: list[UploadFile] = File(...),
    class_id: str | None = Form(
        default=None,
        alias="classId",
        min_length=1,
        max_length=64,
    ),
) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="At least one image is required")
    if len(files) > MAX_DATASET_UPLOAD_COUNT:
        raise HTTPException(
            status_code=413,
            detail=f"No more than {MAX_DATASET_UPLOAD_COUNT} images may be uploaded at once",
        )

    prepared_images = []
    total_bytes = 0
    for uploaded_file in files:
        content = await uploaded_file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Each image must be no larger than 20 MB",
            )
        total_bytes += len(content)
        if total_bytes > MAX_DATASET_BATCH_BYTES:
            raise HTTPException(
                status_code=413,
                detail="The combined upload size must be no larger than 100 MB",
            )
        _, extension, content_type, width, height = decode_supported_image(content)
        prepared_images.append(
            NewImage(
                filename=safe_original_filename(uploaded_file.filename),
                content=content,
                extension=extension,
                content_type=content_type,
                width=width,
                height=height,
                source="upload",
            )
        )

    try:
        saved_images = dataset_store.create_images(
            prepared_images,
            class_id=class_id,
        )
    except DatasetClassNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Class not found") from exc
    except Exception as exc:
        logger.exception("Could not save uploaded dataset images")
        raise HTTPException(
            status_code=500,
            detail="Could not save uploaded images",
        ) from exc

    return {
        "items": [
            serialize_dataset_image(image, request)
            for image in saved_images
        ],
        "total": len(saved_images),
    }


@app.delete("/api/dataset/images")
async def delete_dataset_images(
    payload: DeleteDatasetImagesPayload,
    request: Request,
) -> dict:
    ensure_local_caller(request)
    image_ids = payload.imageIds
    if not image_ids:
        raise HTTPException(status_code=422, detail="imageIds must not be empty")
    if len(image_ids) > MAX_DATASET_DELETE_COUNT:
        raise HTTPException(
            status_code=413,
            detail=f"No more than {MAX_DATASET_DELETE_COUNT} images may be deleted at once",
        )
    if any(not image_id.strip() or len(image_id) > 64 for image_id in image_ids):
        raise HTTPException(status_code=422, detail="imageIds contains an invalid ID")
    if len(set(image_ids)) != len(image_ids):
        raise HTTPException(status_code=422, detail="imageIds must be unique")

    try:
        deleted_ids = dataset_store.delete_images(image_ids)
    except DatasetImagesNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except sqlite3.Error as exc:
        logger.exception("Could not delete dataset images and linked detections")
        raise HTTPException(
            status_code=500,
            detail="Could not delete dataset images",
        ) from exc

    return {"deleted": deleted_ids, "count": len(deleted_ids)}


@app.get("/api/dataset/images/{image_id}/annotations")
async def get_dataset_image_annotations(image_id: str) -> dict:
    try:
        annotations = dataset_store.get_annotations(image_id)
    except DatasetImageNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"annotations": annotations}


@app.put("/api/dataset/images/{image_id}/annotations")
async def replace_dataset_image_annotations(
    image_id: str,
    payload: DatasetAnnotationsPayload,
) -> dict:
    annotations = []
    for annotation in payload.annotations:
        if (
            annotation.x + annotation.width > 1
            or annotation.y + annotation.height > 1
        ):
            raise HTTPException(
                status_code=422,
                detail="Annotation box must be within the image bounds",
            )
        annotations.append(
            NewDatasetAnnotation(
                id=annotation.id,
                class_id=annotation.classId,
                x=annotation.x,
                y=annotation.y,
                width=annotation.width,
                height=annotation.height,
            )
        )

    try:
        saved_annotations = dataset_store.replace_annotations(
            image_id,
            annotations,
        )
    except DatasetImageNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DatasetClassNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DatasetAnnotationConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except InvalidDatasetAnnotationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"annotations": saved_annotations}


@app.get("/api/dataset/classes")
async def get_dataset_classes() -> dict:
    return {"items": dataset_store.list_classes()}


@app.post("/api/dataset/classes", status_code=201)
async def create_dataset_class(payload: DatasetClassPayload) -> dict:
    try:
        return dataset_store.create_class(payload.name, payload.color)
    except DuplicateClassError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.put("/api/dataset/classes/{class_id}")
async def update_dataset_class(
    class_id: str,
    payload: DatasetClassPayload,
) -> dict:
    fields_set = getattr(payload, "model_fields_set", None)
    if fields_set is None:
        fields_set = payload.__fields_set__
    color = (
        payload.color
        if "color" in fields_set
        else None
    )
    try:
        updated = dataset_store.update_class(
            class_id,
            payload.name,
            color,
        )
    except DuplicateClassError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="Class not found")
    return updated


@app.delete("/api/dataset/classes/{class_id}")
async def delete_dataset_class(class_id: str) -> dict:
    if not dataset_store.delete_class(class_id):
        raise HTTPException(status_code=404, detail="Class not found")
    return {"deleted": class_id}


@app.post(
    "/api/detect/frame",
    response_model=LiveFrameDetectionResponse,
)
async def detect_frame(
    file: UploadFile = File(...),
    conf: float = Query(default=0.5),
) -> LiveFrameDetectionResponse:
    if not math.isfinite(conf) or conf < 0.05 or conf > 0.95:
        raise HTTPException(
            status_code=400,
            detail="Confidence must be between 0.05 and 0.95",
        )

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image must be no larger than 20 MB",
        )

    frame, _, _, _, _ = decode_supported_image(data)

    try:
        ensure_model_loaded()
        detections = detector.detect_cars(frame, conf_threshold=conf)
    except Exception as exc:
        logger.exception("Live frame detection failed")
        raise HTTPException(
            status_code=500,
            detail="Live frame detection failed",
        ) from exc

    serialized_detections = [
        LiveFrameDetection(
            className=item.class_name,
            confidence=round(item.confidence, 3),
            x1=item.x1,
            y1=item.y1,
            x2=item.x2,
            y2=item.y2,
        )
        for item in detections
    ]
    return LiveFrameDetectionResponse(
        detections=serialized_detections,
        carCount=len(serialized_detections),
    )


@app.post("/api/detect/upload")
async def detect_upload(
    request: Request,
    file: UploadFile = File(...),
    conf: float = Query(default=0.5),
) -> JSONResponse:

    if not math.isfinite(conf) or conf < 0.05 or conf > 0.95:
        raise HTTPException(
            status_code=400,
            detail="Confidence must be between 0.05 and 0.95",
        )

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image must be no larger than 20 MB",
        )

    frame, extension, content_type, width, height = decode_supported_image(data)
    filename = safe_original_filename(file.filename)
    inspection_id = uuid.uuid4().hex
    pending_record = dataset_store.create_inspection(
        inspection_id=inspection_id,
        time=datetime.now().astimezone().isoformat(timespec="seconds"),
        channel="upload",
        source=filename,
        cars=0,
        confidences=[],
        legacy_status="",
        status="pending",
    )
    dataset_store.update_inspection(
        inspection_id,
        status="processing",
        update_status=True,
    )

    try:
        ensure_model_loaded()
        detections = detector.detect_cars(frame, conf_threshold=conf)
    except Exception as exc:
        dataset_store.update_inspection(
            inspection_id,
            status="failed",
            update_status=True,
        )
        add_history(
            "upload",
            filename,
            0,
            "ล้มเหลว",
            [],
            inspection_id=inspection_id,
            inspection_status="failed",
            record_time=pending_record["time"],
            persist=False,
        )
        logger.exception("Image detection failed")
        raise HTTPException(
            status_code=500,
            detail="Image detection failed",
        ) from exc

    confidence_values = [round(item.confidence, 3) for item in detections]
    try:
        result = dataset_store.create_detection_result(
            inspection_id,
            NewImage(
                filename=filename,
                content=data,
                extension=extension,
                content_type=content_type,
                width=width,
                height=height,
                source="upload",
            ),
            [
                NewDetectionObject(
                    model_class_id=item.class_id,
                    model_class_name=item.class_name,
                    confidence=item.confidence,
                    x=item.x1 / width,
                    y=item.y1 / height,
                    width=(item.x2 - item.x1) / width,
                    height=(item.y2 - item.y1) / height,
                )
                for item in detections
            ],
            confidence_values,
        )
    except Exception as exc:
        dataset_store.update_inspection(
            inspection_id,
            status="failed",
            update_status=True,
        )
        add_history(
            "upload",
            filename,
            0,
            "ล้มเหลว",
            [],
            inspection_id=inspection_id,
            inspection_status="failed",
            record_time=pending_record["time"],
            persist=False,
        )
        logger.exception("Could not save detection result")
        raise HTTPException(
            status_code=500,
            detail="Could not save detection result",
        ) from exc

    add_history(
        "upload",
        filename,
        len(detections),
        "สำเร็จ",
        confidence_values,
        inspection_id=inspection_id,
        inspection_status="completed",
        record_time=pending_record["time"],
        persist=False,
    )

    serialized_result = serialize_detection_result(result, request)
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
            "detectionId": result["id"],
            "reviewStatus": result["status"],
            "image": serialized_result["image"],
            "objects": serialized_result["objects"],
        }
    )