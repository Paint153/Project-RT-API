from __future__ import annotations

import json
import math
import re
import sqlite3
import unicodedata
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Generator, Sequence


INSPECTION_STATUSES = frozenset(
    {"pending", "processing", "completed", "failed"}
)
REVIEW_OUTCOMES = frozenset(
    {"no_observations", "observations_found", "needs_more_information"}
)
DEFAULT_CLASS_COLOR = "#e54b43"
HISTORY_SOURCE_CATEGORY_SQL = """
CASE
    WHEN lower(i.channel) LIKE '%rtsp%'
        OR lower(i.source) LIKE 'rtsp://%'
        THEN 'rtsp'
    WHEN lower(i.channel) LIKE 'video%'
        OR lower(i.source) LIKE '%.mp4'
        OR lower(i.source) LIKE '%.mov'
        OR lower(i.source) LIKE '%.avi'
        OR lower(i.source) LIKE '%.mkv'
        OR lower(i.source) LIKE '%.webm'
        THEN 'video'
    WHEN d.id IS NOT NULL
        OR lower(i.channel) IN ('upload', 'image')
        OR lower(i.source) LIKE '%.jpg'
        OR lower(i.source) LIKE '%.jpeg'
        OR lower(i.source) LIKE '%.png'
        OR lower(i.source) LIKE '%.webp'
        THEN 'image'
    ELSE NULL
END
"""


@dataclass(frozen=True)
class NewImage:
    filename: str
    content: bytes
    extension: str
    content_type: str
    width: int
    height: int
    source: str = "upload"


@dataclass(frozen=True)
class NewDatasetAnnotation:
    class_id: str
    x: float
    y: float
    width: float
    height: float
    id: str | None = None


@dataclass(frozen=True)
class NewDetectionObject:
    model_class_id: int
    model_class_name: str
    confidence: float
    x: float
    y: float
    width: float
    height: float


class DuplicateClassError(ValueError):
    pass


class DetectionResultNotFoundError(LookupError):
    pass


class DetectionObjectNotFoundError(LookupError):
    pass


class InvalidDetectionReviewError(ValueError):
    pass


class DatasetImageNotFoundError(LookupError):
    pass


class DatasetClassNotFoundError(LookupError):
    pass


class InvalidDatasetAnnotationError(ValueError):
    pass


class DatasetAnnotationConflictError(ValueError):
    pass


class DatasetImagesNotFoundError(LookupError):
    pass


class InspectionNotFoundError(LookupError):
    pass


class InvalidInspectionUpdateError(ValueError):
    pass


class InvalidInspectionTransitionError(InvalidInspectionUpdateError):
    pass


class DatasetStore:
    def __init__(self, database_path: Path, storage_directory: Path):
        self.database_path = database_path
        self.storage_directory = storage_directory

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage_directory.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS images (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    storage_name TEXT NOT NULL UNIQUE,
                    content_type TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    source TEXT NOT NULL CHECK (source IN ('upload', 'feedback')),
                    created_at TEXT NOT NULL,
                    updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS detection_staging_images (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    storage_name TEXT NOT NULL UNIQUE,
                    content_type TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS classes (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    name_key TEXT NOT NULL UNIQUE,
                    color TEXT NOT NULL DEFAULT '#e54b43'
                );
                CREATE TABLE IF NOT EXISTS image_labels (
                    image_id TEXT NOT NULL REFERENCES images(id) ON DELETE CASCADE,
                    class_id TEXT NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
                    PRIMARY KEY (image_id, class_id)
                );
                CREATE TABLE IF NOT EXISTS annotations (
                    id TEXT PRIMARY KEY,
                    image_id TEXT NOT NULL REFERENCES images(id) ON DELETE CASCADE,
                    class_id TEXT NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
                    x REAL NOT NULL CHECK (x >= 0 AND x <= 1),
                    y REAL NOT NULL CHECK (y >= 0 AND y <= 1),
                    width REAL NOT NULL CHECK (width > 0 AND width <= 1),
                    height REAL NOT NULL CHECK (height > 0 AND height <= 1),
                    CHECK (x + width <= 1),
                    CHECK (y + height <= 1)
                );
                CREATE INDEX IF NOT EXISTS idx_images_created
                    ON images(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_image_labels_class
                    ON image_labels(class_id, image_id);
                CREATE INDEX IF NOT EXISTS idx_annotations_image
                    ON annotations(image_id);
                CREATE INDEX IF NOT EXISTS idx_annotations_class
                    ON annotations(class_id);
                """
            )
            schema_version = connection.execute("PRAGMA user_version").fetchone()[0]
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS inspection_history (
                    id TEXT PRIMARY KEY,
                    time TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    source TEXT NOT NULL,
                    cars INTEGER NOT NULL CHECK (cars >= 0),
                    confidences TEXT NOT NULL,
                    legacy_status TEXT NOT NULL,
                    status TEXT CHECK (
                        status IS NULL OR status IN (
                            'pending', 'processing', 'completed', 'failed'
                        )
                    ),
                    review_outcome TEXT CHECK (
                        review_outcome IS NULL OR review_outcome IN (
                            'no_observations',
                            'observations_found',
                            'needs_more_information'
                        )
                    ),
                    CHECK (
                        review_outcome IS NULL OR status = 'completed'
                    )
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_inspection_history_time
                ON inspection_history(time DESC, id DESC)
                """
            )
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS detection_results (
                    id TEXT PRIMARY KEY
                        REFERENCES inspection_history(id) ON DELETE CASCADE,
                    image_id TEXT UNIQUE
                        REFERENCES images(id) ON DELETE RESTRICT,
                    staged_image_id TEXT UNIQUE
                        REFERENCES detection_staging_images(id) ON DELETE RESTRICT,
                    review_status TEXT NOT NULL CHECK (
                        review_status IN ('pending', 'approved', 'corrected')
                    ),
                    reviewed_at TEXT,
                    feedback_exported_at TEXT,
                    CHECK (
                        (image_id IS NOT NULL AND staged_image_id IS NULL)
                        OR (image_id IS NULL AND staged_image_id IS NOT NULL)
                    )
                );
                CREATE TABLE IF NOT EXISTS detection_objects (
                    id TEXT PRIMARY KEY,
                    detection_id TEXT NOT NULL
                        REFERENCES detection_results(id) ON DELETE CASCADE,
                    model_class_id INTEGER NOT NULL,
                    model_class_name TEXT NOT NULL,
                    detected_class_id TEXT REFERENCES classes(id) ON DELETE SET NULL,
                    class_id TEXT REFERENCES classes(id) ON DELETE SET NULL,
                    confidence REAL NOT NULL CHECK (
                        confidence >= 0 AND confidence <= 1
                    ),
                    detected_x REAL NOT NULL CHECK (detected_x >= 0),
                    detected_y REAL NOT NULL CHECK (detected_y >= 0),
                    detected_width REAL NOT NULL CHECK (detected_width > 0),
                    detected_height REAL NOT NULL CHECK (detected_height > 0),
                    x REAL NOT NULL CHECK (x >= 0),
                    y REAL NOT NULL CHECK (y >= 0),
                    width REAL NOT NULL CHECK (width > 0),
                    height REAL NOT NULL CHECK (height > 0),
                    review_status TEXT NOT NULL CHECK (
                        review_status IN (
                            'pending', 'accepted', 'rejected', 'corrected'
                        )
                    ),
                    CHECK (detected_x + detected_width <= 1),
                    CHECK (detected_y + detected_height <= 1),
                    CHECK (x + width <= 1),
                    CHECK (y + height <= 1)
                );
                CREATE INDEX IF NOT EXISTS idx_detection_objects_result
                    ON detection_objects(detection_id);
                """
            )
            if schema_version < 2:
                connection.execute("PRAGMA user_version = 2")
            class_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(classes)")
            }
            if "color" not in class_columns:
                connection.execute(
                    "ALTER TABLE classes ADD COLUMN color TEXT NOT NULL "
                    "DEFAULT '#e54b43'"
                )
            if connection.execute("PRAGMA user_version").fetchone()[0] < 3:
                connection.execute("PRAGMA user_version = 3")
            if connection.execute("PRAGMA user_version").fetchone()[0] < 4:
                connection.execute("PRAGMA user_version = 4")
            image_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(images)")
            }
            if "deleted_at" not in image_columns:
                connection.execute("ALTER TABLE images ADD COLUMN deleted_at TEXT")
            if connection.execute("PRAGMA user_version").fetchone()[0] < 5:
                connection.execute("PRAGMA user_version = 5")
            if connection.execute("PRAGMA user_version").fetchone()[0] < 6:
                connection.execute("DROP TABLE IF EXISTS roboflow_uploads")
                connection.execute("PRAGMA user_version = 6")
            detection_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(detection_results)"
                )
            }
            if "staged_image_id" not in detection_columns:
                connection.execute(
                    """
                    CREATE TABLE detection_results_new (
                        id TEXT PRIMARY KEY
                            REFERENCES inspection_history(id) ON DELETE CASCADE,
                        image_id TEXT UNIQUE
                            REFERENCES images(id) ON DELETE RESTRICT,
                        staged_image_id TEXT UNIQUE
                            REFERENCES detection_staging_images(id) ON DELETE RESTRICT,
                        review_status TEXT NOT NULL CHECK (
                            review_status IN ('pending', 'approved', 'corrected')
                        ),
                        reviewed_at TEXT,
                        feedback_exported_at TEXT,
                        CHECK (
                            (image_id IS NOT NULL AND staged_image_id IS NULL)
                            OR (image_id IS NULL AND staged_image_id IS NOT NULL)
                        )
                    )
                    """
                )
                connection.execute(
                    """
                    INSERT INTO detection_results_new (
                        id, image_id, staged_image_id, review_status,
                        reviewed_at, feedback_exported_at
                    )
                    SELECT
                        id, image_id, NULL, review_status,
                        reviewed_at, feedback_exported_at
                    FROM detection_results
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE detection_objects_new (
                        id TEXT PRIMARY KEY,
                        detection_id TEXT NOT NULL
                            REFERENCES detection_results_new(id) ON DELETE CASCADE,
                        model_class_id INTEGER NOT NULL,
                        model_class_name TEXT NOT NULL,
                        detected_class_id TEXT REFERENCES classes(id) ON DELETE SET NULL,
                        class_id TEXT REFERENCES classes(id) ON DELETE SET NULL,
                        confidence REAL NOT NULL CHECK (
                            confidence >= 0 AND confidence <= 1
                        ),
                        detected_x REAL NOT NULL CHECK (detected_x >= 0),
                        detected_y REAL NOT NULL CHECK (detected_y >= 0),
                        detected_width REAL NOT NULL CHECK (detected_width > 0),
                        detected_height REAL NOT NULL CHECK (detected_height > 0),
                        x REAL NOT NULL CHECK (x >= 0),
                        y REAL NOT NULL CHECK (y >= 0),
                        width REAL NOT NULL CHECK (width > 0),
                        height REAL NOT NULL CHECK (height > 0),
                        review_status TEXT NOT NULL CHECK (
                            review_status IN (
                                'pending', 'accepted', 'rejected', 'corrected'
                            )
                        ),
                        CHECK (detected_x + detected_width <= 1),
                        CHECK (detected_y + detected_height <= 1),
                        CHECK (x + width <= 1),
                        CHECK (y + height <= 1)
                    )
                    """
                )
                connection.execute(
                    """
                    INSERT INTO detection_objects_new
                    SELECT * FROM detection_objects
                    """
                )
                connection.execute("DROP TABLE detection_objects")
                connection.execute("DROP TABLE detection_results")
                connection.execute(
                    "ALTER TABLE detection_results_new RENAME TO detection_results"
                )
                connection.execute(
                    "ALTER TABLE detection_objects_new RENAME TO detection_objects"
                )
                connection.execute(
                    """
                    CREATE INDEX idx_detection_objects_result
                    ON detection_objects(detection_id)
                    """
                )
            if connection.execute("PRAGMA user_version").fetchone()[0] < 7:
                connection.execute("PRAGMA user_version = 7")

    def create_inspection(
        self,
        *,
        inspection_id: str,
        time: str,
        channel: str,
        source: str,
        cars: int,
        confidences: Sequence[float],
        legacy_status: str,
        status: str | None,
    ) -> dict:
        if status is not None and status not in INSPECTION_STATUSES:
            raise InvalidInspectionUpdateError("Invalid inspection status")
        if cars < 0:
            raise ValueError("Vehicle count must not be negative")
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO inspection_history (
                    id, time, channel, source, cars, confidences,
                    legacy_status, status, review_outcome
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    inspection_id,
                    time,
                    channel,
                    source,
                    cars,
                    json.dumps(list(confidences)),
                    legacy_status,
                    status,
                ),
            )
        return {
            "id": inspection_id,
            "time": time,
            "channel": channel,
            "source": source,
            "cars": cars,
            "confidences": list(confidences),
            "legacy_status": legacy_status,
            "status": status,
            "review_outcome": None,
        }

    def update_inspection(
        self,
        inspection_id: str,
        *,
        status: str | None = None,
        review_outcome: str | None = None,
        update_status: bool = False,
        update_review_outcome: bool = False,
    ) -> dict:
        if status is not None and status not in INSPECTION_STATUSES:
            raise InvalidInspectionUpdateError("Invalid inspection status")
        if review_outcome is not None and review_outcome not in REVIEW_OUTCOMES:
            raise InvalidInspectionUpdateError("Invalid review outcome")
        if not update_status and not update_review_outcome:
            raise InvalidInspectionUpdateError("At least one field must be provided")

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM inspection_history WHERE id = ?",
                (inspection_id,),
            ).fetchone()
            if row is None:
                raise InspectionNotFoundError("Inspection not found")

            current_status = row["status"]
            if current_status is None and row["legacy_status"] == "Ready":
                current_status = "pending"
            target_status = status if update_status else current_status

            if update_status:
                if status is None:
                    raise InvalidInspectionUpdateError("Status must not be null")
                if current_status is None:
                    if status != "pending":
                        raise InvalidInspectionTransitionError(
                            "Unknown inspection status can only be set to pending"
                        )
                elif status != current_status:
                    allowed_next = {
                        "pending": {"processing", "failed"},
                        "processing": {"completed", "failed"},
                        "completed": set(),
                        "failed": set(),
                    }
                    if status not in allowed_next[current_status]:
                        raise InvalidInspectionTransitionError(
                            f"Cannot change status from {current_status} to {status}"
                        )

            if update_review_outcome:
                if review_outcome is None:
                    raise InvalidInspectionUpdateError(
                        "Review outcome must not be null"
                    )
                if target_status != "completed":
                    raise InvalidInspectionTransitionError(
                        "Review outcome can only be set for completed inspections"
                    )

            assignments = []
            values: list[object] = []
            if update_status:
                assignments.append("status = ?")
                values.append(status)
            if update_review_outcome:
                assignments.append("review_outcome = ?")
                values.append(review_outcome)
            values.append(inspection_id)
            connection.execute(
                f"UPDATE inspection_history SET {', '.join(assignments)} WHERE id = ?",
                values,
            )

            updated = connection.execute(
                "SELECT * FROM inspection_history WHERE id = ?",
                (inspection_id,),
            ).fetchone()
        return dict(updated)

    def complete_inspection(
        self,
        inspection_id: str,
        *,
        cars: int,
        confidences: Sequence[float],
    ) -> None:
        if cars < 0:
            raise ValueError("Vehicle count must not be negative")
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT status FROM inspection_history WHERE id = ?",
                (inspection_id,),
            ).fetchone()
            if row is None:
                raise InspectionNotFoundError("Inspection not found")
            if row["status"] != "processing":
                raise InvalidInspectionUpdateError(
                    "Only processing inspections can be completed"
                )
            connection.execute(
                """
                UPDATE inspection_history
                SET status = 'completed', cars = ?, confidences = ?
                WHERE id = ?
                """,
                (cars, json.dumps(list(confidences)), inspection_id),
            )

    @staticmethod
    def _is_valid_normalized_box(
        x: object,
        y: object,
        width: object,
        height: object,
    ) -> bool:
        coordinates = (x, y, width, height)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or (
                isinstance(value, float)
                and not math.isfinite(value)
            )
            for value in coordinates
        ):
            return False
        return (
            0 <= x <= 1
            and 0 <= y <= 1
            and 0 < width <= 1
            and 0 < height <= 1
            and x + width <= 1
            and y + height <= 1
        )

    def create_detection_result(
        self,
        inspection_id: str,
        image: NewImage,
        objects: Sequence[NewDetectionObject],
        confidences: Sequence[float],
    ) -> dict:
        image_id = uuid.uuid4().hex
        storage_name = f"{image_id}{image.extension}"
        image_path = self.image_path(storage_name)
        self.storage_directory.mkdir(parents=True, exist_ok=True)

        for item in objects:
            if (
                isinstance(item.model_class_id, bool)
                or not isinstance(item.model_class_id, int)
                or not isinstance(item.model_class_name, str)
                or not item.model_class_name.strip()
                or isinstance(item.confidence, bool)
                or not isinstance(item.confidence, (int, float))
                or not math.isfinite(item.confidence)
                or not 0 <= item.confidence <= 1
                or not self._is_valid_normalized_box(
                    item.x,
                    item.y,
                    item.width,
                    item.height,
                )
            ):
                raise InvalidDetectionReviewError(
                    "Detection contains an invalid object"
                )

        written = False
        try:
            with image_path.open("xb") as output:
                written = True
                output.write(image.content)
            now = datetime.now().astimezone().isoformat(timespec="microseconds")
            result_status = "pending" if objects else "approved"
            with self._connection() as connection:
                connection.execute("BEGIN IMMEDIATE")
                inspection = connection.execute(
                    "SELECT status FROM inspection_history WHERE id = ?",
                    (inspection_id,),
                ).fetchone()
                if inspection is None:
                    raise InspectionNotFoundError("Inspection not found")
                if inspection["status"] != "processing":
                    raise InvalidDetectionReviewError(
                        "Inspection is not processing"
                    )

                connection.execute(
                    """
                    INSERT INTO detection_staging_images (
                        id, filename, storage_name, content_type, width, height,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        image_id,
                        image.filename,
                        storage_name,
                        image.content_type,
                        image.width,
                        image.height,
                        now,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO detection_results (
                        id, image_id, staged_image_id, review_status,
                        reviewed_at, feedback_exported_at
                    ) VALUES (?, NULL, ?, ?, NULL, NULL)
                    """,
                    (inspection_id, image_id, result_status),
                )

                saved_objects = []
                for item in objects:
                    model_class_name = unicodedata.normalize(
                        "NFC",
                        item.model_class_name.strip(),
                    )
                    class_row = connection.execute(
                        "SELECT id FROM classes WHERE name_key = ?",
                        (model_class_name.casefold(),),
                    ).fetchone()
                    class_id = class_row["id"] if class_row is not None else None
                    object_row = {
                        "id": uuid.uuid4().hex,
                        "detection_id": inspection_id,
                        "model_class_id": item.model_class_id,
                        "model_class_name": model_class_name,
                        "detected_class_id": class_id,
                        "class_id": class_id,
                        "confidence": float(item.confidence),
                        "detected_x": float(item.x),
                        "detected_y": float(item.y),
                        "detected_width": float(item.width),
                        "detected_height": float(item.height),
                        "x": float(item.x),
                        "y": float(item.y),
                        "width": float(item.width),
                        "height": float(item.height),
                        "review_status": "pending",
                    }
                    saved_objects.append(object_row)

                connection.executemany(
                    """
                    INSERT INTO detection_objects (
                        id, detection_id, model_class_id, model_class_name,
                        detected_class_id, class_id, confidence,
                        detected_x, detected_y, detected_width, detected_height,
                        x, y, width, height, review_status
                    ) VALUES (
                        :id, :detection_id, :model_class_id, :model_class_name,
                        :detected_class_id, :class_id, :confidence,
                        :detected_x, :detected_y, :detected_width, :detected_height,
                        :x, :y, :width, :height, :review_status
                    )
                    """,
                    saved_objects,
                )
                connection.execute(
                    """
                    UPDATE inspection_history
                    SET cars = ?, confidences = ?, legacy_status = 'สำเร็จ',
                        status = 'completed'
                    WHERE id = ?
                    """,
                    (
                        len(objects),
                        json.dumps(list(confidences)),
                        inspection_id,
                    ),
                )
        except Exception:
            if written:
                image_path.unlink(missing_ok=True)
            raise

        result = self.get_detection_result(inspection_id)
        if result is None:
            raise RuntimeError("Detection result was not saved")
        return result

    def delete_detection_result(self, detection_id: str) -> None:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            result = connection.execute(
                """
                SELECT image_id, staged_image_id
                FROM detection_results
                WHERE id = ?
                """,
                (detection_id,),
            ).fetchone()
            if result is None:
                raise DetectionResultNotFoundError("Detection result not found")

            image_id = result["image_id"]
            if image_id is not None:
                connection.execute(
                    "DELETE FROM annotations WHERE image_id = ?",
                    (image_id,),
                )
                connection.execute(
                    "DELETE FROM image_labels WHERE image_id = ?",
                    (image_id,),
                )
            connection.execute(
                "DELETE FROM inspection_history WHERE id = ?",
                (detection_id,),
            )
            if result["staged_image_id"] is not None:
                connection.execute(
                    "DELETE FROM detection_staging_images WHERE id = ?",
                    (result["staged_image_id"],),
                )

    def get_detection_result(self, detection_id: str) -> dict | None:
        with self._connection() as connection:
            result_row = connection.execute(
                """
                SELECT
                    d.id, COALESCE(d.image_id, d.staged_image_id) AS image_id,
                    d.review_status, d.reviewed_at, d.feedback_exported_at,
                    COALESCE(i.filename, s.filename) AS filename,
                    COALESCE(i.storage_name, s.storage_name) AS storage_name,
                    COALESCE(i.content_type, s.content_type) AS content_type,
                    COALESCE(i.width, s.width) AS width,
                    COALESCE(i.height, s.height) AS height,
                    i.deleted_at,
                    h.time AS created_at
                FROM detection_results d
                LEFT JOIN images i ON i.id = d.image_id
                LEFT JOIN detection_staging_images s
                    ON s.id = d.staged_image_id
                JOIN inspection_history h ON h.id = d.id
                WHERE d.id = ?
                """,
                (detection_id,),
            ).fetchone()
            if result_row is None:
                return None
            object_rows = connection.execute(
                """
                SELECT
                    o.id, o.model_class_id, o.model_class_name,
                    o.class_id, COALESCE(c.name, o.model_class_name) AS class_name,
                    o.confidence, o.x, o.y, o.width, o.height, o.review_status
                FROM detection_objects o
                LEFT JOIN classes c ON c.id = o.class_id
                WHERE o.detection_id = ?
                ORDER BY o.rowid
                """,
                (detection_id,),
            ).fetchall()

        return {
            "id": result_row["id"],
            "status": result_row["review_status"],
            "createdAt": result_row["created_at"],
            "reviewedAt": result_row["reviewed_at"],
            "feedbackExportedAt": result_row["feedback_exported_at"],
            "image": {
                "id": result_row["image_id"],
                "filename": result_row["filename"],
                "storageName": result_row["storage_name"],
                "contentType": result_row["content_type"],
                "width": result_row["width"],
                "height": result_row["height"],
                "imageDeleted": result_row["deleted_at"] is not None,
            },
            "objects": [
                {
                    "id": row["id"],
                    "classId": row["class_id"],
                    "className": row["class_name"],
                    "modelClassId": row["model_class_id"],
                    "confidence": row["confidence"],
                    "x": row["x"],
                    "y": row["y"],
                    "width": row["width"],
                    "height": row["height"],
                    "status": row["review_status"],
                }
                for row in object_rows
            ],
        }

    def update_detection_review(
        self,
        detection_id: str,
        objects: Sequence[dict],
    ) -> dict:
        object_ids = [item["id"] for item in objects]
        if len(object_ids) != len(set(object_ids)):
            raise InvalidDetectionReviewError("Object IDs must be unique")

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            detection = connection.execute(
                "SELECT id FROM detection_results WHERE id = ?",
                (detection_id,),
            ).fetchone()
            if detection is None:
                raise DetectionResultNotFoundError("Detection result not found")

            existing_rows = connection.execute(
                """
                SELECT * FROM detection_objects
                WHERE detection_id = ?
                """,
                (detection_id,),
            ).fetchall()
            existing_by_id = {row["id"]: row for row in existing_rows}
            missing_ids = set(object_ids) - set(existing_by_id)
            if missing_ids:
                raise DetectionObjectNotFoundError("Detection object not found")

            for item in objects:
                row = existing_by_id[item["id"]]
                status = item["status"]
                if status not in {"accepted", "rejected", "corrected"}:
                    raise InvalidDetectionReviewError(
                        "Review status must be accepted, rejected, or corrected"
                    )
                class_id = item.get("class_id", row["class_id"])
                if class_id is not None and connection.execute(
                    "SELECT 1 FROM classes WHERE id = ?",
                    (class_id,),
                ).fetchone() is None:
                    raise DatasetClassNotFoundError("Class not found")

                box = {
                    coordinate: item.get(coordinate, row[coordinate])
                    for coordinate in ("x", "y", "width", "height")
                }
                if not self._is_valid_normalized_box(
                    box["x"],
                    box["y"],
                    box["width"],
                    box["height"],
                ):
                    raise InvalidDetectionReviewError(
                        "Bounding box must be normalized and within the image"
                    )
                changed_this_request = (
                    class_id != row["class_id"]
                    or box["x"] != row["x"]
                    or box["y"] != row["y"]
                    or box["width"] != row["width"]
                    or box["height"] != row["height"]
                )
                corrected = (
                    class_id != row["detected_class_id"]
                    or box["x"] != row["detected_x"]
                    or box["y"] != row["detected_y"]
                    or box["width"] != row["detected_width"]
                    or box["height"] != row["detected_height"]
                )
                if status == "rejected" and changed_this_request:
                    raise InvalidDetectionReviewError(
                        "Rejected objects cannot include corrections"
                    )
                if status == "corrected" and not corrected:
                    raise InvalidDetectionReviewError(
                        "Corrected objects must change class or bounding box"
                    )
                saved_status = (
                    "rejected"
                    if status == "rejected"
                    else "corrected"
                    if corrected
                    else "accepted"
                )
                connection.execute(
                    """
                    UPDATE detection_objects
                    SET class_id = ?, x = ?, y = ?, width = ?, height = ?,
                        review_status = ?
                    WHERE id = ? AND detection_id = ?
                    """,
                    (
                        class_id,
                        box["x"],
                        box["y"],
                        box["width"],
                        box["height"],
                        saved_status,
                        item["id"],
                        detection_id,
                    ),
                )

            statuses = [
                row["review_status"]
                for row in connection.execute(
                    """
                    SELECT review_status FROM detection_objects
                    WHERE detection_id = ?
                    """,
                    (detection_id,),
                ).fetchall()
            ]
            overall_status = (
                "pending"
                if "pending" in statuses
                else "corrected"
                if "corrected" in statuses
                else "approved"
            )
            reviewed_at = datetime.now().astimezone().isoformat(
                timespec="microseconds"
            )
            connection.execute(
                """
                UPDATE detection_results
                SET review_status = ?, reviewed_at = ?
                WHERE id = ?
                """,
                (overall_status, reviewed_at, detection_id),
            )

        result = self.get_detection_result(detection_id)
        if result is None:
            raise RuntimeError("Detection result disappeared after review")
        return result

    def export_detection_feedback(self, detection_id: str) -> dict:
        exported_at = datetime.now().astimezone().isoformat(
            timespec="microseconds"
        )
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            detection = connection.execute(
                """
                SELECT
                    d.image_id, d.staged_image_id, d.review_status,
                    i.deleted_at,
                    COALESCE(i.filename, s.filename) AS filename,
                    COALESCE(i.storage_name, s.storage_name) AS storage_name,
                    COALESCE(i.content_type, s.content_type) AS content_type,
                    COALESCE(i.width, s.width) AS width,
                    COALESCE(i.height, s.height) AS height,
                    COALESCE(i.created_at, s.created_at) AS created_at
                FROM detection_results d
                LEFT JOIN images i ON i.id = d.image_id
                LEFT JOIN detection_staging_images s
                    ON s.id = d.staged_image_id
                WHERE d.id = ?
                """,
                (detection_id,),
            ).fetchone()
            if detection is None:
                raise DetectionResultNotFoundError("Detection result not found")
            if detection["deleted_at"] is not None:
                raise InvalidDetectionReviewError(
                    "Cannot export feedback because the source image has been deleted"
                )
            if detection["review_status"] == "pending":
                raise InvalidDetectionReviewError(
                    "All detection objects must be reviewed before export"
                )

            image_id = detection["image_id"] or detection["staged_image_id"]
            if image_id is None:
                raise DetectionResultNotFoundError("Detection result not found")
            accepted_objects = connection.execute(
                """
                SELECT id, class_id, x, y, width, height
                FROM detection_objects
                WHERE detection_id = ?
                    AND review_status IN ('accepted', 'corrected')
                ORDER BY rowid
                """,
                (detection_id,),
            ).fetchall()
            class_ids = {row["class_id"] for row in accepted_objects}
            if None in class_ids:
                raise DatasetClassNotFoundError(
                    "Accepted detections must be assigned to a dataset class"
                )
            if class_ids:
                placeholders = ",".join("?" for _ in class_ids)
                class_rows = connection.execute(
                    f"SELECT id FROM classes WHERE id IN ({placeholders})",
                    list(class_ids),
                ).fetchall()
                if {row["id"] for row in class_rows} != class_ids:
                    raise DatasetClassNotFoundError("Class not found")

            if detection["staged_image_id"] is not None:
                connection.execute(
                    """
                    INSERT INTO images (
                        id, filename, storage_name, content_type, width, height,
                        source, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'feedback', ?, ?)
                    """,
                    (
                        image_id,
                        detection["filename"],
                        detection["storage_name"],
                        detection["content_type"],
                        detection["width"],
                        detection["height"],
                        detection["created_at"],
                        exported_at,
                    ),
                )
                connection.execute(
                    """
                    UPDATE detection_results
                    SET image_id = ?, staged_image_id = NULL
                    WHERE id = ?
                    """,
                    (image_id, detection_id),
                )
                connection.execute(
                    "DELETE FROM detection_staging_images WHERE id = ?",
                    (image_id,),
                )

            connection.execute(
                "DELETE FROM annotations WHERE image_id = ?",
                (image_id,),
            )
            connection.execute(
                "DELETE FROM image_labels WHERE image_id = ?",
                (image_id,),
            )
            connection.executemany(
                """
                INSERT INTO image_labels (image_id, class_id) VALUES (?, ?)
                """,
                [(image_id, class_id) for class_id in sorted(class_ids)],
            )
            saved_annotations = [
                {
                    "id": row["id"],
                    "image_id": image_id,
                    "class_id": row["class_id"],
                    "x": row["x"],
                    "y": row["y"],
                    "width": row["width"],
                    "height": row["height"],
                }
                for row in accepted_objects
            ]
            connection.executemany(
                """
                INSERT INTO annotations (
                    id, image_id, class_id, x, y, width, height
                ) VALUES (
                    :id, :image_id, :class_id, :x, :y, :width, :height
                )
                """,
                saved_annotations,
            )
            connection.execute(
                """
                UPDATE images
                SET source = 'feedback', updated_at = ?
                WHERE id = ?
                """,
                (exported_at, image_id),
            )
            connection.execute(
                """
                UPDATE detection_results SET feedback_exported_at = ?
                WHERE id = ?
                """,
                (exported_at, detection_id),
            )

        return {
            "detectionId": detection_id,
            "imageId": image_id,
            "source": "feedback",
            "exportedAt": exported_at,
            "annotations": [
                {
                    "id": row["id"],
                    "classId": row["class_id"],
                    "x": row["x"],
                    "y": row["y"],
                    "width": row["width"],
                    "height": row["height"],
                }
                for row in saved_annotations
            ],
        }

    def list_inspection_history(self, limit: int = 300) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    i.id, i.time, i.channel, i.source, i.cars, i.confidences,
                    i.legacy_status, i.status, i.review_outcome,
                    d.id AS detection_id, d.review_status AS detection_status,
                    COALESCE(d.image_id, d.staged_image_id) AS image_id,
                    im.deleted_at
                FROM inspection_history i
                LEFT JOIN detection_results d ON d.id = i.id
                LEFT JOIN images im ON im.id = d.image_id
                LEFT JOIN detection_staging_images s
                    ON s.id = d.staged_image_id
                ORDER BY i.time DESC, i.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "time": row["time"],
                "channel": row["channel"],
                "source": row["source"],
                "cars": row["cars"],
                "confidences": json.loads(row["confidences"]),
                "legacy_status": row["legacy_status"],
                "status": row["status"],
                "review_outcome": row["review_outcome"],
                "detection_id": row["detection_id"],
                "detection_status": row["detection_status"],
                "image_id": row["image_id"],
                "image_deleted": row["deleted_at"] is not None,
            }
            for row in rows
        ]

    def search_inspection_history(
        self,
        *,
        search: str | None,
        status: str | None,
        source: str | None,
        offset: int,
        limit: int,
    ) -> dict:
        clauses = []
        parameters: list[object] = []
        if search and search.strip():
            escaped_search = (
                search.strip()
                .replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            search_pattern = f"%{escaped_search}%"
            clauses.append(
                """
                (
                    lower(i.source) LIKE lower(?) ESCAPE '\\'
                    OR lower(i.channel) LIKE lower(?) ESCAPE '\\'
                    OR lower(COALESCE(im.filename, s.filename, ''))
                        LIKE lower(?) ESCAPE '\\'
                )
                """
            )
            parameters.extend([search_pattern] * 3)
        if status is not None:
            clauses.append("d.review_status = ?")
            parameters.append(status)
        if source is not None:
            clauses.append(f"({HISTORY_SOURCE_CATEGORY_SQL}) = ?")
            parameters.append(source)

        where_clause = (
            f"WHERE {' AND '.join(clauses)}" if clauses else ""
        )
        joins = """
            FROM inspection_history i
            LEFT JOIN detection_results d ON d.id = i.id
            LEFT JOIN images im ON im.id = d.image_id
            LEFT JOIN detection_staging_images s
                ON s.id = d.staged_image_id
        """
        with self._connection() as connection:
            total = connection.execute(
                f"SELECT COUNT(*) {joins} {where_clause}",
                parameters,
            ).fetchone()[0]
            rows = connection.execute(
                f"""
                SELECT
                    i.id, i.time, i.channel, i.source, i.cars, i.confidences,
                    i.legacy_status, i.status, i.review_outcome,
                    d.id AS detection_id, d.review_status AS detection_status,
                    COALESCE(d.image_id, d.staged_image_id) AS image_id,
                    COALESCE(im.filename, s.filename) AS filename,
                    im.deleted_at,
                    ({HISTORY_SOURCE_CATEGORY_SQL}) AS source_type
                {joins}
                {where_clause}
                ORDER BY i.time DESC, i.rowid DESC
                LIMIT ? OFFSET ?
                """,
                [*parameters, limit, offset],
            ).fetchall()

            detection_ids = [
                row["detection_id"]
                for row in rows
                if row["detection_id"] is not None
            ]
            object_rows = []
            if detection_ids:
                placeholders = ",".join("?" for _ in detection_ids)
                object_rows = connection.execute(
                    f"""
                    SELECT
                        o.detection_id, o.confidence,
                        COALESCE(c.name, o.model_class_name) AS class_name
                    FROM detection_objects o
                    LEFT JOIN classes c ON c.id = o.class_id
                    WHERE o.detection_id IN ({placeholders})
                    ORDER BY o.rowid
                    """,
                    detection_ids,
                ).fetchall()

        aggregates: dict[str, dict] = {
            detection_id: {"classes": [], "confidence_sum": 0.0, "count": 0}
            for detection_id in detection_ids
        }
        for object_row in object_rows:
            aggregate = aggregates[object_row["detection_id"]]
            class_name = object_row["class_name"]
            if class_name not in aggregate["classes"]:
                aggregate["classes"].append(class_name)
            aggregate["confidence_sum"] += object_row["confidence"]
            aggregate["count"] += 1

        items = []
        for row in rows:
            detection_id = row["detection_id"]
            aggregate = aggregates.get(detection_id)
            avg_confidence = None
            detected_classes = []
            if aggregate is not None:
                detected_classes = aggregate["classes"]
                if aggregate["count"]:
                    avg_confidence = (
                        aggregate["confidence_sum"] / aggregate["count"]
                    )
            items.append(
                {
                    "id": row["id"],
                    "time": row["time"],
                    "channel": row["channel"],
                    "source": row["source"],
                    "cars": row["cars"],
                    "confidences": json.loads(row["confidences"]),
                    "legacy_status": row["legacy_status"],
                    "status": row["status"],
                    "review_outcome": row["review_outcome"],
                    "detection_id": detection_id,
                    "detection_status": row["detection_status"],
                    "image_id": row["image_id"],
                    "image_deleted": row["deleted_at"] is not None,
                    "filename": row["filename"],
                    "source_type": row["source_type"],
                    "detected_classes": detected_classes,
                    "avg_confidence": avg_confidence,
                }
            )
        return {"items": items, "total": total}

    def get_monitoring_summary(self) -> dict:
        with self._connection() as connection:
            totals = connection.execute(
                """
                SELECT COUNT(o.id) AS total_objects, AVG(o.confidence) AS average
                FROM detection_objects o
                JOIN detection_results d ON d.id = o.detection_id
                """
            ).fetchone()

        total_objects = totals["total_objects"]
        return {
            "onlineCameras": None,
            "totalCameras": None,
            "totalDetectedObjects": total_objects,
            "avgConfidence": (
                float(totals["average"])
                if totals["average"] is not None
                else None
            ),
            "avgFps": None,
            "cameraMetricsStatus": "unavailable",
            "fpsStatus": "unavailable",
            "detectionMetricsStatus": (
                "available" if total_objects else "no_data"
            ),
            "scope": {
                "timeRange": "all_time",
                "reviewStatuses": "all",
                "sources": ["image"],
            },
        }

    def get_dashboard_summary(self, limit: int = 20) -> dict:
        with self._connection() as connection:
            totals = connection.execute(
                """
                SELECT
                    COALESCE(SUM(cars), 0) AS total_vehicles,
                    SUM(CASE WHEN
                        COALESCE(status, CASE WHEN legacy_status = 'Ready'
                            THEN 'pending' END) = 'pending'
                        THEN 1 ELSE 0 END) AS pending_count,
                    SUM(CASE WHEN status = 'processing' THEN 1 ELSE 0 END)
                        AS processing_count,
                    SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END)
                        AS completed_count,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END)
                        AS failed_count,
                    SUM(CASE WHEN status = 'completed'
                        AND review_outcome = 'no_observations'
                        THEN 1 ELSE 0 END) AS no_observations_count,
                    SUM(CASE WHEN status = 'completed'
                        AND review_outcome = 'observations_found'
                        THEN 1 ELSE 0 END) AS observations_found_count,
                    SUM(CASE WHEN status = 'completed'
                        AND review_outcome = 'needs_more_information'
                        THEN 1 ELSE 0 END) AS needs_more_information_count
                FROM inspection_history
                """
            ).fetchone()
            rows = connection.execute(
                """
                SELECT id, time, source, cars, review_outcome
                FROM inspection_history
                WHERE status = 'completed'
                ORDER BY time DESC, rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return {
            "totalVehiclesSubmitted": totals["total_vehicles"] or 0,
            "pendingCount": totals["pending_count"] or 0,
            "processingCount": totals["processing_count"] or 0,
            "completedCount": totals["completed_count"] or 0,
            "failedCount": totals["failed_count"] or 0,
            "reviewOutcomeCounts": {
                "noObservations": totals["no_observations_count"] or 0,
                "observationsFound": totals["observations_found_count"] or 0,
                "needsMoreInformation": (
                    totals["needs_more_information_count"] or 0
                ),
            },
            "completedItems": [
                {
                    "id": row["id"],
                    "time": row["time"],
                    "source": row["source"],
                    "vehicleCount": row["cars"],
                    "reviewOutcome": row["review_outcome"],
                }
                for row in rows
            ],
        }

    def create_images(
        self,
        images: Sequence[NewImage],
        class_id: str | None = None,
    ) -> list[dict]:
        rows = []
        written_files: list[Path] = []
        self.storage_directory.mkdir(parents=True, exist_ok=True)

        try:
            for image in images:
                image_id = uuid.uuid4().hex
                storage_name = f"{image_id}{image.extension}"
                destination = self.storage_directory / storage_name
                with destination.open("xb") as output:
                    written_files.append(destination)
                    output.write(image.content)
                now = datetime.now().astimezone().isoformat(timespec="microseconds")
                rows.append(
                    {
                        "id": image_id,
                        "filename": image.filename,
                        "storage_name": storage_name,
                        "content_type": image.content_type,
                        "width": image.width,
                        "height": image.height,
                        "source": image.source,
                        "created_at": now,
                    }
                )

            with self._connection() as connection:
                class_name = None
                if class_id is not None:
                    class_row = connection.execute(
                        "SELECT name FROM classes WHERE id = ?",
                        (class_id,),
                    ).fetchone()
                    if class_row is None:
                        raise DatasetClassNotFoundError("Class not found")
                    class_name = class_row["name"]
                connection.executemany(
                    """
                    INSERT INTO images (
                        id, filename, storage_name, content_type, width, height,
                        source, created_at, updated_at
                    ) VALUES (
                        :id, :filename, :storage_name, :content_type, :width, :height,
                        :source, :created_at, NULL
                    )
                    """,
                    rows,
                )
                if class_id is not None:
                    connection.executemany(
                        """
                        INSERT INTO image_labels (image_id, class_id)
                        VALUES (?, ?)
                        """,
                        [(row["id"], class_id) for row in rows],
                    )
        except Exception:
            for path in written_files:
                path.unlink(missing_ok=True)
            raise

        return [
            {
                "id": row["id"],
                "filename": row["filename"],
                "storage_name": row["storage_name"],
                "content_type": row["content_type"],
                "source": row["source"],
                "status": "labeled" if class_id is not None else "unlabeled",
                "labels": [class_name] if class_name is not None else [],
                "width": row["width"],
                "height": row["height"],
                "updatedAt": None,
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def list_images(
        self,
        offset: int,
        limit: int,
        search: str,
        status: str,
        source: str,
        class_id: str,
    ) -> tuple[list[dict], int]:
        clauses: list[str] = []
        parameters: list[object] = []
        clauses.append("i.deleted_at IS NULL")

        if search:
            escaped_search = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            clauses.append("i.filename LIKE ? ESCAPE '\\'")
            parameters.append(f"%{escaped_search}%")
        if status == "labeled":
            clauses.append(
                """
                (
                    EXISTS (
                        SELECT 1 FROM image_labels il WHERE il.image_id = i.id
                    )
                    OR EXISTS (
                        SELECT 1 FROM annotations a WHERE a.image_id = i.id
                    )
                )
                """
            )
        elif status == "unlabeled":
            clauses.append(
                """
                NOT EXISTS (
                    SELECT 1 FROM image_labels il WHERE il.image_id = i.id
                )
                AND NOT EXISTS (
                    SELECT 1 FROM annotations a WHERE a.image_id = i.id
                )
                """
            )
        if source:
            clauses.append("i.source = ?")
            parameters.append(source)
        if class_id:
            clauses.append(
                """
                (
                    EXISTS (
                        SELECT 1 FROM image_labels il
                        WHERE il.image_id = i.id AND il.class_id = ?
                    )
                    OR EXISTS (
                        SELECT 1 FROM annotations a
                        WHERE a.image_id = i.id AND a.class_id = ?
                    )
                )
                """
            )
            parameters.extend((class_id, class_id))

        where_clause = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connection() as connection:
            total = connection.execute(
                f"SELECT COUNT(*) FROM images i{where_clause}",
                parameters,
            ).fetchone()[0]
            rows = connection.execute(
                f"""
                SELECT i.*
                FROM images i
                {where_clause}
                ORDER BY i.created_at DESC, i.id DESC
                LIMIT ? OFFSET ?
                """,
                [*parameters, limit, offset],
            ).fetchall()
            labels_by_image = self._labels_for_images(
                connection,
                [row["id"] for row in rows],
            )

        items = []
        for row in rows:
            labels = labels_by_image.get(row["id"], [])
            items.append(
                {
                    "id": row["id"],
                    "filename": row["filename"],
                    "storage_name": row["storage_name"],
                    "content_type": row["content_type"],
                    "source": row["source"],
                    "status": "labeled" if labels else "unlabeled",
                    "labels": labels,
                    "width": row["width"],
                    "height": row["height"],
                    "updatedAt": row["updated_at"],
                    "created_at": row["created_at"],
                }
            )
        return items, total

    def get_images(self, image_ids: Sequence[str]) -> list[dict]:
        if not image_ids:
            return []
        placeholders = ",".join("?" for _ in image_ids)
        with self._connection() as connection:
            rows = connection.execute(
                f"""
                SELECT * FROM images
                WHERE id IN ({placeholders}) AND deleted_at IS NULL
                """,
                list(image_ids),
            ).fetchall()
            rows_by_id = {row["id"]: row for row in rows}
            labels_by_image = self._labels_for_images(connection, list(rows_by_id))

        images = []
        for image_id in image_ids:
            row = rows_by_id.get(image_id)
            if row is not None:
                images.append(
                    {
                        "id": row["id"],
                        "filename": row["filename"],
                        "storage_name": row["storage_name"],
                        "content_type": row["content_type"],
                        "source": row["source"],
                        "labels": labels_by_image.get(image_id, []),
                        "width": row["width"],
                        "height": row["height"],
                    }
                )
        return images

    def get_image(self, image_id: str) -> dict | None:
        images = self.get_images([image_id])
        if images:
            return images[0]
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT id, filename, storage_name, content_type, width, height
                FROM detection_staging_images
                WHERE id = ?
                """,
                (image_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "filename": row["filename"],
            "storage_name": row["storage_name"],
            "content_type": row["content_type"],
            "source": "upload",
            "labels": [],
            "width": row["width"],
            "height": row["height"],
        }

    def get_coco_export_data(
        self,
        image_ids: Sequence[str] | None = None,
    ) -> dict:
        with self._connection() as connection:
            if image_ids is not None:
                connection.execute(
                    """
                    CREATE TEMP TABLE selected_coco_image_ids (
                        id TEXT PRIMARY KEY
                    )
                    """
                )
                connection.executemany(
                    "INSERT INTO selected_coco_image_ids (id) VALUES (?)",
                    [(image_id,) for image_id in image_ids],
                )
                existing_ids = {
                    row["id"]
                    for row in connection.execute(
                        """
                        SELECT i.id
                        FROM images i
                        JOIN selected_coco_image_ids selected ON selected.id = i.id
                        WHERE i.deleted_at IS NULL
                        """
                    ).fetchall()
                }
                if existing_ids != set(image_ids):
                    raise DatasetImagesNotFoundError(
                        "One or more selected images were not found"
                    )

            selected_image_filter = (
                "AND i.id IN (SELECT id FROM selected_coco_image_ids)"
                if image_ids is not None
                else ""
            )
            categories = connection.execute(
                """
                SELECT id, name
                FROM classes
                ORDER BY name COLLATE NOCASE, id
                """
            ).fetchall()
            images = connection.execute(
                """
                SELECT i.id, i.storage_name, i.width, i.height
                FROM images i
                WHERE i.deleted_at IS NULL
                    {selected_image_filter}
                    AND (
                        EXISTS (
                            SELECT 1 FROM annotations a
                            WHERE a.image_id = i.id
                        )
                        OR (
                            i.source = 'feedback'
                            AND EXISTS (
                                SELECT 1 FROM detection_results d
                                WHERE d.image_id = i.id
                                    AND d.feedback_exported_at IS NOT NULL
                            )
                        )
                    )
                ORDER BY i.created_at, i.id
                """.format(selected_image_filter=selected_image_filter)
            ).fetchall()
            annotation_image_filter = (
                "AND a.image_id IN (SELECT id FROM selected_coco_image_ids)"
                if image_ids is not None
                else ""
            )
            annotations = connection.execute(
                """
                SELECT a.image_id, a.class_id, a.x, a.y, a.width, a.height
                FROM annotations a
                JOIN images i ON i.id = a.image_id
                WHERE i.deleted_at IS NULL
                    {annotation_image_filter}
                ORDER BY a.rowid
                """.format(annotation_image_filter=annotation_image_filter)
            ).fetchall()

        return {
            "categories": [dict(row) for row in categories],
            "images": [dict(row) for row in images],
            "annotations": [dict(row) for row in annotations],
        }

    def delete_images(self, image_ids: Sequence[str]) -> list[str]:
        placeholders = ",".join("?" for _ in image_ids)

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                f"""
                SELECT id
                FROM images
                WHERE id IN ({placeholders})
                """,
                list(image_ids),
            ).fetchall()
            if len(rows) != len(image_ids):
                raise DatasetImagesNotFoundError(
                    "One or more image IDs do not exist"
                )

            detection_rows = connection.execute(
                f"""
                SELECT id
                FROM detection_results
                WHERE image_id IN ({placeholders})
                """,
                list(image_ids),
            ).fetchall()
            if detection_rows:
                detection_ids = [row["id"] for row in detection_rows]
                detection_placeholders = ",".join(
                    "?" for _ in detection_ids
                )
                connection.execute(
                    f"""
                    DELETE FROM inspection_history
                    WHERE id IN ({detection_placeholders})
                    """,
                    detection_ids,
                )

            connection.execute(
                f"""
                DELETE FROM images
                WHERE id IN ({placeholders})
                """,
                list(image_ids),
            )
        return list(image_ids)

    def image_path(self, storage_name: str) -> Path:
        return self.storage_directory / storage_name

    def list_classes(self) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT c.id, c.name, c.color, COUNT(i.id) AS count
                FROM classes c
                LEFT JOIN annotations a ON a.class_id = c.id
                LEFT JOIN images i
                    ON i.id = a.image_id AND i.deleted_at IS NULL
                GROUP BY c.id, c.name, c.color
                ORDER BY c.name COLLATE NOCASE, c.id
                """
            ).fetchall()
        return [
            {
                "id": row["id"],
                "name": row["name"],
                "color": row["color"],
                "count": row["count"],
            }
            for row in rows
        ]

    @staticmethod
    def _normalize_class_name(name: str) -> tuple[str, str]:
        normalized = unicodedata.normalize("NFC", name.strip())
        if (
            not normalized
            or len(normalized) > 64
            or any(ord(character) < 32 for character in normalized)
        ):
            raise ValueError("Class name must be 1 to 64 printable characters")
        return normalized, normalized.casefold()

    @staticmethod
    def _normalize_class_color(color: str | None) -> str | None:
        if color is None:
            return None
        if not isinstance(color, str) or re.fullmatch(
            r"#[0-9A-Fa-f]{6}", color
        ) is None:
            raise ValueError("Class color must use the #RRGGBB format")
        return color

    def create_class(self, name: str, color: str | None = None) -> dict:
        normalized, name_key = self._normalize_class_name(name)
        normalized_color = self._normalize_class_color(color)
        class_id = uuid.uuid4().hex
        try:
            with self._connection() as connection:
                connection.execute(
                    """
                    INSERT INTO classes (id, name, name_key, color)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        class_id,
                        normalized,
                        name_key,
                        normalized_color or DEFAULT_CLASS_COLOR,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise DuplicateClassError("Class name already exists") from exc
        return {
            "id": class_id,
            "name": normalized,
            "color": normalized_color or DEFAULT_CLASS_COLOR,
            "count": 0,
        }

    def update_class(
        self,
        class_id: str,
        name: str,
        color: str | None = None,
    ) -> dict | None:
        normalized, name_key = self._normalize_class_name(name)
        normalized_color = self._normalize_class_color(color)
        try:
            with self._connection() as connection:
                cursor = connection.execute(
                    """
                    UPDATE classes
                    SET name = ?, name_key = ?, color = COALESCE(?, color)
                    WHERE id = ?
                    """,
                    (normalized, name_key, normalized_color, class_id),
                )
                if cursor.rowcount == 0:
                    return None
                row = connection.execute(
                    """
                    SELECT c.id, c.name, c.color, COUNT(i.id) AS count
                    FROM classes c
                    LEFT JOIN annotations a ON a.class_id = c.id
                    LEFT JOIN images i
                        ON i.id = a.image_id AND i.deleted_at IS NULL
                    WHERE c.id = ?
                    GROUP BY c.id, c.name, c.color
                    """,
                    (class_id,),
                ).fetchone()
        except sqlite3.IntegrityError as exc:
            raise DuplicateClassError("Class name already exists") from exc
        return {
            "id": row["id"],
            "name": row["name"],
            "color": row["color"],
            "count": row["count"],
        }

    def delete_class(self, class_id: str) -> bool:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            class_row = connection.execute(
                "SELECT id FROM classes WHERE id = ?",
                (class_id,),
            ).fetchone()
            if class_row is None:
                return False

            updated_at = datetime.now().astimezone().isoformat(timespec="seconds")
            connection.execute(
                """
                UPDATE images
                SET updated_at = ?
                WHERE id IN (
                    SELECT image_id FROM image_labels WHERE class_id = ?
                ) OR id IN (
                    SELECT image_id FROM annotations WHERE class_id = ?
                )
                """,
                (updated_at, class_id, class_id),
            )
            connection.execute(
                "DELETE FROM annotations WHERE class_id = ?",
                (class_id,),
            )
            connection.execute("DELETE FROM classes WHERE id = ?", (class_id,))
        return True

    def get_annotations(self, image_id: str) -> list[dict]:
        with self._connection() as connection:
            image = connection.execute(
                "SELECT id FROM images WHERE id = ? AND deleted_at IS NULL",
                (image_id,),
            ).fetchone()
            if image is None:
                raise DatasetImageNotFoundError("Image not found")
            rows = connection.execute(
                """
                SELECT id, class_id, x, y, width, height
                FROM annotations
                WHERE image_id = ?
                ORDER BY rowid
                """,
                (image_id,),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "classId": row["class_id"],
                "x": row["x"],
                "y": row["y"],
                "width": row["width"],
                "height": row["height"],
            }
            for row in rows
        ]

    def replace_annotations(
        self,
        image_id: str,
        annotations: Sequence[NewDatasetAnnotation],
    ) -> list[dict]:
        for annotation in annotations:
            coordinates = (
                annotation.x,
                annotation.y,
                annotation.width,
                annotation.height,
            )
            if (
                any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or (
                        isinstance(value, float)
                        and not math.isfinite(value)
                    )
                    for value in coordinates
                )
                or not (
                    0 <= annotation.x <= 1
                    and 0 <= annotation.y <= 1
                    and 0 < annotation.width <= 1
                    and 0 < annotation.height <= 1
                    and annotation.x + annotation.width <= 1
                    and annotation.y + annotation.height <= 1
                )
            ):
                raise InvalidDatasetAnnotationError(
                    "Annotation coordinates must define a box within the image"
                )

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            image = connection.execute(
                "SELECT id FROM images WHERE id = ? AND deleted_at IS NULL",
                (image_id,),
            ).fetchone()
            if image is None:
                raise DatasetImageNotFoundError("Image not found")

            class_ids = {annotation.class_id for annotation in annotations}
            if class_ids:
                placeholders = ",".join("?" for _ in class_ids)
                existing_class_ids = {
                    row["id"]
                    for row in connection.execute(
                        f"SELECT id FROM classes WHERE id IN ({placeholders})",
                        list(class_ids),
                    ).fetchall()
                }
                if existing_class_ids != class_ids:
                    raise DatasetClassNotFoundError("Class not found")

            provided_ids = [
                annotation.id for annotation in annotations if annotation.id
            ]
            if len(provided_ids) != len(set(provided_ids)):
                raise InvalidDatasetAnnotationError(
                    "Annotation IDs must be unique"
                )
            if provided_ids:
                placeholders = ",".join("?" for _ in provided_ids)
                conflicting_id = connection.execute(
                    f"""
                    SELECT id FROM annotations
                    WHERE id IN ({placeholders}) AND image_id != ?
                    LIMIT 1
                    """,
                    [*provided_ids, image_id],
                ).fetchone()
                if conflicting_id is not None:
                    raise DatasetAnnotationConflictError(
                        "Annotation ID already belongs to another image"
                    )

            connection.execute(
                "DELETE FROM annotations WHERE image_id = ?",
                (image_id,),
            )
            saved_annotations = [
                {
                    "id": annotation.id or uuid.uuid4().hex,
                    "image_id": image_id,
                    "class_id": annotation.class_id,
                    "x": annotation.x,
                    "y": annotation.y,
                    "width": annotation.width,
                    "height": annotation.height,
                }
                for annotation in annotations
            ]
            connection.executemany(
                """
                INSERT INTO annotations (
                    id, image_id, class_id, x, y, width, height
                ) VALUES (
                    :id, :image_id, :class_id, :x, :y, :width, :height
                )
                """,
                saved_annotations,
            )
            connection.execute(
                "UPDATE images SET updated_at = ? WHERE id = ?",
                (
                    datetime.now().astimezone().isoformat(timespec="microseconds"),
                    image_id,
                ),
            )

        return [
            {
                "id": row["id"],
                "classId": row["class_id"],
                "x": row["x"],
                "y": row["y"],
                "width": row["width"],
                "height": row["height"],
            }
            for row in saved_annotations
        ]

    def add_label(self, image_id: str, class_id: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO image_labels (image_id, class_id) VALUES (?, ?)",
                (image_id, class_id),
            )
            connection.execute(
                "UPDATE images SET updated_at = ? WHERE id = ?",
                (datetime.now().astimezone().isoformat(timespec="seconds"), image_id),
            )

    @staticmethod
    def _labels_for_images(
        connection: sqlite3.Connection,
        image_ids: Sequence[str],
    ) -> dict[str, list[str]]:
        if not image_ids:
            return {}
        placeholders = ",".join("?" for _ in image_ids)
        rows = connection.execute(
            f"""
            SELECT image_id, name
            FROM (
                SELECT il.image_id, c.name
                FROM image_labels il
                JOIN classes c ON c.id = il.class_id
                WHERE il.image_id IN ({placeholders})
                UNION
                SELECT a.image_id, c.name
                FROM annotations a
                JOIN classes c ON c.id = a.class_id
                WHERE a.image_id IN ({placeholders})
            )
            ORDER BY name COLLATE NOCASE
            """,
            [*image_ids, *image_ids],
        ).fetchall()
        labels: dict[str, list[str]] = {}
        for row in rows:
            labels.setdefault(row["image_id"], []).append(row["name"])
        return labels
