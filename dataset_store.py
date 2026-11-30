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


class DuplicateClassError(ValueError):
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


class ImageStorageCleanupError(RuntimeError):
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
                CREATE TABLE IF NOT EXISTS roboflow_uploads (
                    image_id TEXT PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
                    roboflow_image_id TEXT NOT NULL,
                    uploaded_at TEXT NOT NULL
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

        if search:
            escaped_search = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            clauses.append("i.filename LIKE ? ESCAPE '\\'")
            parameters.append(f"%{escaped_search}%")
        if status == "labeled":
            clauses.append(
                "EXISTS (SELECT 1 FROM image_labels il WHERE il.image_id = i.id)"
            )
        elif status == "unlabeled":
            clauses.append(
                "NOT EXISTS (SELECT 1 FROM image_labels il WHERE il.image_id = i.id)"
            )
        if source:
            clauses.append("i.source = ?")
            parameters.append(source)
        if class_id:
            clauses.append(
                """
                EXISTS (
                    SELECT 1 FROM image_labels il
                    WHERE il.image_id = i.id AND il.class_id = ?
                )
                """
            )
            parameters.append(class_id)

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
                f"SELECT * FROM images WHERE id IN ({placeholders})",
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
        return images[0] if images else None

    def delete_images(self, image_ids: Sequence[str]) -> list[str]:
        staged_files: list[tuple[Path, Path]] = []
        placeholders = ",".join("?" for _ in image_ids)

        try:
            with self._connection() as connection:
                connection.execute("BEGIN IMMEDIATE")
                rows = connection.execute(
                    f"SELECT id, storage_name FROM images WHERE id IN ({placeholders})",
                    list(image_ids),
                ).fetchall()
                if len(rows) != len(image_ids):
                    raise DatasetImagesNotFoundError(
                        "One or more image IDs do not exist"
                    )

                for row in rows:
                    image_path = self.image_path(row["storage_name"])
                    if not image_path.is_file():
                        continue
                    staged_path = image_path.with_name(
                        f".{image_path.name}.{uuid.uuid4().hex}.deleting"
                    )
                    image_path.replace(staged_path)
                    staged_files.append((staged_path, image_path))

                connection.execute(
                    f"DELETE FROM images WHERE id IN ({placeholders})",
                    list(image_ids),
                )
        except Exception:
            for staged_path, image_path in reversed(staged_files):
                if staged_path.exists():
                    try:
                        staged_path.replace(image_path)
                    except OSError as exc:
                        raise ImageStorageCleanupError(
                            "Could not restore image storage after a failed deletion"
                        ) from exc
            raise

        for staged_path, _ in staged_files:
            try:
                staged_path.unlink()
            except OSError as exc:
                raise ImageStorageCleanupError(
                    "Gallery records were deleted, but stored files could not be removed"
                ) from exc
        return list(image_ids)

    def image_path(self, storage_name: str) -> Path:
        return self.storage_directory / storage_name

    def list_classes(self) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT c.id, c.name, c.color, COUNT(a.id) AS count
                FROM classes c
                LEFT JOIN annotations a ON a.class_id = c.id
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
                    SELECT c.id, c.name, c.color, COUNT(a.id) AS count
                    FROM classes c
                    LEFT JOIN annotations a ON a.class_id = c.id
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
                "SELECT id FROM images WHERE id = ?",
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
                    or not math.isfinite(value)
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
                "SELECT id FROM images WHERE id = ?",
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

    def roboflow_uploads(self, image_ids: Sequence[str]) -> dict[str, str]:
        if not image_ids:
            return {}
        placeholders = ",".join("?" for _ in image_ids)
        with self._connection() as connection:
            rows = connection.execute(
                f"""
                SELECT image_id, roboflow_image_id
                FROM roboflow_uploads
                WHERE image_id IN ({placeholders})
                """,
                list(image_ids),
            ).fetchall()
        return {row["image_id"]: row["roboflow_image_id"] for row in rows}

    def mark_roboflow_uploaded(self, image_id: str, roboflow_image_id: str) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO roboflow_uploads (
                    image_id, roboflow_image_id, uploaded_at
                ) VALUES (?, ?, ?)
                """,
                (
                    image_id,
                    roboflow_image_id,
                    datetime.now().astimezone().isoformat(timespec="seconds"),
                ),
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
            SELECT il.image_id, c.name
            FROM image_labels il
            JOIN classes c ON c.id = il.class_id
            WHERE il.image_id IN ({placeholders})
            ORDER BY c.name COLLATE NOCASE
            """,
            list(image_ids),
        ).fetchall()
        labels: dict[str, list[str]] = {}
        for row in rows:
            labels.setdefault(row["image_id"], []).append(row["name"])
        return labels
