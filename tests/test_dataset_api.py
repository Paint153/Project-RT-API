from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from PIL import Image

import web_app
from dataset_store import DEFAULT_CLASS_COLOR, DatasetStore, NewImage
from roboflow_client import (
    RoboflowClient,
    RoboflowSettings,
    RoboflowUploadError,
)


def image_bytes(color: str = "red") -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (18, 12), color=color).save(buffer, format="PNG")
    return buffer.getvalue()


class DatasetApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        temporary_root = Path(self.temp_directory.name)
        self.store = DatasetStore(
            temporary_root / "gallery.sqlite3",
            temporary_root / "images",
        )
        self.store_patch = patch.object(web_app, "dataset_store", self.store)
        self.store_patch.start()
        self.client_context = TestClient(
            web_app.app,
            client=("127.0.0.1", 50000),
        )
        self.client = self.client_context.__enter__()
        web_app.history.clear()

    def tearDown(self) -> None:
        web_app.history.clear()
        self.client_context.__exit__(None, None, None)
        self.store_patch.stop()
        self.temp_directory.cleanup()

    def upload_batch(self, names: list[str] | None = None) -> list[dict]:
        filenames = names or ["car-front.png", "car-rear.png"]
        response = self.client.post(
            "/api/dataset/images",
            files=[
                ("files", (filename, image_bytes(), "text/plain"))
                for filename in filenames
            ],
        )
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["items"]

    def test_batch_upload_persists_metadata_and_serves_browser_image_url(self) -> None:
        items = self.upload_batch()

        self.assertEqual(len(items), 2)
        self.assertEqual([item["source"] for item in items], ["upload", "upload"])
        self.assertEqual([item["status"] for item in items], ["unlabeled", "unlabeled"])
        self.assertEqual(items[0]["labels"], [])
        self.assertEqual((items[0]["width"], items[0]["height"]), (18, 12))
        self.assertIsNone(items[0]["updatedAt"])
        self.assertTrue(items[0]["imageUrl"].startswith("http://testserver/images/"))

        image_response = self.client.get(items[0]["imageUrl"])
        self.assertEqual(image_response.status_code, 200)
        self.assertEqual(image_response.headers["content-type"], "image/png")
        self.assertEqual(image_response.content, image_bytes())

    def test_batch_upload_rejects_bad_image_without_saving_partial_batch(self) -> None:
        response = self.client.post(
            "/api/dataset/images",
            files=[
                ("files", ("valid.png", image_bytes(), "image/png")),
                ("files", ("bad.png", b"not an image", "image/png")),
            ],
        )

        self.assertEqual(response.status_code, 400)
        self.assertIsInstance(response.json()["detail"], str)
        self.assertEqual(self.client.get("/api/dataset/images").json()["total"], 0)

        too_large = self.client.post(
            "/api/dataset/images",
            files=[
                (
                    "files",
                    (
                        "large.png",
                        b"x" * (web_app.MAX_UPLOAD_BYTES + 1),
                        "image/png",
                    ),
                )
            ],
        )
        self.assertEqual(too_large.status_code, 413)

    def test_batch_upload_can_add_images_to_a_class(self) -> None:
        dataset_class = self.client.post(
            "/api/dataset/classes",
            json={"name": "bumper_damage"},
        ).json()

        response = self.client.post(
            "/api/dataset/images",
            data={"classId": dataset_class["id"]},
            files=[
                ("files", ("front.png", image_bytes(), "image/png")),
                ("files", ("rear.png", image_bytes("blue"), "image/png")),
            ],
        )

        self.assertEqual(response.status_code, 201, response.text)
        items = response.json()["items"]
        self.assertEqual([item["status"] for item in items], ["labeled", "labeled"])
        self.assertEqual(
            [item["labels"] for item in items],
            [["bumper_damage"], ["bumper_damage"]],
        )
        class_images = self.client.get(
            "/api/dataset/images",
            params={"classId": dataset_class["id"]},
        ).json()
        self.assertEqual(class_images["total"], 2)
        self.assertEqual(
            {item["id"] for item in class_images["items"]},
            {item["id"] for item in items},
        )

    def test_batch_upload_rejects_missing_class_without_saving_images(self) -> None:
        response = self.client.post(
            "/api/dataset/images",
            data={"classId": "missing-class"},
            files=[
                ("files", ("front.png", image_bytes(), "image/png")),
            ],
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json(), {"detail": "Class not found"})
        self.assertEqual(self.client.get("/api/dataset/images").json()["total"], 0)
        self.assertEqual(list(self.store.storage_directory.iterdir()), [])

    def test_image_annotations_can_be_read_saved_and_replaced(self) -> None:
        image = self.upload_batch(["annotated.png"])[0]
        dataset_class = self.client.post(
            "/api/dataset/classes",
            json={"name": "bumper_damage"},
        ).json()
        endpoint = f"/api/dataset/images/{image['id']}/annotations"
        annotation = {
            "id": "front-box",
            "classId": dataset_class["id"],
            "x": 0.1,
            "y": 0.2,
            "width": 0.3,
            "height": 0.4,
        }

        self.assertEqual(self.client.get(endpoint).json(), {"annotations": []})
        saved = self.client.put(endpoint, json={"annotations": [annotation]})
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertEqual(saved.json(), {"annotations": [annotation]})
        self.assertEqual(self.client.get(endpoint).json(), saved.json())

        replacement = {
            "classId": dataset_class["id"],
            "x": 0.5,
            "y": 0.5,
            "width": 0.25,
            "height": 0.25,
        }
        replaced = self.client.put(endpoint, json={"annotations": [replacement]})
        self.assertEqual(replaced.status_code, 200, replaced.text)
        self.assertEqual(
            replaced.json()["annotations"][0],
            {"id": replaced.json()["annotations"][0]["id"], **replacement},
        )
        self.assertEqual(self.client.get(endpoint).json(), replaced.json())

        cleared = self.client.put(endpoint, json={"annotations": []})
        self.assertEqual(cleared.status_code, 200, cleared.text)
        self.assertEqual(cleared.json(), {"annotations": []})
        self.assertEqual(self.client.get(endpoint).json(), {"annotations": []})

    def test_annotations_reject_missing_image_class_and_invalid_boxes(self) -> None:
        image = self.upload_batch(["annotated.png"])[0]
        dataset_class = self.client.post(
            "/api/dataset/classes",
            json={"name": "bumper_damage"},
        ).json()
        endpoint = f"/api/dataset/images/{image['id']}/annotations"
        valid = {
            "classId": dataset_class["id"],
            "x": 0.1,
            "y": 0.2,
            "width": 0.3,
            "height": 0.4,
        }
        saved = self.client.put(endpoint, json={"annotations": [valid]})
        self.assertEqual(saved.status_code, 200, saved.text)

        missing_image = self.client.get(
            "/api/dataset/images/missing-image/annotations"
        )
        self.assertEqual(missing_image.status_code, 404)
        missing_image_put = self.client.put(
            "/api/dataset/images/missing-image/annotations",
            json={"annotations": [valid]},
        )
        self.assertEqual(missing_image_put.status_code, 404)

        missing_class = dict(valid, classId="missing-class")
        missing_class_response = self.client.put(
            endpoint,
            json={"annotations": [missing_class]},
        )
        self.assertEqual(missing_class_response.status_code, 404)
        self.assertEqual(self.client.get(endpoint).json(), saved.json())

        invalid_boxes = [
            dict(valid, x=-0.1),
            dict(valid, y=1.1),
            dict(valid, width=0),
            dict(valid, height=-0.1),
            dict(valid, x=0.8, width=0.3),
            dict(valid, y=0.8, height=0.3),
            dict(valid, x=True),
            dict(valid, x="0.1"),
            dict(valid, x=float("nan")),
            dict(valid, y=float("inf")),
        ]
        for invalid_box in invalid_boxes:
            with self.subTest(box=invalid_box):
                response = self.client.put(
                    endpoint,
                    content=json.dumps(
                        {"annotations": [invalid_box]},
                        allow_nan=True,
                    ),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(response.status_code, 422)
                self.assertEqual(self.client.get(endpoint).json(), saved.json())

        malformed = self.client.put(endpoint, json={"annotations": [{"x": 0.1}]})
        self.assertEqual(malformed.status_code, 422)

    def test_delete_removes_selected_gallery_image_and_local_metadata(self) -> None:
        images = self.upload_batch()
        image_id = images[0]["id"]
        stored_path = self.store.image_path(
            self.store.get_image(image_id)["storage_name"]
        )
        class_id = self.client.post(
            "/api/dataset/classes",
            json={"name": "bumper_damage"},
        ).json()["id"]
        self.store.add_label(image_id, class_id)
        saved_annotations = self.client.put(
            f"/api/dataset/images/{image_id}/annotations",
            json={
                "annotations": [
                    {
                        "classId": class_id,
                        "x": 0.1,
                        "y": 0.1,
                        "width": 0.2,
                        "height": 0.2,
                    }
                ]
            },
        )
        self.assertEqual(saved_annotations.status_code, 200, saved_annotations.text)
        self.store.mark_roboflow_uploaded(image_id, "remote-image-id")

        response = self.client.request(
            "DELETE",
            "/api/dataset/images",
            json={"imageIds": [image_id]},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"deleted": [image_id], "count": 1})
        self.assertFalse(stored_path.exists())
        self.assertEqual(self.client.get(images[0]["imageUrl"]).status_code, 404)
        self.assertEqual(
            self.client.get(
                f"/api/dataset/images/{image_id}/annotations"
            ).status_code,
            404,
        )
        self.assertEqual(self.client.get("/api/dataset/images").json()["total"], 1)
        self.assertEqual(self.store.roboflow_uploads([image_id]), {})

    def test_delete_rejects_empty_duplicate_and_missing_ids_without_partial_delete(self) -> None:
        images = self.upload_batch()

        empty = self.client.request(
            "DELETE",
            "/api/dataset/images",
            json={"imageIds": []},
        )
        self.assertEqual(empty.status_code, 422)

        duplicate = self.client.request(
            "DELETE",
            "/api/dataset/images",
            json={"imageIds": [images[0]["id"], images[0]["id"]]},
        )
        self.assertEqual(duplicate.status_code, 422)

        missing = self.client.request(
            "DELETE",
            "/api/dataset/images",
            json={"imageIds": [images[0]["id"], "missing-image"]},
        )
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(self.client.get("/api/dataset/images").json()["total"], 2)

    def test_gallery_filters_search_pagination_and_class_id(self) -> None:
        uploaded = self.upload_batch(
            ["car-front.png", "car-rear.png", "panel.png"]
        )
        feedback = self.store.create_images(
            [
                NewImage(
                    filename="feedback-car.png",
                    content=image_bytes("blue"),
                    extension=".png",
                    content_type="image/png",
                    width=18,
                    height=12,
                    source="feedback",
                )
            ]
        )[0]
        bumper_class = self.client.post(
            "/api/dataset/classes",
            json={"name": "bumper_damage"},
        ).json()
        glass_class = self.client.post(
            "/api/dataset/classes",
            json={"name": "glass_damage"},
        ).json()
        self.store.add_label(uploaded[0]["id"], bumper_class["id"])
        self.store.add_label(uploaded[1]["id"], glass_class["id"])
        self.store.add_label(feedback["id"], bumper_class["id"])
        self.assertEqual(
            self.client.put(
                f"/api/dataset/images/{uploaded[2]['id']}/annotations",
                json={
                    "annotations": [
                        {
                            "classId": bumper_class["id"],
                            "x": 0.1,
                            "y": 0.2,
                            "width": 0.3,
                            "height": 0.4,
                        }
                    ]
                },
            ).status_code,
            200,
        )

        search = self.client.get("/api/dataset/images?search=CAR")
        self.assertEqual(search.status_code, 200)
        self.assertEqual(search.json()["total"], 3)

        labeled = self.client.get("/api/dataset/images?status=labeled")
        self.assertEqual(labeled.json()["total"], 3)
        unlabeled = self.client.get("/api/dataset/images?status=unlabeled")
        self.assertEqual(unlabeled.json()["total"], 1)

        feedback_only = self.client.get("/api/dataset/images?source=feedback")
        self.assertEqual(feedback_only.json()["total"], 1)
        class_only = self.client.get(
            f"/api/dataset/images?classId={bumper_class['id']}"
        )
        self.assertEqual(class_only.json()["total"], 3)
        self.assertEqual(
            {item["id"] for item in class_only.json()["items"]},
            {uploaded[0]["id"], uploaded[2]["id"], feedback["id"]},
        )

        paged = self.client.get("/api/dataset/images?limit=2&offset=1")
        self.assertEqual(paged.json()["total"], 4)
        self.assertEqual(len(paged.json()["items"]), 2)

    def test_class_create_and_update_validation(self) -> None:
        created = self.client.post(
            "/api/dataset/classes",
            json={"name": "  bumper_damage  "},
        )
        self.assertEqual(created.status_code, 201)
        self.assertEqual(created.json()["name"], "bumper_damage")
        self.assertEqual(created.json()["color"], DEFAULT_CLASS_COLOR)
        self.assertEqual(created.json()["count"], 0)
        class_id = created.json()["id"]

        classes = self.client.get("/api/dataset/classes")
        self.assertEqual(classes.json()["items"], [created.json()])

        duplicate = self.client.post(
            "/api/dataset/classes",
            json={"name": "BUMPER_DAMAGE"},
        )
        self.assertEqual(duplicate.status_code, 409)

        blank = self.client.post("/api/dataset/classes", json={"name": "  "})
        self.assertEqual(blank.status_code, 422)

        updated = self.client.put(
            f"/api/dataset/classes/{class_id}",
            json={"name": "front_panel"},
        )
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(
            updated.json(),
            {
                "id": class_id,
                "name": "front_panel",
                "color": DEFAULT_CLASS_COLOR,
                "count": 0,
            },
        )

        other_class = self.client.post(
            "/api/dataset/classes",
            json={"name": "side_panel"},
        ).json()
        duplicate_update = self.client.put(
            f"/api/dataset/classes/{class_id}",
            json={"name": other_class["name"]},
        )
        self.assertEqual(duplicate_update.status_code, 409)

        for invalid_color in ("red", "#fff", "#GG0000", "#1234567", " #123456"):
            with self.subTest(color=invalid_color):
                invalid = self.client.post(
                    "/api/dataset/classes",
                    json={"name": "invalid_color", "color": invalid_color},
                )
                self.assertEqual(invalid.status_code, 422)

        missing = self.client.put(
            "/api/dataset/classes/not-found",
            json={"name": "another_class"},
        )
        self.assertEqual(missing.status_code, 404)

    def test_class_color_and_annotation_count_are_persistent_and_live(self) -> None:
        image = self.upload_batch(["annotated.png"])[0]
        created = self.client.post(
            "/api/dataset/classes",
            json={"name": "bumper_damage", "color": "#12aBcD"},
        )
        self.assertEqual(created.status_code, 201, created.text)
        dataset_class = created.json()
        self.assertEqual(dataset_class["color"], "#12aBcD")
        self.assertEqual(dataset_class["count"], 0)
        annotation_endpoint = (
            f"/api/dataset/images/{image['id']}/annotations"
        )
        annotation = {
            "classId": dataset_class["id"],
            "x": 0.1,
            "y": 0.2,
            "width": 0.3,
            "height": 0.4,
        }

        saved = self.client.put(
            annotation_endpoint,
            json={"annotations": [annotation]},
        )
        self.assertEqual(saved.status_code, 200, saved.text)
        listed = self.client.get("/api/dataset/classes").json()["items"][0]
        self.assertEqual(listed["count"], 1)
        self.assertEqual(listed["color"], "#12aBcD")

        renamed = self.client.put(
            f"/api/dataset/classes/{dataset_class['id']}",
            json={"name": "front_panel"},
        )
        self.assertEqual(renamed.status_code, 200, renamed.text)
        self.assertEqual(renamed.json()["id"], dataset_class["id"])
        self.assertEqual(renamed.json()["color"], "#12aBcD")
        self.assertEqual(renamed.json()["count"], 1)
        self.assertEqual(
            self.client.get(annotation_endpoint).json()["annotations"][0]["classId"],
            dataset_class["id"],
        )

        recolored = self.client.put(
            f"/api/dataset/classes/{dataset_class['id']}",
            json={"name": "front_panel", "color": "#abcdef"},
        )
        self.assertEqual(recolored.status_code, 200, recolored.text)
        self.assertEqual(recolored.json()["color"], "#abcdef")
        self.assertEqual(recolored.json()["count"], 1)

        cleared = self.client.put(
            annotation_endpoint,
            json={"annotations": []},
        )
        self.assertEqual(cleared.status_code, 200, cleared.text)
        self.assertEqual(
            self.client.get("/api/dataset/classes").json()["items"][0]["count"],
            0,
        )

    def test_legacy_class_rows_receive_default_color_migration(self) -> None:
        database_path = Path(self.temp_directory.name) / "legacy.sqlite3"
        connection = sqlite3.connect(database_path)
        try:
            connection.execute(
                """
                CREATE TABLE classes (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    name_key TEXT NOT NULL UNIQUE
                )
                """
            )
            connection.execute(
                "INSERT INTO classes (id, name, name_key) VALUES (?, ?, ?)",
                ("legacy-class", "legacy", "legacy"),
            )
            connection.execute(
                """
                CREATE TABLE images (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    storage_name TEXT NOT NULL UNIQUE,
                    content_type TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT
                )
                """
            )
            connection.execute(
                """
                INSERT INTO images (
                    id, filename, storage_name, content_type, width, height,
                    source, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "legacy-image",
                    "legacy.png",
                    "legacy.png",
                    "image/png",
                    18,
                    12,
                    "upload",
                    "2024-01-01T00:00:00+00:00",
                    None,
                ),
            )
            connection.execute("PRAGMA user_version = 2")
            connection.commit()
        finally:
            connection.close()

        legacy_store = DatasetStore(
            database_path,
            Path(self.temp_directory.name) / "legacy-images",
        )
        legacy_store.initialize()

        self.assertEqual(
            legacy_store.list_classes(),
            [
                {
                    "id": "legacy-class",
                    "name": "legacy",
                    "color": DEFAULT_CLASS_COLOR,
                    "count": 0,
                }
            ],
        )
        connection = sqlite3.connect(database_path)
        try:
            self.assertEqual(
                connection.execute("PRAGMA user_version").fetchone()[0],
                5,
            )
            self.assertIn(
                "deleted_at",
                {
                    row[1]
                    for row in connection.execute("PRAGMA table_info(images)")
                },
            )
            self.assertEqual(
                connection.execute(
                    """
                    SELECT id, filename, storage_name, deleted_at
                    FROM images
                    WHERE id = 'legacy-image'
                    """
                ).fetchone(),
                ("legacy-image", "legacy.png", "legacy.png", None),
            )
        finally:
            connection.close()

    def test_class_delete_removes_labels_and_updates_images(self) -> None:
        images = self.upload_batch()
        removable_class = self.client.post(
            "/api/dataset/classes",
            json={"name": "bumper_damage"},
        ).json()
        remaining_class = self.client.post(
            "/api/dataset/classes",
            json={"name": "glass_damage"},
        ).json()
        self.store.add_label(images[0]["id"], removable_class["id"])
        self.store.add_label(images[0]["id"], remaining_class["id"])
        self.store.add_label(images[1]["id"], removable_class["id"])
        self.assertEqual(
            self.client.put(
                f"/api/dataset/images/{images[0]['id']}/annotations",
                json={
                    "annotations": [
                        {
                            "classId": removable_class["id"],
                            "x": 0.1,
                            "y": 0.1,
                            "width": 0.2,
                            "height": 0.2,
                        }
                    ]
                },
            ).status_code,
            200,
        )

        deleted = self.client.delete(
            f"/api/dataset/classes/{removable_class['id']}"
        )

        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(deleted.json(), {"deleted": removable_class["id"]})
        gallery = self.client.get("/api/dataset/images").json()
        images_by_id = {item["id"]: item for item in gallery["items"]}
        self.assertEqual(images_by_id[images[0]["id"]]["labels"], ["glass_damage"])
        self.assertEqual(images_by_id[images[0]["id"]]["status"], "labeled")
        self.assertIsNotNone(images_by_id[images[0]["id"]]["updatedAt"])
        self.assertEqual(images_by_id[images[1]["id"]]["labels"], [])
        self.assertEqual(images_by_id[images[1]["id"]]["status"], "unlabeled")
        self.assertEqual(
            self.client.get("/api/dataset/classes").json()["items"],
            [remaining_class],
        )
        self.assertEqual(
            self.client.get(
                f"/api/dataset/images/{images[0]['id']}/annotations"
            ).json(),
            {"annotations": []},
        )

        missing = self.client.delete("/api/dataset/classes/not-found")
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(missing.json(), {"detail": "Class not found"})

    def test_roboflow_import_success_is_idempotent(self) -> None:
        images = self.upload_batch()
        roboflow = SimpleNamespace(
            project_url="https://app.roboflow.com/workspace/project",
            upload_image=Mock(side_effect=["rf-image-1", "rf-image-2"]),
        )

        with patch.object(web_app, "get_roboflow_client", return_value=roboflow):
            first = self.client.post(
                "/api/dataset/roboflow/session",
                json={"imageIds": [image["id"] for image in images]},
            )
            second = self.client.post(
                "/api/dataset/roboflow/session",
                json={"imageIds": [image["id"] for image in images]},
            )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json(), {"url": roboflow.project_url})
        self.assertEqual(second.json(), {"url": roboflow.project_url})
        self.assertEqual(roboflow.upload_image.call_count, 2)

    def test_roboflow_import_rejects_missing_images_and_upstream_errors(self) -> None:
        empty = self.client.post(
            "/api/dataset/roboflow/session",
            json={"imageIds": []},
        )
        self.assertEqual(empty.status_code, 422)

        missing = self.client.post(
            "/api/dataset/roboflow/session",
            json={"imageIds": ["missing-image"]},
        )
        self.assertEqual(missing.status_code, 404)

        image = self.upload_batch(["one.png"])[0]
        duplicate_ids = self.client.post(
            "/api/dataset/roboflow/session",
            json={"imageIds": [image["id"], image["id"]]},
        )
        self.assertEqual(duplicate_ids.status_code, 422)

        roboflow = SimpleNamespace(
            project_url="https://app.roboflow.com/workspace/project",
            upload_image=Mock(side_effect=RoboflowUploadError("upstream failed")),
        )
        with (
            patch.object(web_app, "get_roboflow_client", return_value=roboflow),
            self.assertLogs("web_app", level="WARNING"),
        ):
            failure = self.client.post(
                "/api/dataset/roboflow/session",
                json={"imageIds": [image["id"]]},
            )
        self.assertEqual(failure.status_code, 502)
        self.assertIsInstance(failure.json()["detail"], str)
        self.assertNotIn("url", failure.json())

    def test_roboflow_configuration_is_required(self) -> None:
        image = self.upload_batch(["one.png"])[0]
        with patch.dict(
            os.environ,
            {
                "ROBOFLOW_API_KEY": "",
                "ROBOFLOW_WORKSPACE": "",
                "ROBOFLOW_PROJECT": "",
            },
        ):
            response = self.client.post(
                "/api/dataset/roboflow/session",
                json={"imageIds": [image["id"]]},
            )
        self.assertEqual(response.status_code, 503)
        self.assertIsInstance(response.json()["detail"], str)

    def test_roboflow_import_rejects_non_local_client(self) -> None:
        image = self.upload_batch(["one.png"])[0]
        roboflow = SimpleNamespace(
            project_url="https://app.roboflow.com/workspace/project",
            upload_image=Mock(return_value="external-id"),
        )
        with (
            TestClient(
                web_app.app,
                client=("192.0.2.10", 50000),
            ) as remote_client,
            patch.object(web_app, "get_roboflow_client", return_value=roboflow),
        ):
            response = remote_client.post(
                "/api/dataset/roboflow/session",
                json={"imageIds": [image["id"]]},
            )
        self.assertEqual(response.status_code, 403)
        roboflow.upload_image.assert_not_called()

    def test_delete_rejects_non_local_client(self) -> None:
        image = self.upload_batch(["one.png"])[0]
        with TestClient(
            web_app.app,
            client=("192.0.2.10", 50000),
        ) as remote_client:
            response = remote_client.request(
                "DELETE",
                "/api/dataset/images",
                json={"imageIds": [image["id"]]},
            )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.client.get("/api/dataset/images").json()["total"], 1)


class RoboflowClientTests(unittest.TestCase):
    def test_client_uses_bearer_auth_and_accepts_duplicate_response(self) -> None:
        response = BytesIO(b'{"success":false,"duplicate":true,"id":"existing-id"}')
        settings = RoboflowSettings(
            api_key="private-api-key",
            workspace="workspace",
            project="project",
            timeout_seconds=5,
        )

        with patch("roboflow_client.urlopen", return_value=response) as urlopen_mock:
            image_id = RoboflowClient(settings).upload_image(
                b"image-bytes",
                "stable-image.png",
                "image/png",
            )

        self.assertEqual(image_id, "existing-id")
        request = urlopen_mock.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer private-api-key")
        self.assertNotIn("private-api-key", request.full_url)
        self.assertIn(b'name="file"; filename="stable-image.png"', request.data)
        self.assertIn(b"image-bytes", request.data)

    def test_client_retries_transient_rate_limit(self) -> None:
        settings = RoboflowSettings(
            api_key="private-api-key",
            workspace="workspace",
            project="project",
            timeout_seconds=5,
        )
        rate_limited = HTTPError(
            "https://api.roboflow.com/",
            429,
            "rate limited",
            {},
            BytesIO(b""),
        )
        success = BytesIO(b'{"success":true,"id":"new-image"}')
        with (
            patch(
                "roboflow_client.urlopen",
                side_effect=[rate_limited, success],
            ) as urlopen_mock,
            patch("roboflow_client.time.sleep"),
        ):
            result = RoboflowClient(settings).upload_image(
                b"content",
                "stable-image.png",
                "image/png",
            )

        self.assertEqual(result, "new-image")
        self.assertEqual(urlopen_mock.call_count, 2)


if __name__ == "__main__":
    unittest.main()
