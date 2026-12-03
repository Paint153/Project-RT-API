from __future__ import annotations

import json
import sqlite3
import unittest
from contextlib import closing
from datetime import datetime
from io import BytesIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

import web_app
from detector import Detection, RTDETRDetector
from dataset_store import DatasetStore


def image_bytes(image_format: str = "PNG") -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (32, 24), color="white").save(buffer, format=image_format)
    return buffer.getvalue()


class WebAppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        temporary_root = Path(self.temp_directory.name)
        self.store = DatasetStore(
            temporary_root / "gallery.sqlite3",
            temporary_root / "images",
        )
        self.store_patch = patch.object(
            web_app,
            "dataset_store",
            self.store,
        )
        self.store_patch.start()
        self.client_context = TestClient(web_app.app)
        self.client = self.client_context.__enter__()
        web_app.history.clear()
        self.detector = SimpleNamespace(
            status=SimpleNamespace(value="Loaded"),
            detect_cars=Mock(
                return_value=[
                    Detection(1, 2, 20, 18, 0.94),
                    Detection(8, 4, 30, 22, 0.82),
                ]
            ),
        )
        self.detector_patch = patch.object(web_app, "detector", self.detector)
        self.detector_patch.start()

    def tearDown(self) -> None:
        self.detector_patch.stop()
        web_app.history.clear()
        self.client_context.__exit__(None, None, None)
        self.store_patch.stop()
        self.temp_directory.cleanup()

    def test_upload_returns_detection_schema_and_records_iso_history(self) -> None:
        response = self.client.post(
            "/api/detect/upload?conf=0.50",
            files={"file": ("..\\car.jpg", image_bytes(), "text/plain")},
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(
            {key: body[key] for key in ("carCount", "detections")},
            {
                "carCount": 2,
                "detections": [
                    {
                        "x1": 1,
                        "y1": 2,
                        "x2": 20,
                        "y2": 18,
                        "confidence": 0.94,
                    },
                    {
                        "x1": 8,
                        "y1": 4,
                        "x2": 30,
                        "y2": 22,
                        "confidence": 0.82,
                    },
                ],
            },
        )
        self.assertTrue(body["detectionId"])
        self.assertEqual(body["reviewStatus"], "pending")
        self.assertEqual(body["image"]["width"], 32)
        self.assertEqual(body["image"]["height"], 24)
        self.assertEqual(len(body["objects"]), 2)
        self.assertEqual(body["objects"][0]["className"], "car")
        self.assertEqual(body["objects"][0]["modelClassId"], 2)
        self.assertEqual(
            body["objects"][0]["x"],
            1 / 32,
        )
        self.assertEqual(
            body["objects"][0]["width"],
            19 / 32,
        )
        self.detector.detect_cars.assert_called_once()
        self.assertEqual(
            self.detector.detect_cars.call_args.kwargs["conf_threshold"],
            0.5,
        )

        history_response = self.client.get("/api/history")
        self.assertEqual(history_response.status_code, 200)
        item = history_response.json()["items"][0]
        self.assertEqual(item["detectionId"], body["detectionId"])
        self.assertEqual(item["reviewStatus"], "pending")
        self.assertEqual(item["sourceType"], "image")
        self.assertEqual(item["fileName"], "car.jpg")
        self.assertEqual(item["detectedClasses"], ["car"])
        self.assertAlmostEqual(item["avgConfidence"], 0.88)
        self.assertEqual(item["thumbnailUrl"], item["imageUrl"])
        self.assertEqual(item["inspectionStatus"], "completed")
        self.assertIsNone(item["reviewOutcome"])
        self.assertEqual(
            {key: item[key] for key in ("channel", "source", "cars", "confidences", "status")},
            {
                "channel": "upload",
                "source": "car.jpg",
                "cars": 2,
                "confidences": [0.94, 0.82],
                "status": "สำเร็จ",
            },
        )
        self.assertIsNotNone(datetime.fromisoformat(item["time"]).tzinfo)

        web_app.history.clear()
        persisted_history = self.client.get("/api/history").json()["items"]
        self.assertEqual(persisted_history[0]["id"], body["detectionId"])
        result = self.client.get(
            f"/api/detections/{body['detectionId']}"
        )
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["objects"], body["objects"])
        self.assertEqual(result.json()["detections"], body["objects"])
        self.assertEqual(result.json()["modelName"], "RT-DETR")
        self.assertIsNone(result.json()["modelVersion"])
        self.assertEqual(result.json()["createdAt"], item["time"])
        self.assertEqual(
            result.json()["imageUrl"],
            result.json()["image"]["imageUrl"],
        )
        self.assertIn(body["image"]["id"], result.json()["imageUrl"])
        self.assertEqual(
            result.json()["detections"][0]["reviewStatus"],
            "pending",
        )
        self.assertEqual(self.client.get("/api/dataset/images").json()["total"], 0)
        self.assertEqual(
            self.client.get(body["image"]["imageUrl"]).status_code,
            200,
        )
        self.assertEqual(
            self.client.get(
                f"/api/dataset/images/{body['image']['id']}/annotations"
            ).status_code,
            404,
        )
        with closing(sqlite3.connect(self.store.database_path)) as connection:
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM images WHERE id = ?",
                    (body["image"]["id"],),
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM detection_staging_images WHERE id = ?",
                    (body["image"]["id"],),
                ).fetchone()[0],
                1,
            )

    def test_live_frame_returns_detections_without_persisting_history(self) -> None:
        response = self.client.post(
            "/api/detect/frame?conf=0.60",
            files={"file": ("frame.png", image_bytes(), "image/png")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "detections": [
                    {
                        "className": "car",
                        "confidence": 0.94,
                        "x1": 1,
                        "y1": 2,
                        "x2": 20,
                        "y2": 18,
                    },
                    {
                        "className": "car",
                        "confidence": 0.82,
                        "x1": 8,
                        "y1": 4,
                        "x2": 30,
                        "y2": 22,
                    },
                ],
                "carCount": 2,
            },
        )
        self.assertEqual(
            self.detector.detect_cars.call_args.args[0].shape[:2],
            (24, 32),
        )
        self.assertEqual(
            self.detector.detect_cars.call_args.kwargs["conf_threshold"],
            0.6,
        )
        self.assertEqual(self.client.get("/api/history").json()["total"], 0)
        dashboard = self.client.get("/api/dashboard/summary").json()
        self.assertEqual(dashboard["totalVehiclesSubmitted"], 0)
        with closing(sqlite3.connect(self.store.database_path)) as connection:
            for table in (
                "inspection_history",
                "detection_results",
                "detection_staging_images",
                "images",
            ):
                self.assertEqual(
                    connection.execute(
                        f"SELECT COUNT(*) FROM {table}"
                    ).fetchone()[0],
                    0,
                    table,
                )

    def test_live_frame_returns_empty_detections_without_persistence(self) -> None:
        self.detector.detect_cars.return_value = []

        response = self.client.post(
            "/api/detect/frame",
            files={"file": ("empty.png", image_bytes(), "image/png")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"detections": [], "carCount": 0})
        self.assertEqual(self.client.get("/api/history").json()["total"], 0)

    def test_live_frame_validates_confidence_file_type_and_size(self) -> None:
        invalid_confidence = self.client.post(
            "/api/detect/frame?conf=0.96",
            files={"file": ("frame.png", image_bytes(), "image/png")},
        )
        self.assertEqual(invalid_confidence.status_code, 400)
        self.assertIsInstance(invalid_confidence.json()["detail"], str)

        non_numeric_confidence = self.client.post(
            "/api/detect/frame?conf=high",
            files={"file": ("frame.png", image_bytes(), "image/png")},
        )
        self.assertEqual(non_numeric_confidence.status_code, 422)
        self.assertIsInstance(non_numeric_confidence.json()["detail"], str)

        missing_file = self.client.post("/api/detect/frame")
        self.assertEqual(missing_file.status_code, 422)
        self.assertIsInstance(missing_file.json()["detail"], str)

        invalid_image = self.client.post(
            "/api/detect/frame",
            files={"file": ("frame.png", b"not an image", "image/png")},
        )
        self.assertEqual(invalid_image.status_code, 400)
        self.assertIsInstance(invalid_image.json()["detail"], str)

        unsupported_image = self.client.post(
            "/api/detect/frame",
            files={"file": ("frame.gif", image_bytes("GIF"), "image/gif")},
        )
        self.assertEqual(unsupported_image.status_code, 415)
        self.assertIsInstance(unsupported_image.json()["detail"], str)

        oversized_file = self.client.post(
            "/api/detect/frame",
            files={
                "file": (
                    "frame.png",
                    b"x" * (web_app.MAX_UPLOAD_BYTES + 1),
                    "image/png",
                )
            },
        )
        self.assertEqual(oversized_file.status_code, 413)
        self.assertIsInstance(oversized_file.json()["detail"], str)

    def test_live_frame_returns_explicit_error_when_inference_fails(self) -> None:
        self.detector.detect_cars.side_effect = RuntimeError("model failure")

        with self.assertLogs("web_app", level="ERROR"):
            response = self.client.post(
                "/api/detect/frame",
                files={"file": ("frame.png", image_bytes(), "image/png")},
            )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.json(),
            {"detail": "Live frame detection failed"},
        )
        self.assertEqual(self.client.get("/api/history").json()["total"], 0)

    def test_delete_detection_task_removes_linked_labels_and_annotations(self) -> None:
        dataset_class = self.client.post(
            "/api/dataset/classes",
            json={"name": "car"},
        ).json()
        detected = self.client.post(
            "/api/detect/upload",
            files={"file": ("keep-image.png", image_bytes(), "image/png")},
        ).json()
        detection_id = detected["detectionId"]
        image_id = detected["image"]["id"]
        self.assertEqual(self.client.get("/api/dataset/images").json()["total"], 0)
        review = self.client.put(
            f"/api/detections/{detection_id}/review",
            json={
                "objects": [
                    {
                        "id": item["id"],
                        "status": "accepted",
                        "classId": dataset_class["id"],
                    }
                    for item in detected["objects"]
                ]
            },
        )
        self.assertEqual(review.status_code, 200, review.text)
        exported = self.client.post(
            f"/api/detections/{detection_id}/export-feedback"
        )
        self.assertEqual(exported.status_code, 200, exported.text)

        annotation = {
            "classId": dataset_class["id"],
            "x": 0.1,
            "y": 0.1,
            "width": 0.3,
            "height": 0.3,
        }
        saved_annotations = self.client.put(
            f"/api/dataset/images/{image_id}/annotations",
            json={"annotations": [annotation]},
        )
        self.assertEqual(saved_annotations.status_code, 200, saved_annotations.text)
        self.store.add_label(image_id, dataset_class["id"])

        image = self.store.get_image(image_id)
        stored_path = self.store.image_path(image["storage_name"])
        self.assertTrue(stored_path.is_file())

        preflight = self.client.options(
            f"/api/detections/{detection_id}",
            headers={
                "Origin": "http://localhost:5500",
                "Access-Control-Request-Method": "DELETE",
            },
        )
        self.assertEqual(preflight.status_code, 200, preflight.text)
        self.assertIn(
            "DELETE",
            preflight.headers["access-control-allow-methods"],
        )

        deleted = self.client.delete(f"/api/detections/{detection_id}")
        self.assertEqual(deleted.status_code, 204)
        self.assertEqual(deleted.content, b"")
        self.assertEqual(
            self.client.get(f"/api/detections/{detection_id}").status_code,
            404,
        )
        self.assertNotIn(
            detection_id,
            {
                item["id"]
                for item in self.client.get("/api/history").json()["items"]
            },
        )

        with closing(sqlite3.connect(self.store.database_path)) as connection:
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM inspection_history WHERE id = ?",
                    (detection_id,),
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM detection_results WHERE id = ?",
                    (detection_id,),
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM detection_objects WHERE detection_id = ?",
                    (detection_id,),
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM images WHERE id = ? AND deleted_at IS NULL",
                    (image_id,),
                ).fetchone()[0],
                1,
            )
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM annotations WHERE image_id = ?",
                    (image_id,),
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM image_labels WHERE image_id = ?",
                    (image_id,),
                ).fetchone()[0],
                0,
            )

        self.assertTrue(stored_path.is_file())
        self.assertEqual(self.client.get("/api/dataset/images").json()["total"], 1)
        self.assertEqual(
            self.client.get(
                f"/api/dataset/images/{image_id}/annotations"
            ).json()["annotations"],
            [],
        )
        self.assertEqual(
            self.client.get("/api/dataset/classes").json()["items"][0]["id"],
            dataset_class["id"],
        )

    def test_delete_detection_task_returns_404_for_missing_task(self) -> None:
        self.store.create_inspection(
            inspection_id="legacy-task",
            time=datetime.now().astimezone().isoformat(timespec="seconds"),
            channel="upload",
            source="legacy.png",
            cars=0,
            confidences=[],
            legacy_status="Ready",
            status="pending",
        )

        response = self.client.delete("/api/detections/legacy-task")

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json(), {"detail": "Detection result not found"})
        with closing(sqlite3.connect(self.store.database_path)) as connection:
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM inspection_history WHERE id = ?",
                    ("legacy-task",),
                ).fetchone()[0],
                1,
            )

    def test_discarding_unexported_detection_removes_staging_record(self) -> None:
        detected = self.client.post(
            "/api/detect/upload",
            files={"file": ("discard-staged.png", image_bytes(), "image/png")},
        ).json()
        detection_id = detected["detectionId"]
        image_id = detected["image"]["id"]
        image = self.store.get_image(image_id)
        stored_path = self.store.image_path(image["storage_name"])

        discarded = self.client.delete(f"/api/detections/{detection_id}")

        self.assertEqual(discarded.status_code, 204)
        self.assertEqual(self.client.get("/api/dataset/images").json()["total"], 0)
        self.assertTrue(stored_path.is_file())
        with closing(sqlite3.connect(self.store.database_path)) as connection:
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM images WHERE id = ?",
                    (image_id,),
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM detection_staging_images WHERE id = ?",
                    (image_id,),
                ).fetchone()[0],
                0,
            )

    def test_delete_detection_task_returns_500_and_rolls_back_on_database_error(self) -> None:
        dataset_class = self.client.post(
            "/api/dataset/classes",
            json={"name": "car"},
        ).json()
        detected = self.client.post(
            "/api/detect/upload",
            files={"file": ("db-error.png", image_bytes(), "image/png")},
        ).json()
        detection_id = detected["detectionId"]
        image_id = detected["image"]["id"]
        reviewed = self.client.put(
            f"/api/detections/{detection_id}/review",
            json={
                "objects": [
                    {
                        "id": item["id"],
                        "status": "accepted",
                        "classId": dataset_class["id"],
                    }
                    for item in detected["objects"]
                ]
            },
        )
        self.assertEqual(reviewed.status_code, 200, reviewed.text)
        exported = self.client.post(
            f"/api/detections/{detection_id}/export-feedback"
        )
        self.assertEqual(exported.status_code, 200, exported.text)
        self.client.put(
            f"/api/dataset/images/{image_id}/annotations",
            json={
                "annotations": [
                    {
                        "classId": dataset_class["id"],
                        "x": 0.1,
                        "y": 0.1,
                        "width": 0.3,
                        "height": 0.3,
                    }
                ]
            },
        )
        self.store.add_label(image_id, dataset_class["id"])
        with closing(sqlite3.connect(self.store.database_path)) as connection:
            connection.execute(
                """
                CREATE TRIGGER reject_detection_task_delete
                BEFORE DELETE ON inspection_history
                BEGIN
                    SELECT RAISE(ABORT, 'simulated database failure');
                END
                """
            )
            connection.commit()

        with TestClient(
            web_app.app,
            raise_server_exceptions=False,
        ) as error_client:
            response = error_client.delete(
                f"/api/detections/{detection_id}"
            )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": "Internal server error"})
        self.assertEqual(
            self.client.get(f"/api/detections/{detection_id}").status_code,
            200,
        )
        with closing(sqlite3.connect(self.store.database_path)) as connection:
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM detection_objects WHERE detection_id = ?",
                    (detection_id,),
                ).fetchone()[0],
                2,
            )
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM annotations WHERE image_id = ?",
                    (image_id,),
                ).fetchone()[0],
                1,
            )
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM image_labels WHERE image_id = ?",
                    (image_id,),
                ).fetchone()[0],
                1,
            )

    def test_detection_review_and_feedback_export_are_persistent_and_idempotent(self) -> None:
        dataset_class = self.client.post(
            "/api/dataset/classes",
            json={"name": "car"},
        ).json()
        detected = self.client.post(
            "/api/detect/upload",
            files={"file": ("review.png", image_bytes(), "image/png")},
        ).json()
        self.assertEqual(self.client.get("/api/dataset/images").json()["total"], 0)
        detection_id = detected["detectionId"]
        first, second = detected["objects"]

        pending = self.client.get(
            f"/api/detections/{detection_id}"
        )
        self.assertEqual(pending.status_code, 200)
        self.assertEqual(pending.json()["status"], "pending")
        self.assertEqual(
            [item["status"] for item in pending.json()["objects"]],
            ["pending", "pending"],
        )

        export_before_review = self.client.post(
            f"/api/detections/{detection_id}/export-feedback"
        )
        self.assertEqual(export_before_review.status_code, 409)

        partial_review = self.client.put(
            f"/api/detections/{detection_id}/review",
            json={"objects": [{"id": first["id"], "status": "accepted"}]},
        )
        self.assertEqual(partial_review.status_code, 200)
        self.assertEqual(partial_review.json()["status"], "pending")
        self.assertEqual(
            partial_review.json()["objects"][0]["classId"],
            dataset_class["id"],
        )

        complete_review = self.client.put(
            f"/api/detections/{detection_id}/review",
            json={"objects": [{"id": second["id"], "status": "rejected"}]},
        )
        self.assertEqual(complete_review.status_code, 200)
        self.assertEqual(complete_review.json()["status"], "approved")
        self.assertIsNotNone(complete_review.json()["reviewedAt"])
        self.assertEqual(
            [item["status"] for item in complete_review.json()["objects"]],
            ["accepted", "rejected"],
        )

        history_item = next(
            item
            for item in self.client.get("/api/history").json()["items"]
            if item["id"] == detection_id
        )
        self.assertEqual(history_item["reviewStatus"], "approved")

        exported = self.client.post(
            f"/api/detections/{detection_id}/export-feedback"
        )
        self.assertEqual(exported.status_code, 200, exported.text)
        self.assertEqual(exported.json()["source"], "feedback")
        self.assertEqual(exported.json()["imageId"], detected["image"]["id"])
        self.assertEqual(
            exported.json()["annotations"],
            [
                {
                    "id": first["id"],
                    "classId": dataset_class["id"],
                    "x": first["x"],
                    "y": first["y"],
                    "width": first["width"],
                    "height": first["height"],
                }
            ],
        )

        repeated_export = self.client.post(
            f"/api/detections/{detection_id}/export-feedback"
        )
        self.assertEqual(repeated_export.status_code, 200)
        self.assertEqual(repeated_export.json()["imageId"], exported.json()["imageId"])
        self.assertEqual(
            repeated_export.json()["annotations"],
            exported.json()["annotations"],
        )
        feedback_images = self.client.get(
            "/api/dataset/images?source=feedback"
        ).json()
        self.assertEqual(feedback_images["total"], 1)
        self.assertEqual(feedback_images["items"][0]["id"], detected["image"]["id"])

    def test_export_all_rejected_objects_as_negative_dataset_image(self) -> None:
        detected = self.client.post(
            "/api/detect/upload",
            files={"file": ("negative-sample.png", image_bytes(), "image/png")},
        ).json()
        self.assertEqual(self.client.get("/api/dataset/images").json()["total"], 0)
        detection_id = detected["detectionId"]
        rejected = self.client.put(
            f"/api/detections/{detection_id}/review",
            json={
                "objects": [
                    {"id": item["id"], "status": "rejected"}
                    for item in detected["objects"]
                ]
            },
        )
        self.assertEqual(rejected.status_code, 200, rejected.text)
        self.assertEqual(rejected.json()["status"], "approved")
        self.assertTrue(
            all(item["status"] == "rejected" for item in rejected.json()["objects"])
        )

        exported = self.client.post(
            f"/api/detections/{detection_id}/export-feedback"
        )

        self.assertEqual(exported.status_code, 200, exported.text)
        self.assertEqual(exported.json()["source"], "feedback")
        self.assertEqual(exported.json()["imageId"], detected["image"]["id"])
        self.assertEqual(exported.json()["annotations"], [])
        images = self.client.get("/api/dataset/images?source=feedback").json()
        self.assertEqual(images["total"], 1)
        self.assertEqual(images["items"][0]["id"], detected["image"]["id"])
        self.assertEqual(images["items"][0]["labels"], [])
        self.assertEqual(images["items"][0]["status"], "unlabeled")
        self.assertEqual(
            self.client.get(
                f"/api/dataset/images/{detected['image']['id']}/annotations"
            ).json()["annotations"],
            [],
        )
        coco_response = self.client.get("/api/dataset/export/coco")
        self.assertEqual(coco_response.status_code, 200, coco_response.text)
        with ZipFile(BytesIO(coco_response.content)) as archive:
            coco = json.loads(archive.read("annotations.json"))
        self.assertEqual(len(coco["images"]), 1)
        self.assertEqual(coco["annotations"], [])

    def test_delete_removes_linked_detection_history_and_keeps_file(self) -> None:
        dataset_class = self.client.post(
            "/api/dataset/classes",
            json={"name": "car"},
        ).json()
        detected = self.client.post(
            "/api/detect/upload",
            files={"file": ("delete-me.png", image_bytes(), "image/png")},
        ).json()
        detection_id = detected["detectionId"]
        image_id = detected["image"]["id"]
        first, second = detected["objects"]
        reviewed = self.client.put(
            f"/api/detections/{detection_id}/review",
            json={
                "objects": [
                    {
                        "id": first["id"],
                        "status": "accepted",
                        "classId": dataset_class["id"],
                    },
                    {"id": second["id"], "status": "rejected"},
                ]
            },
        )
        self.assertEqual(reviewed.status_code, 200, reviewed.text)
        exported = self.client.post(
            f"/api/detections/{detection_id}/export-feedback"
        )
        self.assertEqual(exported.status_code, 200, exported.text)
        stored_path = self.store.image_path(
            self.store.get_image(image_id)["storage_name"]
        )

        with TestClient(
            web_app.app,
            client=("127.0.0.1", 50000),
        ) as local_client:
            deleted = local_client.request(
                "DELETE",
                "/api/dataset/images",
                json={"imageIds": [image_id]},
            )

        self.assertEqual(deleted.status_code, 200, deleted.text)
        self.assertEqual(
            deleted.json(),
            {"deleted": [image_id], "count": 1},
        )
        self.assertTrue(stored_path.exists())
        self.assertEqual(self.client.get(f"/images/{image_id}").status_code, 404)
        self.assertEqual(self.client.get("/api/dataset/images").json()["total"], 0)
        self.assertEqual(
            self.client.get("/api/dataset/images?source=feedback").json()["total"],
            0,
        )
        self.assertEqual(
            self.client.get("/api/dataset/classes").json()["items"][0]["count"],
            0,
        )
        with closing(sqlite3.connect(self.store.database_path)) as connection:
            for table, column, value in (
                ("images", "id", image_id),
                ("annotations", "image_id", image_id),
                ("image_labels", "image_id", image_id),
                ("inspection_history", "id", detection_id),
                ("detection_results", "id", detection_id),
                ("detection_objects", "detection_id", detection_id),
            ):
                with self.subTest(table=table):
                    self.assertEqual(
                        connection.execute(
                            f"SELECT COUNT(*) FROM {table} WHERE {column} = ?",
                            (value,),
                        ).fetchone()[0],
                        0,
                    )

        history_ids = {
            item["detectionId"]
            for item in self.client.get("/api/history").json()["items"]
        }
        self.assertNotIn(detection_id, history_ids)
        self.assertEqual(
            self.client.get(f"/api/detections/{detection_id}").status_code,
            404,
        )
        repeated_export = self.client.post(
            f"/api/detections/{detection_id}/export-feedback"
        )
        self.assertEqual(repeated_export.status_code, 404)

    def test_detection_review_validates_references_and_corrected_boxes(self) -> None:
        car_class = self.client.post(
            "/api/dataset/classes",
            json={"name": "car"},
        ).json()
        truck_class = self.client.post(
            "/api/dataset/classes",
            json={"name": "truck"},
        ).json()
        detected = self.client.post(
            "/api/detect/upload",
            files={"file": ("corrected.png", image_bytes(), "image/png")},
        ).json()
        detection_id = detected["detectionId"]
        first, second = detected["objects"]

        atomic_review = self.client.put(
            f"/api/detections/{detection_id}/review",
            json={
                "objects": [
                    {"id": first["id"], "status": "accepted"},
                    {"id": "missing-object", "status": "accepted"},
                ]
            },
        )
        self.assertEqual(atomic_review.status_code, 404)

        missing_result = self.client.get("/api/detections/missing")
        missing_review = self.client.put(
            "/api/detections/missing/review",
            json={"objects": [{"id": first["id"], "status": "accepted"}]},
        )
        self.assertEqual(missing_result.status_code, 404)
        self.assertEqual(missing_review.status_code, 404)

        invalid_class = self.client.put(
            f"/api/detections/{detection_id}/review",
            json={
                "objects": [
                    {
                        "id": first["id"],
                        "status": "accepted",
                        "classId": "missing-class",
                    }
                ]
            },
        )
        invalid_box = self.client.put(
            f"/api/detections/{detection_id}/review",
            json={
                "objects": [
                    {
                        "id": first["id"],
                        "status": "corrected",
                        "classId": truck_class["id"],
                        "x": 0.9,
                        "y": 0.1,
                        "width": 0.2,
                        "height": 0.2,
                    }
                ]
            },
        )
        invalid_status = self.client.put(
            f"/api/detections/{detection_id}/review",
            json={
                "objects": [
                    {"id": first["id"], "status": "pending"},
                ]
            },
        )
        self.assertEqual(invalid_class.status_code, 404)
        self.assertEqual(invalid_box.status_code, 422)
        self.assertEqual(invalid_status.status_code, 422)

        unknown_object = self.client.put(
            f"/api/detections/{detection_id}/review",
            json={
                "objects": [
                    {"id": "missing-object", "status": "accepted"},
                ]
            },
        )
        self.assertEqual(unknown_object.status_code, 404)
        self.assertEqual(
            [
                item["status"]
                for item in self.client.get(
                    f"/api/detections/{detection_id}"
                ).json()["objects"]
            ],
            ["pending", "pending"],
        )

        corrected = self.client.put(
            f"/api/detections/{detection_id}/review",
            json={
                "objects": [
                    {
                        "id": first["id"],
                        "status": "corrected",
                        "classId": truck_class["id"],
                        "x": 0.1,
                        "y": 0.1,
                        "width": 0.5,
                        "height": 0.5,
                    },
                    {"id": second["id"], "status": "rejected"},
                ]
            },
        )
        self.assertEqual(corrected.status_code, 200, corrected.text)
        self.assertEqual(corrected.json()["status"], "corrected")
        self.assertEqual(corrected.json()["objects"][0]["classId"], truck_class["id"])
        self.assertEqual(corrected.json()["objects"][0]["status"], "corrected")
        self.assertEqual(corrected.json()["objects"][0]["className"], "truck")
        exported = self.client.post(
            f"/api/detections/{detection_id}/export-feedback"
        )
        self.assertEqual(exported.status_code, 200, exported.text)
        self.assertEqual(
            exported.json()["annotations"][0]["classId"],
            truck_class["id"],
        )
        self.assertEqual(
            {
                key: exported.json()["annotations"][0][key]
                for key in ("x", "y", "width", "height")
            },
            {"x": 0.1, "y": 0.1, "width": 0.5, "height": 0.5},
        )
        self.assertNotEqual(car_class["id"], truck_class["id"])

    def test_detector_uses_per_request_confidence_without_changing_default(self) -> None:
        detector = RTDETRDetector("unused-model.pt", conf_threshold=0.5)
        detector._model = Mock()
        detector._model.predict.return_value = [
            SimpleNamespace(boxes=None)
        ]
        frame = np.zeros((2, 2, 3), dtype=np.uint8)

        self.assertEqual(detector.detect_cars(frame, conf_threshold=0.25), [])
        detector._model.predict.assert_called_once_with(
            frame,
            classes=[2],
            conf=0.25,
            imgsz=480,
            verbose=False,
        )

        detector._model.predict.reset_mock()
        detector.detect_cars(frame)
        self.assertEqual(detector._model.predict.call_args.kwargs["conf"], 0.5)

    def test_history_is_newest_first(self) -> None:
        web_app.add_history("upload", "older.jpg", 1, "สำเร็จ", [0.8])
        web_app.add_history("upload", "newer.jpg", 2, "สำเร็จ", [0.9, 0.7])

        response = self.client.get("/api/history")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["total"], 2)
        self.assertEqual(
            [item["source"] for item in response.json()["items"]],
            ["newer.jpg", "older.jpg"],
        )

    def test_history_search_filters_and_pagination(self) -> None:
        dataset_class = self.client.post(
            "/api/dataset/classes",
            json={"name": "car"},
        ).json()
        detections = {}
        for filename, final_status in (
            ("claim_front_bumper_042.jpg", "approved"),
            ("claim_rear_bumper_043.jpg", "corrected"),
        ):
            detected = self.client.post(
                "/api/detect/upload",
                files={"file": (filename, image_bytes(), "image/jpeg")},
            ).json()
            detections[filename] = detected
            decisions = []
            for index, obj in enumerate(detected["objects"]):
                decision = {
                    "id": obj["id"],
                    "status": "accepted" if final_status == "approved" else "rejected",
                }
                if final_status == "corrected" and index == 0:
                    decision.update(
                        {
                            "status": "corrected",
                            "classId": dataset_class["id"],
                            "x": 0.05,
                            "y": 0.1,
                            "width": 0.4,
                            "height": 0.5,
                        }
                    )
                decisions.append(decision)
            review = self.client.put(
                f"/api/detections/{detected['detectionId']}/review",
                json={"objects": decisions},
            )
            self.assertEqual(review.status_code, 200, review.text)
            self.assertEqual(review.json()["status"], final_status)

        garage_time = "2026-11-29T10:00:00+07:00"
        self.store.create_inspection(
            inspection_id="rtsp-garage-history",
            time=garage_time,
            channel="RTSP Garage Camera",
            source="rtsp://garage-camera/live",
            cars=0,
            confidences=[],
            legacy_status="สำเร็จ",
            status="completed",
        )

        paged = self.client.get(
            "/api/history",
            params={"search": "claim", "source": "image", "offset": 1, "limit": 1},
        )
        self.assertEqual(paged.status_code, 200)
        self.assertEqual(paged.json()["total"], 2)
        self.assertEqual(len(paged.json()["items"]), 1)
        self.assertEqual(
            paged.json()["items"][0]["fileName"],
            "claim_front_bumper_042.jpg",
        )
        self.assertEqual(
            paged.json()["items"][0]["source"],
            "claim_front_bumper_042.jpg",
        )

        approved = self.client.get(
            "/api/history",
            params={"search": "claim", "status": "approved", "source": "image"},
        )
        self.assertEqual(approved.json()["total"], 1)
        self.assertEqual(
            approved.json()["items"][0]["detectionId"],
            detections["claim_front_bumper_042.jpg"]["detectionId"],
        )
        corrected = self.client.get(
            "/api/history",
            params={"status": "corrected"},
        )
        self.assertEqual(corrected.json()["total"], 1)
        self.assertEqual(
            corrected.json()["items"][0]["reviewStatus"],
            "corrected",
        )

        stream_search = self.client.get(
            "/api/history",
            params={"search": "garage", "source": "rtsp"},
        )
        self.assertEqual(stream_search.json()["total"], 1)
        self.assertEqual(
            stream_search.json()["items"][0]["channel"],
            "RTSP Garage Camera",
        )
        self.assertEqual(
            self.client.get(
                "/api/history",
                params={"source": "video"},
            ).json()["total"],
            0,
        )

    def test_monitoring_summary_reports_real_metrics_and_unavailable_sources(self) -> None:
        empty = self.client.get("/api/monitoring/summary")
        self.assertEqual(empty.status_code, 200)
        self.assertEqual(empty.json()["totalDetectedObjects"], 0)
        self.assertIsNone(empty.json()["avgConfidence"])
        self.assertIsNone(empty.json()["onlineCameras"])
        self.assertIsNone(empty.json()["totalCameras"])
        self.assertIsNone(empty.json()["avgFps"])
        self.assertEqual(empty.json()["cameraMetricsStatus"], "unavailable")
        self.assertEqual(empty.json()["fpsStatus"], "unavailable")
        self.assertEqual(empty.json()["detectionMetricsStatus"], "no_data")

        self.client.post(
            "/api/detect/upload",
            files={"file": ("metrics.jpg", image_bytes(), "image/jpeg")},
        )
        populated = self.client.get("/api/monitoring/summary")
        self.assertEqual(populated.json()["totalDetectedObjects"], 2)
        self.assertAlmostEqual(populated.json()["avgConfidence"], 0.88)
        self.assertEqual(populated.json()["detectionMetricsStatus"], "available")
        self.assertEqual(
            populated.json()["scope"],
            {
                "timeRange": "all_time",
                "reviewStatuses": "all",
                "sources": ["image"],
            },
        )

    def test_dashboard_summary_counts_statuses_outcomes_and_vehicle_records(self) -> None:
        records = [
            ("pending", 2, None),
            ("processing", 3, None),
            ("completed", 4, None),
            ("completed", 5, "no_observations"),
            ("completed", 6, "observations_found"),
            ("completed", 7, "needs_more_information"),
            ("failed", 8, None),
        ]
        for index, (status, cars, outcome) in enumerate(records):
            item_id = f"inspection-{index}"
            self.store.create_inspection(
                inspection_id=item_id,
                time=f"2026-11-27T10:00:0{index}+07:00",
                channel="upload",
                source=f"car-{index}.png",
                cars=cars,
                confidences=[],
                legacy_status="",
                status=status,
            )
            if outcome:
                self.store.update_inspection(
                    item_id,
                    review_outcome=outcome,
                    update_review_outcome=True,
                )

        response = self.client.get("/api/dashboard/summary")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            {key: response.json()[key] for key in (
                "totalVehiclesSubmitted",
                "pendingCount",
                "processingCount",
                "completedCount",
                "failedCount",
            )},
            {
                "totalVehiclesSubmitted": 35,
                "pendingCount": 1,
                "processingCount": 1,
                "completedCount": 4,
                "failedCount": 1,
            },
        )
        self.assertEqual(
            response.json()["reviewOutcomeCounts"],
            {
                "noObservations": 1,
                "observationsFound": 1,
                "needsMoreInformation": 1,
            },
        )
        self.assertEqual(
            [item["id"] for item in response.json()["completedItems"]],
            ["inspection-5", "inspection-4", "inspection-3", "inspection-2"],
        )
        self.assertIsNone(response.json()["completedItems"][-1]["reviewOutcome"])

    def test_dashboard_treats_legacy_ready_as_pending_without_inventing_outcome(self) -> None:
        self.store.create_inspection(
            inspection_id="legacy-ready",
            time="2026-11-27T10:00:00+07:00",
            channel="upload",
            source="legacy.png",
            cars=2,
            confidences=[],
            legacy_status="Ready",
            status=None,
        )
        self.store.create_inspection(
            inspection_id="unknown-status",
            time="2026-11-27T10:00:01+07:00",
            channel="upload",
            source="unknown.png",
            cars=3,
            confidences=[],
            legacy_status="",
            status=None,
        )

        summary = self.client.get("/api/dashboard/summary").json()

        self.assertEqual(summary["totalVehiclesSubmitted"], 5)
        self.assertEqual(summary["pendingCount"], 1)
        self.assertEqual(summary["completedCount"], 0)
        self.assertEqual(
            summary["reviewOutcomeCounts"],
            {
                "noObservations": 0,
                "observationsFound": 0,
                "needsMoreInformation": 0,
            },
        )
        self.assertEqual(summary["completedItems"], [])

    def test_dashboard_empty_response_and_completion_does_not_infer_review(self) -> None:
        empty = self.client.get("/api/dashboard/summary")
        self.assertEqual(empty.status_code, 200)
        self.assertEqual(
            empty.json(),
            {
                "totalVehiclesSubmitted": 0,
                "pendingCount": 0,
                "processingCount": 0,
                "completedCount": 0,
                "failedCount": 0,
                "reviewOutcomeCounts": {
                    "noObservations": 0,
                    "observationsFound": 0,
                    "needsMoreInformation": 0,
                },
                "completedItems": [],
            },
        )

        response = self.client.post(
            "/api/detect/upload",
            files={"file": ("car.png", image_bytes(), "image/png")},
        )

        self.assertEqual(response.status_code, 200)
        summary = self.client.get("/api/dashboard/summary").json()
        self.assertEqual(summary["totalVehiclesSubmitted"], 2)
        self.assertEqual(summary["completedCount"], 1)
        self.assertIsNone(summary["completedItems"][0]["reviewOutcome"])

    def test_inspection_updates_validate_transitions_and_review_outcomes(self) -> None:
        inspection_id = "reviewable"
        self.store.create_inspection(
            inspection_id=inspection_id,
            time="2026-11-27T10:00:00+07:00",
            channel="upload",
            source="review.png",
            cars=1,
            confidences=[],
            legacy_status="",
            status="pending",
        )

        skipped_state = self.client.patch(
            f"/api/history/{inspection_id}",
            json={"status": "completed"},
        )
        early_outcome = self.client.patch(
            f"/api/history/{inspection_id}",
            json={"reviewOutcome": "observations_found"},
        )
        self.assertEqual(skipped_state.status_code, 409)
        self.assertEqual(early_outcome.status_code, 409)

        processing = self.client.patch(
            f"/api/history/{inspection_id}",
            json={"status": "processing"},
        )
        completed = self.client.patch(
            f"/api/history/{inspection_id}",
            json={
                "status": "completed",
                "reviewOutcome": "observations_found",
            },
        )
        invalid_outcome = self.client.patch(
            f"/api/history/{inspection_id}",
            json={"reviewOutcome": "car_detected"},
        )

        self.assertEqual(processing.status_code, 200)
        self.assertEqual(
            completed.json(),
            {
                "id": inspection_id,
                "status": "completed",
                "reviewOutcome": "observations_found",
            },
        )
        self.assertEqual(invalid_outcome.status_code, 422)
        summary = self.client.get("/api/dashboard/summary").json()
        self.assertEqual(summary["completedCount"], 1)
        self.assertEqual(summary["reviewOutcomeCounts"]["observationsFound"], 1)

    def test_failed_detection_is_counted_separately(self) -> None:
        self.detector.detect_cars.side_effect = RuntimeError("model failure")

        with self.assertLogs("web_app", level="ERROR"):
            response = self.client.post(
                "/api/detect/upload",
                files={"file": ("failed.png", image_bytes(), "image/png")},
            )

        self.assertEqual(response.status_code, 500)
        summary = self.client.get("/api/dashboard/summary").json()
        self.assertEqual(summary["failedCount"], 1)
        self.assertEqual(summary["completedCount"], 0)
        self.assertEqual(summary["reviewOutcomeCounts"]["observationsFound"], 0)

    def test_upload_rejects_invalid_confidence_and_non_image(self) -> None:
        invalid_confidence = self.client.post(
            "/api/detect/upload?conf=0.96",
            files={"file": ("car.png", image_bytes(), "image/png")},
        )
        self.assertEqual(invalid_confidence.status_code, 400)
        self.assertIsInstance(invalid_confidence.json()["detail"], str)

        non_numeric_confidence = self.client.post(
            "/api/detect/upload?conf=high",
            files={"file": ("car.png", image_bytes(), "image/png")},
        )
        self.assertEqual(non_numeric_confidence.status_code, 422)
        self.assertIsInstance(non_numeric_confidence.json()["detail"], str)

        missing_file = self.client.post("/api/detect/upload")
        self.assertEqual(missing_file.status_code, 422)
        self.assertIsInstance(missing_file.json()["detail"], str)

        invalid_image = self.client.post(
            "/api/detect/upload",
            files={"file": ("car.jpg", b"not an image", "image/jpeg")},
        )
        self.assertEqual(invalid_image.status_code, 400)
        self.assertIsInstance(invalid_image.json()["detail"], str)

    def test_upload_rejects_unsupported_format_and_oversized_file(self) -> None:
        unsupported_image = self.client.post(
            "/api/detect/upload",
            files={"file": ("car.jpg", image_bytes("GIF"), "image/jpeg")},
        )
        self.assertEqual(unsupported_image.status_code, 415)
        self.assertIsInstance(unsupported_image.json()["detail"], str)

        oversized_file = self.client.post(
            "/api/detect/upload",
            files={
                "file": (
                    "car.png",
                    b"x" * (web_app.MAX_UPLOAD_BYTES + 1),
                    "image/png",
                )
            },
        )
        self.assertEqual(oversized_file.status_code, 413)
        self.assertIsInstance(oversized_file.json()["detail"], str)

    def test_upload_returns_json_error_when_detection_fails(self) -> None:
        self.detector.detect_cars.side_effect = RuntimeError("model failure")

        with self.assertLogs("web_app", level="ERROR"):
            response = self.client.post(
                "/api/detect/upload",
                files={"file": ("car.png", image_bytes(), "image/png")},
            )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": "Image detection failed"})
        self.assertEqual(web_app.history[0]["status"], "ล้มเหลว")

    def test_cors_allows_detection_portal_origins(self) -> None:
        live_frame_preflight = self.client.options(
            "/api/detect/frame",
            headers={
                "Origin": "http://localhost:5222",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        self.assertEqual(live_frame_preflight.status_code, 200)
        self.assertEqual(
            live_frame_preflight.headers["access-control-allow-origin"],
            "http://localhost:5222",
        )

        for origin in (
            "http://localhost:5222",
            "http://127.0.0.1:5222",
        ):
            for method in ("POST", "PATCH", "DELETE"):
                with self.subTest(origin=origin, method=method):
                    response = self.client.options(
                        (
                            "/api/history/inspection-id"
                            if method == "PATCH"
                            else "/api/dataset/images"
                        ),
                        headers={
                            "Origin": origin,
                            "Access-Control-Request-Method": method,
                            "Access-Control-Request-Headers": "content-type",
                        },
                    )
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(
                        response.headers["access-control-allow-origin"],
                        origin,
                    )

    def test_dataset_returns_empty_collection_and_validates_query(self) -> None:
        response = self.client.get(
            "/api/dataset/images",
            params={
                "offset": 5,
                "limit": 10,
                "status": "unlabeled",
                "search": "car",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"items": [], "total": 0})

        for params in (
            {"offset": -1},
            {"limit": 0},
            {"limit": 101},
            {"status": "unknown"},
            {"source": "other"},
        ):
            with self.subTest(params=params):
                response = self.client.get("/api/dataset/images", params=params)
                self.assertEqual(response.status_code, 422)
                self.assertIsInstance(response.json()["detail"], str)


if __name__ == "__main__":
    unittest.main()
