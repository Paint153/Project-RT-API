from __future__ import annotations

import unittest
from datetime import datetime
from io import BytesIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch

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
        self.store_patch = patch.object(
            web_app,
            "dataset_store",
            DatasetStore(
                temporary_root / "gallery.sqlite3",
                temporary_root / "images",
            ),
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
        self.assertEqual(
            response.json(),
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
        self.detector.detect_cars.assert_called_once()
        self.assertEqual(
            self.detector.detect_cars.call_args.kwargs["conf_threshold"],
            0.5,
        )

        history_response = self.client.get("/api/history")
        self.assertEqual(history_response.status_code, 200)
        item = history_response.json()["items"][0]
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
        self.assertEqual(
            [item["source"] for item in response.json()["items"]],
            ["newer.jpg", "older.jpg"],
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
