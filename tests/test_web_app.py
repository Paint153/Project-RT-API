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
            for method in ("POST", "DELETE"):
                with self.subTest(origin=origin, method=method):
                    response = self.client.options(
                        "/api/dataset/images",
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
