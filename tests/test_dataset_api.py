from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from fastapi.testclient import TestClient
from PIL import Image

import web_app
from dataset_store import DEFAULT_CLASS_COLOR, DatasetStore, NewImage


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
        gallery_item = self.client.get("/api/dataset/images").json()["items"][0]
        self.assertEqual(gallery_item["status"], "labeled")
        self.assertEqual(gallery_item["labels"], ["bumper_damage"])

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
        gallery_item = self.client.get("/api/dataset/images").json()["items"][0]
        self.assertEqual(gallery_item["status"], "unlabeled")
        self.assertEqual(gallery_item["labels"], [])

    def test_coco_export_includes_annotated_images_and_boxes(self) -> None:
        annotated, unlabeled = self.upload_batch(
            ["annotated.png", "unlabeled.png"]
        )
        dataset_class = self.client.post(
            "/api/dataset/classes",
            json={"name": "bumper_damage"},
        ).json()
        annotation = {
            "classId": dataset_class["id"],
            "x": 0.1,
            "y": 0.2,
            "width": 0.3,
            "height": 0.4,
        }
        saved = self.client.put(
            f"/api/dataset/images/{annotated['id']}/annotations",
            json={"annotations": [annotation]},
        )
        self.assertEqual(saved.status_code, 200, saved.text)

        response = self.client.get("/api/dataset/export/coco")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["content-type"], "application/zip")
        self.assertIn("dataset-coco.zip", response.headers["content-disposition"])
        stored_image = self.store.get_image(annotated["id"])
        with ZipFile(BytesIO(response.content)) as archive:
            self.assertEqual(
                set(archive.namelist()),
                {
                    "annotations.json",
                    f"images/{stored_image['storage_name']}",
                },
            )
            coco = json.loads(archive.read("annotations.json"))
            self.assertEqual(len(coco["images"]), 1)
            self.assertEqual(coco["images"][0]["width"], 18)
            self.assertEqual(coco["images"][0]["height"], 12)
            self.assertEqual(
                coco["categories"],
                [
                    {
                        "id": 1,
                        "name": "bumper_damage",
                        "supercategory": "",
                    }
                ],
            )
            exported_annotation = coco["annotations"][0]
            self.assertEqual(exported_annotation["image_id"], coco["images"][0]["id"])
            self.assertEqual(exported_annotation["category_id"], 1)
            self.assertEqual(exported_annotation["iscrowd"], 0)
            for actual, expected in zip(
                exported_annotation["bbox"],
                [1.8, 2.4, 5.4, 4.8],
            ):
                self.assertAlmostEqual(actual, expected)
            self.assertAlmostEqual(exported_annotation["area"], 25.92)
            self.assertNotEqual(coco["images"][0]["id"], unlabeled["id"])

    def test_selected_coco_export_contains_only_requested_annotated_images(self) -> None:
        first, second, unlabeled = self.upload_batch(
            ["first.png", "second.png", "unlabeled.png"]
        )
        dataset_class = self.client.post(
            "/api/dataset/classes",
            json={"name": "bumper_damage"},
        ).json()
        annotation = {
            "classId": dataset_class["id"],
            "x": 0.1,
            "y": 0.2,
            "width": 0.3,
            "height": 0.4,
        }
        for image in (first, second):
            saved = self.client.put(
                f"/api/dataset/images/{image['id']}/annotations",
                json={"annotations": [annotation]},
            )
            self.assertEqual(saved.status_code, 200, saved.text)

        response = self.client.post(
            "/api/dataset/export/coco",
            json={"imageIds": [first["id"]]},
        )

        self.assertEqual(response.status_code, 200, response.text)
        with ZipFile(BytesIO(response.content)) as archive:
            coco = json.loads(archive.read("annotations.json"))
            self.assertEqual(len(coco["images"]), 1)
            self.assertEqual(len(coco["annotations"]), 1)
            self.assertNotIn(
                self.store.get_image(second["id"])["storage_name"],
                " ".join(archive.namelist()),
            )

        unannotated_selection = self.client.post(
            "/api/dataset/export/coco",
            json={"imageIds": [first["id"], unlabeled["id"]]},
        )
        self.assertEqual(unannotated_selection.status_code, 422)

        missing_image = self.client.post(
            "/api/dataset/export/coco",
            json={"imageIds": ["missing-image"]},
        )
        self.assertEqual(missing_image.status_code, 404)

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

    def test_delete_removes_selected_image_and_linked_data_but_keeps_file(self) -> None:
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
        preflight = self.client.options(
            "/api/dataset/images",
            headers={
                "Origin": "http://localhost:5500",
                "Access-Control-Request-Method": "DELETE",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        self.assertEqual(preflight.status_code, 200, preflight.text)
        self.assertEqual(
            preflight.headers["access-control-allow-origin"],
            "http://localhost:5500",
        )
        self.assertIn(
            "DELETE",
            preflight.headers["access-control-allow-methods"],
        )
        self.assertIn(
            "content-type",
            preflight.headers["access-control-allow-headers"].lower(),
        )
        response = self.client.request(
            "DELETE",
            "/api/dataset/images",
            json={"imageIds": [image_id]},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"deleted": [image_id], "count": 1})
        self.assertTrue(stored_path.exists())
        self.assertEqual(self.client.get(images[0]["imageUrl"]).status_code, 404)
        self.assertEqual(
            self.client.get(
                f"/api/dataset/images/{image_id}/annotations"
            ).status_code,
            404,
        )
        gallery = self.client.get("/api/dataset/images").json()
        self.assertEqual(gallery["total"], 1)
        self.assertNotIn(image_id, {item["id"] for item in gallery["items"]})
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
                    "SELECT COUNT(*) FROM image_labels WHERE image_id = ?",
                    (image_id,),
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM annotations WHERE image_id = ?",
                    (image_id,),
                ).fetchone()[0],
                0,
            )

    def test_delete_database_error_does_not_partially_delete(self) -> None:
        images = self.upload_batch()
        with closing(sqlite3.connect(self.store.database_path)) as connection:
            connection.execute(
                """
                CREATE TRIGGER reject_image_delete
                BEFORE DELETE ON images
                BEGIN
                    SELECT RAISE(ABORT, 'simulated database failure');
                END
                """
            )
            connection.commit()

        with TestClient(
            web_app.app,
            client=("127.0.0.1", 50000),
            raise_server_exceptions=False,
        ) as error_client:
            response = error_client.request(
                "DELETE",
                "/api/dataset/images",
                json={"imageIds": [image["id"] for image in images]},
            )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.json(),
            {"detail": "Could not delete dataset images"},
        )
        with closing(sqlite3.connect(self.store.database_path)) as connection:
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM images"
                ).fetchone()[0],
                2,
            )
        self.assertEqual(self.client.get("/api/dataset/images").json()["total"], 2)

    def test_delete_also_removes_linked_detection_history(self) -> None:
        images = self.upload_batch()
        image_id = images[0]["id"]
        detection_id = "delete-guard-task"
        self.store.create_inspection(
            inspection_id=detection_id,
            time="2026-01-01T00:00:00+00:00",
            channel="upload",
            source="referenced-image.png",
            cars=0,
            confidences=[],
            legacy_status="Ready",
            status="completed",
        )
        with closing(sqlite3.connect(self.store.database_path)) as connection:
            connection.execute(
                """
                INSERT INTO detection_results (
                    id, image_id, review_status, reviewed_at, feedback_exported_at
                ) VALUES (?, ?, 'approved', NULL, NULL)
                """,
                (detection_id, image_id),
            )
            connection.commit()

        response = self.client.request(
            "DELETE",
            "/api/dataset/images",
            json={"imageIds": [image_id, images[1]["id"]]},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"deleted": [image_id, images[1]["id"]], "count": 2},
        )
        self.assertEqual(self.client.get("/api/dataset/images").json()["total"], 0)
        with closing(sqlite3.connect(self.store.database_path)) as connection:
            for deleted_image_id in (image_id, images[1]["id"]):
                self.assertEqual(
                    connection.execute(
                        "SELECT COUNT(*) FROM images WHERE id = ?",
                        (deleted_image_id,),
                    ).fetchone()[0],
                    0,
                )
            for table, column in (
                ("inspection_history", "id"),
                ("detection_results", "id"),
                ("detection_objects", "detection_id"),
            ):
                with self.subTest(table=table):
                    self.assertEqual(
                        connection.execute(
                            f"SELECT COUNT(*) FROM {table} WHERE {column} = ?",
                            (detection_id,),
                        ).fetchone()[0],
                        0,
                    )

    def test_delete_rejects_empty_duplicate_and_missing_ids_without_partial_delete(self) -> None:
        images = self.upload_batch()

        empty = self.client.request(
            "DELETE",
            "/api/dataset/images",
            json={"imageIds": []},
        )
        self.assertEqual(empty.status_code, 422)

        invalid = self.client.request(
            "DELETE",
            "/api/dataset/images",
            json={"imageIds": [" "]},
        )
        self.assertEqual(invalid.status_code, 422)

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
        self.assertEqual(labeled.json()["total"], 4)
        unlabeled = self.client.get("/api/dataset/images?status=unlabeled")
        self.assertEqual(unlabeled.json()["total"], 0)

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

    def test_v6_detection_schema_migrates_without_losing_review_data(self) -> None:
        database_path = Path(self.temp_directory.name) / "legacy-v6.sqlite3"
        with closing(sqlite3.connect(database_path)) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript(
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
                    updated_at TEXT,
                    deleted_at TEXT
                );
                CREATE TABLE classes (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    name_key TEXT NOT NULL UNIQUE,
                    color TEXT NOT NULL
                );
                CREATE TABLE inspection_history (
                    id TEXT PRIMARY KEY,
                    time TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    source TEXT NOT NULL,
                    cars INTEGER NOT NULL,
                    confidences TEXT NOT NULL,
                    legacy_status TEXT NOT NULL,
                    status TEXT,
                    review_outcome TEXT
                );
                CREATE TABLE detection_results (
                    id TEXT PRIMARY KEY REFERENCES inspection_history(id) ON DELETE CASCADE,
                    image_id TEXT NOT NULL UNIQUE REFERENCES images(id) ON DELETE RESTRICT,
                    review_status TEXT NOT NULL,
                    reviewed_at TEXT,
                    feedback_exported_at TEXT
                );
                CREATE TABLE detection_objects (
                    id TEXT PRIMARY KEY,
                    detection_id TEXT NOT NULL REFERENCES detection_results(id) ON DELETE CASCADE,
                    model_class_id INTEGER NOT NULL,
                    model_class_name TEXT NOT NULL,
                    detected_class_id TEXT REFERENCES classes(id) ON DELETE SET NULL,
                    class_id TEXT REFERENCES classes(id) ON DELETE SET NULL,
                    confidence REAL NOT NULL,
                    detected_x REAL NOT NULL,
                    detected_y REAL NOT NULL,
                    detected_width REAL NOT NULL,
                    detected_height REAL NOT NULL,
                    x REAL NOT NULL,
                    y REAL NOT NULL,
                    width REAL NOT NULL,
                    height REAL NOT NULL,
                    review_status TEXT NOT NULL
                );
                INSERT INTO images VALUES (
                    'legacy-image', 'legacy.png', 'legacy.png', 'image/png',
                    18, 12, 'upload', '2026-01-01T00:00:00+00:00', NULL, NULL
                );
                INSERT INTO classes VALUES ('legacy-class', 'car', 'car', '#e54b43');
                INSERT INTO inspection_history VALUES (
                    'legacy-task', '2026-01-01T00:00:00+00:00', 'upload',
                    'legacy.png', 1, '[0.9]', 'Ready', 'completed', NULL
                );
                INSERT INTO detection_results VALUES (
                    'legacy-task', 'legacy-image', 'approved',
                    '2026-01-01T00:00:00+00:00', NULL
                );
                INSERT INTO detection_objects VALUES (
                    'legacy-object', 'legacy-task', 2, 'car', 'legacy-class',
                    'legacy-class', 0.9, 0.1, 0.1, 0.2, 0.2,
                    0.1, 0.1, 0.2, 0.2, 'rejected'
                );
                PRAGMA user_version = 6;
                """
            )

        legacy_store = DatasetStore(
            database_path,
            Path(self.temp_directory.name) / "legacy-v6-images",
        )
        legacy_store.initialize()

        result = legacy_store.get_detection_result("legacy-task")
        self.assertIsNotNone(result)
        self.assertEqual(result["image"]["id"], "legacy-image")
        self.assertEqual(result["objects"][0]["status"], "rejected")
        self.assertEqual(legacy_store.list_images(0, 10, "", "", "", "")[1], 1)
        with closing(sqlite3.connect(database_path)) as connection:
            self.assertEqual(
                connection.execute("PRAGMA user_version").fetchone()[0],
                7,
            )
            self.assertEqual(
                connection.execute("PRAGMA foreign_key_check").fetchall(),
                [],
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
            connection.execute(
                """
                CREATE TABLE roboflow_uploads (
                    image_id TEXT PRIMARY KEY,
                    roboflow_image_id TEXT NOT NULL,
                    uploaded_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                INSERT INTO roboflow_uploads (
                    image_id, roboflow_image_id, uploaded_at
                ) VALUES (?, ?, ?)
                """,
                ("legacy-image", "external-id", "2024-01-01T00:00:00+00:00"),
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
                7,
            )
            self.assertIsNone(
                connection.execute(
                    """
                    SELECT name FROM sqlite_master
                    WHERE type = 'table' AND name = 'roboflow_uploads'
                    """
                ).fetchone()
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
if __name__ == "__main__":
    unittest.main()
