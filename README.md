# RT-DETR Real-time Person Detection

Webcam → OpenCV capture → RT-DETR → person filter → box renderer → live display.

## Setup (Python 3.11+)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For GPU, install the CUDA build of PyTorch first (see https://pytorch.org).

## Model

Place a pretrained RT-DETR weight file at `models/rtdetr_model.pt`
(e.g. download `rtdetr-l.pt` from Ultralytics and rename it).

## Run

FastAPI backend API:

```powershell
python -m uvicorn web_app:app --reload
```

The API documentation is at `http://127.0.0.1:8000/docs`.

## Chatbot knowledge preparation

The Thai-language assistant knowledge source covers Web/API and Desktop
workflows, project-specific Q&A examples, live read-only API sources, and
safety/deployment constraints in
[`docs/chatbot-knowledge.md`](docs/chatbot-knowledge.md). An AI provider has
not been connected.

The separate static frontend is in `frontend/`. Run it in another terminal:

```powershell
python -m http.server 5500 --bind 127.0.0.1 --directory frontend
```

Open `http://127.0.0.1:5500`. The frontend calls the API at
`http://127.0.0.1:8000`. For another frontend origin, set the comma-separated
`FRONTEND_ORIGINS` environment variable before starting the API.

The Dataset Gallery page lists classes and their labeled images from the local
database. It also supports adding, renaming, and deleting classes, and uploading
images with an optional class assignment.

Uploads accept JPEG, PNG, and WebP image content up to 20 MB. The `conf`
threshold must be between `0.05` and `0.95`.

The Dataset Gallery uses a local SQLite database and image files. By default
they are stored under `data/` (ignored by Git). Override `DATA_DIRECTORY`, or
set `DATASET_DB_PATH` and `DATASET_STORAGE_DIR` independently.

The local Gallery is single-user because this project has no login or per-user
ownership system. Keep the API bound to localhost unless an authentication
layer is added. Batch Gallery uploads allow up to 50 images, 20 MB per image,
and 100 MB total.

To upload images directly into a class, send the images as repeated `files`
multipart fields and include that class's ID in a `classId` field:

```http
POST /api/dataset/images
Content-Type: multipart/form-data

files=<image-file>
files=<another-image-file>
classId=<class-id>
```

The returned images include the class in `labels` and have `status` set to
`labeled`. If the class does not exist, the API returns `404` and saves none of
the uploaded images. Omitting `classId` keeps the existing unlabeled upload
behavior.

## Vehicle inspection dashboard API

`GET /api/dashboard/summary?limit=20` returns counts and the newest completed
inspection records. `limit` is optional and must be between 1 and 100. The
response contract is:

```json
{
  "totalVehiclesSubmitted": 2,
  "pendingCount": 0,
  "processingCount": 0,
  "completedCount": 1,
  "failedCount": 0,
  "reviewOutcomeCounts": {
    "noObservations": 0,
    "observationsFound": 0,
    "needsMoreInformation": 0
  },
  "completedItems": [
    {
      "id": "inspection-id",
      "time": "2026-11-27T10:00:00+07:00",
      "source": "car.png",
      "vehicleCount": 2,
      "reviewOutcome": null
    }
  ]
}
```

Inspection statuses are `pending`, `processing`, `completed`, and `failed`.
Legacy `Ready` entries count as pending; records without evidence of a status
remain unknown. `totalVehiclesSubmitted` sums the recorded vehicle detections,
not the number of submitted image/history rows. Completed detections have a
null `reviewOutcome` until a reviewer records one; detections do not determine
the outcome.

Use `PATCH /api/history/{id}` to record a status or review result. Allowed
review outcomes are `no_observations`, `observations_found`, and
`needs_more_information`. Status changes follow `pending → processing →
completed` or `failed`; pending and processing inspections may also fail.
Review outcomes can only be recorded for completed inspections. For example:

```http
PATCH /api/history/inspection-id
Content-Type: application/json

{"reviewOutcome":"no_observations"}
```

`GET /api/history` keeps its existing fields and legacy `status` values, with
additive `id`, `inspectionStatus`, and `reviewOutcome` fields. The normalized
workflow state is exposed as `inspectionStatus` so existing consumers of
`status` retain their previous behavior.

## Detection result and feedback review

`POST /api/detect/upload` keeps its existing `carCount` and pixel-coordinate
`detections` fields, and adds a persistent `detectionId`, `image`, `reviewStatus`,
and normalized `objects`. Each object has a stable ID, model class ID/name,
optional matching Dataset `classId`, confidence, normalized bounding box, and
review status. The uploaded file and metadata are kept in
`detection_staging_images`, served from its `imageUrl`, and are not inserted
into `images` or listed in the Dataset before export.

### Live camera frames

Send each camera frame as multipart field `file` to
`POST /api/detect/frame?conf=0.5`. The endpoint uses the same RT-DETR model and
pixel-coordinate detections as the image upload route, and returns only:

```json
{
  "detections": [
    {
      "className": "car",
      "confidence": 0.92,
      "x1": 20,
      "y1": 30,
      "x2": 180,
      "y2": 150
    }
  ],
  "carCount": 1
}
```

An empty frame returns `{"detections":[],"carCount":0}`. Frames are not saved
and do not create detection results or history records. The request uses the
same image validation limits as `/api/detect/upload`: JPEG, PNG, or WebP up to
20 MB and 40 megapixels, and a `conf` threshold from `0.05` to `0.95`. Invalid
input returns a descriptive HTTP error; model inference failures return `500`.
CORS uses the same configured frontend origins as the rest of the API.

Read the complete result with `GET /api/detections/{detectionId}`. Submit
per-object decisions with `PUT /api/detections/{detectionId}/review`:

```json
{
  "objects": [
    {"id": "object-id", "status": "accepted"},
    {
      "id": "another-object-id",
      "status": "corrected",
      "classId": "dataset-class-id",
      "x": 0.1,
      "y": 0.2,
      "width": 0.3,
      "height": 0.4
    }
  ]
}
```

Discard a detection task with `DELETE /api/detections/{detectionId}`. It returns
`204 No Content` when deleted and `404` when no detection task exists. The task,
inspection history, detected objects, and review data are removed transactionally.
Annotations and image labels linked to an exported image are removed in the same
transaction, while its Dataset row and file remain. Discarding an unexported
task removes its staging metadata; the stored image file and Dataset classes remain.

The review request updates only the listed objects; omitted objects keep their
current state, and omitted fields on a listed object retain their current
values. Review statuses are `pending`, `accepted`, `rejected`, and
`corrected`. A changed class or box is recorded as `corrected`. Overall result
status remains `pending` while any object is pending, becomes `corrected` if a
completed review contains a correction, and otherwise becomes `approved`.
Updates are transactional and return `reviewedAt`; invalid status/boxes return
`422`, and unknown detection/object/class IDs return `404`. Bounding-box values
are normalized to the original image dimensions. Class IDs must reference
existing Dataset classes. If a model class name does not exactly match a
Dataset class name, provide `classId` when accepting/correcting that object
before export.

Export a fully reviewed result with
`POST /api/detections/{detectionId}/export-feedback`. Only accepted and
corrected objects become Dataset labels and annotations; rejected objects stay
in the detection review history. Export moves the staged image into `images`
with source `feedback` and applies its accepted/corrected labels and
annotations in one transaction. Repeating the export reuses the same image and
stable object/annotation IDs.
If all objects are rejected, export succeeds as a negative Dataset image with
no labels or annotations. Exporting while objects remain pending returns `409`.
Deleting an image linked
to detection history also deletes its inspection history, detection result, and
detection objects in the same transaction.

`POST /api/detections/{detectionId}/export-feedback` returns `409` with
`{"detail":"Cannot export feedback because the source image has been deleted"}`
when its source image has a legacy soft-delete marker. The Dataset delete
endpoint removes linked detection history, so a later export for that task
returns `404`.

`GET /api/history` now reads persistent inspection records and retains its
legacy fields. Detection-backed entries add `detectionId`, `reviewStatus`,
`imageId`, and `imageUrl`; use the detail endpoint for object-level review
information. No reviewer identity is recorded because the API has no user or
authentication model.

### Detection history and monitoring

`GET /api/history` retains the legacy `time`, `channel`, `source`, `cars`,
`confidences`, `status`, `inspectionStatus`, and `reviewOutcome` values. It now
also returns `total` and accepts `search`, `status`, `source`, `offset`, and
`limit` query parameters. Search matches the file/source name or channel
(including camera/stream names); `status` filters the separate review status
(`pending`, `approved`, or `corrected`); `source` filters `image`, `video`, or
`rtsp`. Pagination defaults to `offset=0&limit=300` (maximum limit 300), and
`total` is computed after applying the filters.

Detection-backed history rows add `detectionId`, `thumbnailUrl`, `fileName`,
`sourceType`, `createdAt`, `detectedClasses`, `avgConfidence`, and
`reviewStatus`. `imageDeleted` is true for legacy soft-deleted images, which
have a null `thumbnailUrl` and `imageUrl`; Dataset deletion removes associated
detection history from these results.
The legacy `source` field continues to contain its original
value (normally the uploaded filename); use `sourceType` for the normalized
media category. Thumbnail URLs use the existing Dataset image route and are
available to Web clients under the configured CORS policy. `detectedClasses`
and `avgConfidence` are calculated from the persisted detection objects;
confidence remains in the `0–1` range and is `null` when the result has no
objects.

`GET /api/detections/{detectionId}` remains the View Result endpoint. In
addition to its existing fields, it returns `createdAt`, `imageUrl`,
`modelName`, `modelVersion`, and a `detections` alias for `objects`. Each
detection includes both `status` and `reviewStatus`. `modelVersion` is `null`
because the current application has no model-version registry or per-result
version metadata.

`GET /api/monitoring/summary` reports all-time aggregates over persisted image
detection objects, including every review status. `totalDetectedObjects` is
the number of stored objects, and `avgConfidence` is the object-weighted mean
confidence (or `null` when no objects exist). This project has no RTSP camera
registry, stream ingestion endpoint, or FPS telemetry: `onlineCameras`,
`totalCameras`, and `avgFps` are `null`, with `cameraMetricsStatus` and
`fpsStatus` set to `unavailable`. `detectionMetricsStatus` is `no_data` until
an image detection exists, then `available`. The summary does not fabricate
camera counts or FPS.

SQLite startup migration version 4 adds `detection_results` and
`detection_objects`; migration version 5 adds nullable `images.deleted_at` for
image tombstones; migration version 7 adds `detection_staging_images` and
supports detection results that reference either a staged or exported image.
Existing detection results, objects, and review data remain in place during
migration.

There is no `frontend/` directory in this workspace, so the Dashboard UI must
call `GET /api/dashboard/summary` and render the response above. It should treat
`reviewOutcome: null` as unknown/not yet reviewed, not as a negative result.

## Local image annotations

The local API stores bounding-box annotations in SQLite. Coordinates are
normalized to the image dimensions, with the
top-left corner as `(x, y)`. Width and height must be greater than zero, and
the complete box must stay inside the image. Every annotation references an
existing dataset class.

`GET /api/dataset/images/{imageId}/annotations` returns:

```json
{
  "annotations": [
    {
      "id": "annotation-id",
      "classId": "class-id",
      "x": 0.1,
      "y": 0.2,
      "width": 0.3,
      "height": 0.4
    }
  ]
}
```

Replace the complete annotation set with
`PUT /api/dataset/images/{imageId}/annotations`:

```json
{
  "annotations": [
    {
      "classId": "class-id",
      "x": 0.1,
      "y": 0.2,
      "width": 0.3,
      "height": 0.4
    }
  ]
}
```

The API generates an `id` when one is omitted. A supplied `id` is preserved
and must be globally unique. A collision returns `409`. The response has the
same `{"annotations":[...]}` shape as GET. Send `{"annotations":[]}` to remove
all annotations from the image. Replacements are atomic; invalid boxes,
unknown images, and unknown classes return `422`, `404`, and `404`,
respectively, in the existing `{"detail":"..."}` error format. Annotations
are stored in the `annotations` SQLite table and are deleted automatically
when their class is deleted. Deleting an image removes it from the Dataset
without deleting its stored history.

Export the Dataset as a COCO detection archive with
`GET /api/dataset/export/coco`. To export only selected images, send
`POST /api/dataset/export/coco` with `{"imageIds":["image-id"]}`. The ZIP
contains images under `images/` and an `annotations.json` file with COCO image,
category, and bounding-box annotation records. Normalized top-left boxes are
converted to pixel `[x, y, width, height]` coordinates. Images with annotations
and explicitly exported negative feedback images are included; images that have
not been annotated are omitted. A selected image without annotations or
reviewed-negative feedback returns `422` rather than treating it as a negative.

To delete images from the local Gallery, the frontend can send:

```http
DELETE /api/dataset/images
Content-Type: application/json

{"imageIds":["image-id-1","image-id-2"]}
```

On success, the API returns `{"deleted":[...],"count":2}`. The frontend should
remove those cards or reload the Gallery after a successful response, and keep
them visible if the API returns an error. The endpoint permanently deletes the
selected `images` rows and any linked inspection history, detection results,
detection objects, labels, and annotations; local image files are retained.
The whole request is atomic: missing IDs return `404`, database errors return
`500` without partially deleting the batch. The endpoint is restricted to
loopback callers.

## Dataset classes

`GET /api/dataset/classes` returns classes with their persistent color and the
current number of bounding-box annotations:

```json
{
  "items": [
    {"id": "class-id", "name": "bumper_damage", "color": "#e54b43", "count": 145}
  ]
}
```

Create a class with `POST /api/dataset/classes` or rename/update it with
`PUT /api/dataset/classes/{classId}`. Both accept `{"name":"...","color":"#RRGGBB"}`;
`color` is optional for existing name-only callers. New classes default to
`#e54b43`, while name-only updates preserve the current color. Colors must be
six-digit hexadecimal values. Class names remain unique, and renaming preserves
the class ID so existing annotations continue to reference the same class.
The response includes `id`, `name`, `color`, and `count`.

The SQLite schema adds `classes.color` during startup migration; existing
classes receive the default color. Annotation counts are calculated from the
`annotations` table, so they reflect annotation replacements and deletions
without a separate counter to maintain.

To delete a class, send `DELETE /api/dataset/classes/{classId}`. The response
remains `{"deleted":"class-id"}`. Deleting a class transactionally removes its
annotations and image labels; affected Gallery images retain any other labels.

Run the API tests with:

```powershell
pip install -r requirements-test.txt
python -m unittest discover -s tests -p "test_*.py"
```

Desktop UI:

```powershell
python desktop_app.py
```

OpenCV console app:

```powershell
python main.py
python main.py --camera 1 --conf 0.5 --imgsz 416 --device cpu
```

Press `q` or `ESC` to quit.

## On-screen info

Person count, FPS, model status (with device), camera status, and per-box confidence.

## Camera disconnect

If the webcam is unplugged, the app shows "Camera disconnected" and retries every 2 seconds.

## Layout

- `detector/webcam.py` capture + reconnect
- `detector/rtdetr_detector.py` model load once, inference, person filter
- `detector/renderer.py` boxes + HUD
- `main.py` pipeline loop
