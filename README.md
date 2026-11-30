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

To send Gallery images to Roboflow, configure these environment variables
before starting the API:

```powershell
$env:ROBOFLOW_API_KEY = "your-server-side-api-key"
$env:ROBOFLOW_WORKSPACE = "your-workspace-slug"
$env:ROBOFLOW_PROJECT = "your-project-slug"
$env:ROBOFLOW_TIMEOUT_SECONDS = "20"
```

The API key is sent only from the backend using Roboflow's bearer-authenticated
image upload API ([Roboflow image upload docs](https://docs.roboflow.com/datasets/manage/manage-images)).
The Roboflow import endpoint accepts loopback clients only. The local Gallery
is single-user because this project has no login or per-user ownership system;
only IDs present in its local store can be selected. Keep the API bound to
localhost unless an authentication layer is added. Batch Gallery uploads allow
up to 50 images, 20 MB per image, and 100 MB total.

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

There is no `frontend/` directory in this workspace, so the Dashboard UI must
call `GET /api/dashboard/summary` and render the response above. It should treat
`reviewOutcome: null` as unknown/not yet reviewed, not as a negative result.

## Local image annotations

The local API stores bounding-box annotations in SQLite; these endpoints do not
call Roboflow. Coordinates are normalized to the image dimensions, with the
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
when their image or class is deleted.

To delete images from the local Gallery, the frontend can send:

```http
DELETE /api/dataset/images
Content-Type: application/json

{"imageIds":["image-id-1","image-id-2"]}
```

On success, the API returns `{"deleted":[...],"count":2}`. The frontend should
remove those cards or reload the Gallery after a successful response, and keep
them visible if the API returns an error. This deletes Gallery metadata, labels,
and local image files; it does not delete images from Roboflow. The endpoint is
restricted to loopback callers.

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
