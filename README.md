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

To delete a class, send `DELETE /api/dataset/classes/{classId}`. The response is
`{"deleted":"class-id"}`. Deleting a class also removes its labels from Gallery
images; other labels on those images are retained.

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
