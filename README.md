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

FastAPI web portal:

```powershell
python -m uvicorn web_app:app --reload
```

Open `http://127.0.0.1:8000` for the web UI. Swagger API is at `http://127.0.0.1:8000/docs`.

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
