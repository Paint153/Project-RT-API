"""Real-time person detection with RT-DETR on a USB webcam."""
from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2

from detector import CameraStatus, RTDETRDetector, Renderer, WebcamSource

WINDOW = "RT-DETR Person Detection (q / ESC to quit)"
DEFAULT_MODEL = Path(__file__).parent / "models" / "rtdetr_model.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="path to RT-DETR .pt file")
    p.add_argument("--camera", type=int, default=0, help="webcam index")
    p.add_argument("--conf", type=float, default=0.4, help="confidence threshold")
    p.add_argument("--imgsz", type=int, default=480, help="inference image size (multiple of 32, e.g. 416/480/640)")
    p.add_argument("--device", default=None, help="cpu, cuda:0, ... (auto if omitted)")
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()

    detector = RTDETRDetector(args.model, args.conf, args.imgsz, args.device)
    try:
        print(f"Loading model: {args.model}")
        detector.load()  # once, at startup
    except Exception as exc:
        print(f"[ERROR] Could not load model: {exc}", file=sys.stderr)
        return 1
    print(f"Model loaded on {detector.device}")

    camera = WebcamSource(args.camera, args.width, args.height)
    if not camera.open():
        print(f"[WARN] Camera {args.camera} not available; will keep retrying.")
    camera.start()  # background capture thread (also handles reconnects)

    renderer = Renderer()
    frame_times: deque[float] = deque(maxlen=30)
    last_size = (args.width or 640, args.height or 480)

    try:
        while True:
            frame = camera.read(timeout=0.1)

            if frame is None:
                if camera.status == CameraStatus.CONNECTED:
                    # Connected but no new frame yet; keep the UI responsive.
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                    continue
                frame_times.clear()
                display = renderer.draw_no_signal(
                    last_size, 0.0, detector.status.value, camera.status.value, detector.device
                )
            else:
                frame_times.append(time.perf_counter())
                fps = 0.0
                if len(frame_times) > 1:
                    fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
                last_size = (frame.shape[1], frame.shape[0])
                persons = detector.detect_persons(frame)
                display = renderer.draw(
                    frame, persons, fps, detector.status.value, camera.status.value, detector.device
                )

            cv2.imshow(WINDOW, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
