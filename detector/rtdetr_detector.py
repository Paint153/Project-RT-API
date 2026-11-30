from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

CAR_CLASS_ID = 2


class ModelStatus(str, Enum):
    NOT_LOADED = "Not loaded"
    LOADED = "Loaded"
    ERROR = "Error"


@dataclass(frozen=True)
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    class_id: int = CAR_CLASS_ID
    class_name: str = "car"


class RTDETRDetector:

    def __init__(
        self,
        model_path: str | Path,
        conf_threshold: float = 0.4,
        imgsz: int = 480,
        device: str | None = None,
    ):
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.device = device

        self.status = ModelStatus.NOT_LOADED
        self.error = None

        self._model = None

    def load(self):

        try:

            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Model file not found: {self.model_path}"
                )

            import torch
            from ultralytics import RTDETR

            self.device = (
                "cuda:0"
                if torch.cuda.is_available()
                else "cpu"
            )

            self._model = RTDETR(
                str(self.model_path)
            )

            print(self._model.names)

            self.status = ModelStatus.LOADED

        except Exception as exc:

            self.status = ModelStatus.ERROR
            self.error = str(exc)

            raise

    def detect_cars(
        self,
        frame: np.ndarray,
        conf_threshold: float | None = None,
    ) -> list[Detection]:

        results = self._model.predict(
            frame,
            classes=[CAR_CLASS_ID],
            conf=self.conf_threshold if conf_threshold is None else conf_threshold,
            imgsz=self.imgsz,
            verbose=False,
        )

        return self._filter(
            results[0]
        )

    def _filter(self, result):

        detections = []

        boxes = result.boxes

        if boxes is None:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)

        for (
            (x1, y1, x2, y2),
            score,
            class_id,
        ) in zip(
            xyxy,
            conf,
            cls,
        ):

            if class_id == CAR_CLASS_ID:
                names = getattr(self._model, "names", None)
                if isinstance(names, dict):
                    class_name = names.get(class_id, names.get(str(class_id)))
                elif isinstance(names, (list, tuple)) and class_id < len(names):
                    class_name = names[class_id]
                else:
                    class_name = None
                if not isinstance(class_name, str) or not class_name:
                    class_name = "car"

                detections.append(
                    Detection(
                        int(x1),
                        int(y1),
                        int(x2),
                        int(y2),
                        float(score),
                        int(class_id),
                        class_name,
                    )
                )

        return detections