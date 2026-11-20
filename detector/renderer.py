"""Draws bounding boxes and status HUD."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .rtdetr_detector import Detection

GREEN = (0, 200, 0)
RED = (0, 0, 220)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

FONT = cv2.FONT_HERSHEY_SIMPLEX


class Renderer:

    def draw(
        self,
        frame: np.ndarray,
        detections: Sequence[Detection],
        fps: float,
        model_status: str,
        camera_status: str,
        device: str | None = None,
    ) -> np.ndarray:

        out = frame.copy()

        for d in detections:
            self._draw_box(out, d)

        return out

    @staticmethod
    def _draw_box(img: np.ndarray, d: Detection) -> None:

        cv2.rectangle(
            img,
            (d.x1, d.y1),
            (d.x2, d.y2),
            GREEN,
            2,
        )

        label = f"Car {d.confidence:.2f}"

        (tw, th), base = cv2.getTextSize(
            label,
            FONT,
            0.55,
            1,
        )

        top = max(d.y1 - th - base - 4, 0)

        cv2.rectangle(
            img,
            (d.x1, top),
            (d.x1 + tw + 6, top + th + base + 4),
            GREEN,
            -1,
        )

        cv2.putText(
            img,
            label,
            (d.x1 + 3, top + th + 2),
            FONT,
            0.55,
            BLACK,
            1,
            cv2.LINE_AA,
        )
