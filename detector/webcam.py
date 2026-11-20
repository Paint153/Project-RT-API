"""USB webcam capture running in a background thread.

The thread always keeps only the newest frame, so a slow detector never
makes the camera buffer back up (no stale frames, lower latency).
"""
from __future__ import annotations

import sys
import threading
import time
from enum import Enum

import cv2
import numpy as np


class CameraStatus(str, Enum):
    CONNECTED = "Connected"
    DISCONNECTED = "Disconnected"


class WebcamSource:
    def __init__(
        self,
        index: int = 0,
        width: int | None = None,
        height: int | None = None,
        retry_interval: float = 2.0,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.retry_interval = retry_interval
        self.status = CameraStatus.DISCONNECTED

        self._cap: cv2.VideoCapture | None = None
        self._last_attempt = 0.0

        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._seq = 0  # incremented on every new frame
        self._last_read_seq = 0

    # ---- lifecycle -------------------------------------------------------
    def open(self) -> bool:
        """Try to open the camera once. Returns True on success."""
        self._release_cap()
        self._last_attempt = time.monotonic()
        # CAP_DSHOW opens faster and is more reliable for USB cams on Windows.
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.index, backend)
        if not cap.isOpened():
            cap.release()
            self.status = CameraStatus.DISCONNECTED
            return False
        if self.width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low
        self._cap = cap
        self.status = CameraStatus.CONNECTED
        return True

    def start(self) -> None:
        """Start the background capture thread (idempotent)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="webcam-capture", daemon=True)
        self._thread.start()

    def release(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._release_cap()
        self.status = CameraStatus.DISCONNECTED

    # ---- consumer API ----------------------------------------------------
    def read(self, timeout: float = 0.1) -> np.ndarray | None:
        """Return the newest frame not yet returned, or None.

        Waits up to `timeout` seconds for a new frame. None means either the
        camera is disconnected or no new frame arrived in time; check `status`.
        """
        with self._cond:
            self._cond.wait_for(
                lambda: self._seq != self._last_read_seq or self._stop.is_set(),
                timeout=timeout,
            )
            if self._seq == self._last_read_seq or self._frame is None:
                return None
            self._last_read_seq = self._seq
            return self._frame

    # ---- internals -------------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            if self._cap is None:
                if time.monotonic() - self._last_attempt >= self.retry_interval:
                    self.open()
                else:
                    time.sleep(0.05)
                continue

            ok, frame = self._cap.read()
            if ok and frame is not None:
                with self._cond:
                    self._frame = frame
                    self._seq += 1
                    self._cond.notify_all()
            else:
                # Camera lost: drop it and let the loop retry on an interval.
                self._release_cap()
                self.status = CameraStatus.DISCONNECTED
                self._last_attempt = time.monotonic()

    def _release_cap(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
