from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    ts: float


class FileSource:
    """Video file read frame by frame; `ts` is media time, so runs are reproducible."""

    def __init__(self, path: Path, start_s: float = 0.0, end_s: float | None = None) -> None:
        if not path.exists():
            raise FileNotFoundError(path)
        self.path = path
        self.start_s = start_s
        self.end_s = end_s

    def frames(self) -> Iterator[Frame]:
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise OSError(f"cannot open video {self.path}")
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            if self.start_s > 0:
                cap.set(cv2.CAP_PROP_POS_MSEC, self.start_s * 1000)
            index = round(self.start_s * fps)
            while True:
                ok, image = cap.read()
                if not ok:
                    return
                ts = index / fps - self.start_s
                if self.end_s is not None and ts + self.start_s > self.end_s:
                    return
                yield Frame(image, ts)
                index += 1
        finally:
            cap.release()


class StreamSource:
    """Live camera (RTSP/HTTP/UDP URL or device index).

    A reader thread keeps only the newest frame: when inference is slower than the camera, the monitor must
    look at "now", never at a backlog that grows by the second.
    """

    def __init__(
        self, url: str, reconnect_s: float = 2.0, stale_s: float = 5.0, t0: float | None = None
    ) -> None:
        self.url = url
        self.t0 = t0
        self.timeout_ms = 5000
        self.reconnect_s = reconnect_s
        self.stale_s = stale_s
        self._latest: tuple[np.ndarray, float] | None = None
        self._seq = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.connected = False

    def _open(self) -> cv2.VideoCapture:
        if self.url.isdigit():
            return cv2.VideoCapture(int(self.url))
        timeouts = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
            self.timeout_ms,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC,
            self.timeout_ms,
        ]
        return cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, timeouts)

    def _reader(self) -> None:
        while not self._stop.is_set():
            cap = self._open()
            if not cap.isOpened():
                self.connected = False
                self._stop.wait(self.reconnect_s)
                continue
            self.connected = True
            while not self._stop.is_set():
                ok, image = cap.read()
                if not ok:
                    break
                with self._lock:
                    self._latest = (image, time.monotonic())
                    self._seq += 1
            cap.release()
            self.connected = False
            self._stop.wait(self.reconnect_s)

    def frames(self) -> Iterator[Frame]:
        self._thread = threading.Thread(target=self._reader, name="camera-reader", daemon=True)
        self._thread.start()
        t0 = self.t0 if self.t0 is not None else time.monotonic()
        last_seq = 0
        try:
            while not self._stop.is_set():
                with self._lock:
                    latest, seq = self._latest, self._seq
                if latest is None or seq == last_seq:
                    time.sleep(0.005)
                    continue
                last_seq = seq
                image, captured = latest
                if time.monotonic() - captured > self.stale_s:
                    continue
                yield Frame(image, captured - t0)
        finally:
            self.close()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
