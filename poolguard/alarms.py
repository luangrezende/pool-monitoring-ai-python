from __future__ import annotations

import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .monitor import Event, EventKind

LABELS_PT = {"person": "pessoa", "dog": "cachorro", "cat": "gato"}


def describe(event: Event) -> str:
    label = LABELS_PT.get(event.label or "", event.label or "?")
    match event.kind:
        case EventKind.ALARM_ON:
            who = ", ".join(LABELS_PT.get(o, o) for o in event.occupants) or label
            return f"ALARME: piscina ocupada ({who})"
        case EventKind.ALARM_OFF:
            return "alarme encerrado: piscina livre"
        case EventKind.ENTERED:
            return f"{label} #{event.track_id} entrou na piscina"
        case EventKind.LEFT:
            return f"{label} #{event.track_id} saiu da piscina"


class Sink(Protocol):
    def handle(self, event: Event, frame: np.ndarray) -> None: ...

    def close(self) -> None: ...


class ConsoleSink:
    def handle(self, event: Event, frame: np.ndarray) -> None:
        print(f"[{event.ts:7.2f}s] {describe(event)}", flush=True)

    def close(self) -> None:
        pass


class JsonlSink:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8")

    def handle(self, event: Event, frame: np.ndarray) -> None:
        record = {
            "at": datetime.now().isoformat(timespec="milliseconds"),
            "ts": round(event.ts, 3),
            "kind": event.kind.value,
            "label": event.label,
            "track_id": event.track_id,
            "occupants": list(event.occupants),
            "text": describe(event),
        }
        self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


class SnapshotSink:
    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory

    def handle(self, event: Event, frame: np.ndarray) -> None:
        if event.kind not in (EventKind.ALARM_ON, EventKind.ENTERED):
            return
        suffix = f"-{event.track_id}" if event.track_id is not None else ""
        cv2.imwrite(str(self.directory / f"{event.ts:08.2f}s-{event.kind.value}{suffix}.jpg"), frame)

    def close(self) -> None:
        pass


class SoundAlarm:
    """Siren stand-in: beeps on this PC while the alarm is on."""

    def __init__(self) -> None:
        self._active = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="sound-alarm", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            if not self._active.wait(0.2):
                continue
            if sys.platform == "win32":
                import winsound

                winsound.Beep(1800, 250)
                winsound.Beep(1200, 250)
            else:
                print("\a", end="", flush=True)
                time.sleep(0.5)

    def handle(self, event: Event, frame: np.ndarray) -> None:
        if event.kind is EventKind.ALARM_ON:
            self._active.set()
        elif event.kind is EventKind.ALARM_OFF:
            self._active.clear()

    def close(self) -> None:
        self._active.clear()
        self._stop.set()
        self._thread.join(timeout=2)
