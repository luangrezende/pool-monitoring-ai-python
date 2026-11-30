from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from . import overlay
from .alarms import Sink
from .detector import Detector
from .monitor import Event, PoolMonitor
from .sources import Frame
from .zone import Zone


@dataclass
class RunStats:
    frames: int = 0
    last_ts: float = 0.0
    events: list[Event] = field(default_factory=list)
    inference_ms: list[float] = field(default_factory=list)
    lag_ms: list[float] = field(default_factory=list)

    @property
    def inference_p50_ms(self) -> float:
        values = sorted(self.inference_ms)
        return values[len(values) // 2] if values else 0.0


def run(
    frames: Iterable[Frame],
    zone: Zone,
    detector: Detector,
    monitor: PoolMonitor,
    sinks: Sequence[Sink],
    *,
    display: str | None = None,
    record: Path | None = None,
    record_fps: float = 8.0,
    min_interval_s: float = 0.0,
    max_wall_s: float | None = None,
    clock: Callable[[], float] | None = None,
) -> RunStats:
    """`min_interval_s` drops frames closer than that in media time: the analysis rate when reading a file.

    `clock` returns the current media time of a live source; each decision then records its frame's age.
    """
    stats = RunStats()
    deadline = None if max_wall_s is None else time.monotonic() + max_wall_s
    writer: cv2.VideoWriter | None = None
    first_ts = 0.0
    written = 0
    last_ts: float | None = None
    fps_window: list[float] = []
    try:
        for frame in frames:
            if deadline is not None and time.monotonic() > deadline:
                break
            if last_ts is not None and frame.ts - last_ts < min_interval_s - 1e-6:
                continue
            last_ts = frame.ts

            started = time.perf_counter()
            observations = detector.detect(frame.image, zone)
            stats.inference_ms.append((time.perf_counter() - started) * 1000)
            events = monitor.update(frame.ts, observations)
            if clock is not None:
                stats.lag_ms.append((clock() - frame.ts) * 1000)
            stats.frames += 1
            stats.last_ts = frame.ts

            now = time.perf_counter()
            fps_window = [t for t in fps_window if now - t < 2.0] + [now]
            fps = len(fps_window) / 2.0 if display else None
            annotated = overlay.draw(
                frame.image, zone, observations, monitor.state, monitor.occupied_for(frame.ts), fps
            )

            for event in events:
                stats.events.append(event)
                for sink in sinks:
                    sink.handle(event, annotated)

            if record is not None:
                if writer is None:
                    record.parent.mkdir(parents=True, exist_ok=True)
                    h, w = annotated.shape[:2]
                    writer = cv2.VideoWriter(str(record), cv2.VideoWriter_fourcc(*"mp4v"), record_fps, (w, h))
                    first_ts = frame.ts
                # Repeat frames up to their media time so a slower analysis still plays in real time.
                due = int((frame.ts - first_ts) * record_fps + 1e-6) + 1
                while written < due:
                    writer.write(annotated)
                    written += 1

            if display:
                cv2.imshow(display, annotated)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
        for sink in sinks:
            sink.close()
    return stats
