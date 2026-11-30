from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .monitor import Observation
from .zone import Zone, anchor_point

COCO_LABELS = {0: "person", 15: "cat", 16: "dog"}


@dataclass(frozen=True)
class DetectorSettings:
    model: str = "yolo26s.pt"
    device: str = "cpu"
    imgsz: int = 960
    confidence: float = 0.30
    anchor_lift: float = 0.05
    tracker: str = "bytetrack.yaml"


class Detector:
    def __init__(self, settings: DetectorSettings | None = None) -> None:
        from ultralytics import YOLO

        self.settings = settings or DetectorSettings()
        self._model = YOLO(self.settings.model)

    def reset(self) -> None:
        predictor = getattr(self._model, "predictor", None)
        if predictor is not None and getattr(predictor, "trackers", None):
            for tracker in predictor.trackers:
                tracker.reset()

    def detect(self, frame: np.ndarray, zone: Zone) -> list[Observation]:
        s = self.settings
        height, width = frame.shape[:2]
        results = self._model.track(
            frame,
            persist=True,
            tracker=s.tracker,
            classes=list(COCO_LABELS),
            conf=s.confidence,
            imgsz=s.imgsz,
            device=s.device,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        confidences = boxes.conf.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy)

        observations = []
        for box, cls, conf, track_id in zip(xyxy, classes, confidences, ids, strict=True):
            box_t = tuple(float(v) for v in box)
            ax, ay = anchor_point(box_t, s.anchor_lift)
            observations.append(
                Observation(
                    track_id=None if track_id is None else int(track_id),
                    label=COCO_LABELS[int(cls)],
                    confidence=float(conf),
                    box=box_t,
                    in_zone=zone.contains(ax, ay, width, height),
                )
            )
        return observations
