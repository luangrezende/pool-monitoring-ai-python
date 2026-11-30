from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Zone:
    """Pool polygon in normalized coordinates (0..1), so it survives a change of camera resolution."""

    points: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        if len(self.points) < 3:
            raise ValueError("zone needs at least 3 points")
        for x, y in self.points:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"zone point out of range 0..1: {(x, y)}")

    @classmethod
    def from_list(cls, points: list[list[float]]) -> Zone:
        return cls(tuple((float(x), float(y)) for x, y in points))

    @classmethod
    def load(cls, path: Path) -> Zone:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_list(data["zone"])

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"zone": [list(p) for p in self.points]}, indent=2), encoding="utf-8")

    def to_pixels(self, width: int, height: int) -> np.ndarray:
        return np.array([[round(x * width), round(y * height)] for x, y in self.points], dtype=np.int32)

    def contains(self, x: float, y: float, width: int, height: int) -> bool:
        return cv2.pointPolygonTest(self.to_pixels(width, height), (float(x), float(y)), False) >= 0


def anchor_point(box: tuple[float, float, float, float], lift: float) -> tuple[float, float]:
    """Point that decides whether a detection is in the pool.

    The bottom of the box is where the body meets the floor or the waterline. The box center would put a
    person standing on the deck behind the pool "inside" it, because perspective projects the torso over the
    water. `lift` moves the point up as a fraction of the box height to tolerate feet on the coping.
    """
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, y2 - (y2 - y1) * lift
