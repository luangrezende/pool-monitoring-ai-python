from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ANALYSIS_SIZE = (640, 360)


def shift_px(reference: np.ndarray, frame: np.ndarray) -> float:
    """Global translation between two frames, in pixels of a 720p frame."""

    def prepare(img: np.ndarray) -> np.ndarray:
        return np.float32(cv2.cvtColor(cv2.resize(img, ANALYSIS_SIZE), cv2.COLOR_BGR2GRAY))

    (dx, dy), _ = cv2.phaseCorrelate(prepare(reference), prepare(frame))
    return float(np.hypot(dx, dy)) * (720 / ANALYSIS_SIZE[1])


def median_shift(video: Path, samples: int = 12) -> float:
    """Median shift against the first frame. Moving water and people make single samples spike, so a static
    camera is told apart by the median, not the maximum."""
    cap = cv2.VideoCapture(str(video))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, reference = cap.read()
        if not ok or total < 2:
            raise OSError(f"cannot read {video}")
        shifts = []
        for index in np.linspace(1, total - 1, samples).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if ok:
                shifts.append(shift_px(reference, frame))
        return float(np.median(shifts))
    finally:
        cap.release()
