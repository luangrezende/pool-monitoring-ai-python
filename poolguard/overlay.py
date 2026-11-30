from __future__ import annotations

import cv2
import numpy as np

from .alarms import LABELS_PT
from .monitor import Observation, ZoneState
from .zone import Zone

RED = (40, 40, 230)
ORANGE = (0, 165, 255)
GREEN = (80, 200, 80)
CYAN = (230, 200, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw(
    frame: np.ndarray,
    zone: Zone,
    observations: list[Observation],
    state: ZoneState,
    occupied_for: float,
    fps: float | None = None,
) -> np.ndarray:
    out = frame.copy()
    height, width = out.shape[:2]
    scale = max(width, height) / 1280
    polygon = zone.to_pixels(width, height)
    zone_color = RED if state is ZoneState.ALARM else CYAN

    fill = out.copy()
    cv2.fillPoly(fill, [polygon], zone_color)
    cv2.addWeighted(fill, 0.15, out, 0.85, 0, out)
    cv2.polylines(out, [polygon], True, zone_color, max(1, round(2 * scale)))

    for o in observations:
        if not o.in_zone:
            color, thickness = GREEN, 1
        elif state is ZoneState.ALARM:
            color, thickness = RED, 3
        else:
            color, thickness = ORANGE, 2
        x1, y1, x2, y2 = (round(v) for v in o.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, max(1, round(thickness * scale)))
        track = "" if o.track_id is None else f" #{o.track_id}"
        tag = f"{LABELS_PT.get(o.label, o.label)}{track} {o.confidence:.2f}"
        _text(out, tag, (x1, max(12, y1 - 6)), color, 0.5 * scale)

    banner = {
        ZoneState.CLEAR: ("PISCINA LIVRE", GREEN),
        ZoneState.PENDING: (f"ZONA OCUPADA {occupied_for:.1f}s", ORANGE),
        ZoneState.ALARM: (f"ALARME: PISCINA OCUPADA {occupied_for:.0f}s", RED),
    }[state]
    _text(out, banner[0], (round(12 * scale), round(36 * scale)), banner[1], 0.9 * scale, box=True)
    if fps is not None:
        _text(
            out,
            f"{fps:4.1f} fps",
            (width - round(110 * scale), round(28 * scale)),
            (220, 220, 220),
            0.6 * scale,
        )
    return out


def _text(img: np.ndarray, text: str, org: tuple[int, int], color, size: float, box: bool = False) -> None:
    thickness = max(1, round(size * 2))
    if box:
        (w, h), baseline = cv2.getTextSize(text, FONT, size, thickness)
        x, y = org
        cv2.rectangle(img, (x - 6, y - h - 8), (x + w + 6, y + baseline + 4), (0, 0, 0), -1)
    cv2.putText(img, text, org, FONT, size, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, size, color, thickness, cv2.LINE_AA)
