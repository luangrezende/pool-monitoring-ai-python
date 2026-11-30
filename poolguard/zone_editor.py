from __future__ import annotations

import cv2
import numpy as np

from .zone import Zone

WINDOW = "PoolGuard - contorno da piscina"
HELP = "clique: ponto | arrastar: mover | direito: apagar | C: limpar | Enter: salvar | Esc: cancelar"


def edit(frame: np.ndarray, initial: Zone | None = None) -> Zone | None:
    height, width = frame.shape[:2]
    points: list[list[int]] = initial.to_pixels(width, height).tolist() if initial else []
    dragging: int | None = None
    pick_radius = max(10, width // 100)

    def nearest(x: int, y: int) -> int | None:
        best = None
        for i, (px, py) in enumerate(points):
            if (px - x) ** 2 + (py - y) ** 2 <= pick_radius**2:
                best = i
        return best

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        nonlocal dragging
        if event == cv2.EVENT_LBUTTONDOWN:
            dragging = nearest(x, y)
            if dragging is None:
                points.append([x, y])
        elif event == cv2.EVENT_MOUSEMOVE and dragging is not None:
            points[dragging] = [min(max(x, 0), width - 1), min(max(y, 0), height - 1)]
        elif event == cv2.EVENT_LBUTTONUP:
            dragging = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            hit = nearest(x, y)
            if hit is not None:
                points.pop(hit)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            view = frame.copy()
            if len(points) >= 3:
                polygon = np.array(points, dtype=np.int32)
                fill = view.copy()
                cv2.fillPoly(fill, [polygon], (230, 200, 0))
                cv2.addWeighted(fill, 0.25, view, 0.75, 0, view)
                cv2.polylines(view, [polygon], True, (230, 200, 0), 2)
            for px, py in points:
                cv2.circle(view, (px, py), pick_radius // 2, (40, 40, 230), -1)
            cv2.putText(view, HELP, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(view, HELP, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(20) & 0xFF
            if key == 13 and len(points) >= 3:
                return Zone(tuple((round(x / width, 4), round(y / height, 4)) for x, y in points))
            if key == 27:
                return None
            if key in (ord("c"), ord("C")):
                points.clear()
    finally:
        cv2.destroyWindow(WINDOW)
