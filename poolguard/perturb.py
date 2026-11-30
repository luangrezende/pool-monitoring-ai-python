from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

Transform = Callable[[np.ndarray, float], np.ndarray]


def _rng(ts: float, salt: int) -> np.random.Generator:
    return np.random.default_rng((int(ts * 1000) * 31 + salt) & 0xFFFFFFFF)


def dusk(frame: np.ndarray, ts: float) -> np.ndarray:
    dark = (frame.astype(np.float32) / 255.0) ** 1.8 * 0.55
    noisy = dark * 255 + _rng(ts, 1).normal(0, 6, frame.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def night_ir(frame: np.ndarray, ts: float) -> np.ndarray:
    """Infrared night mode: grayscale, low contrast, sensor noise, bright center from the IR LEDs."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w]
    falloff = 1.0 - 0.55 * (((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2) * 2.2
    ir = (0.35 * gray + 60) * falloff + _rng(ts, 2).normal(0, 9, gray.shape)
    return cv2.cvtColor(np.clip(ir, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def noise(frame: np.ndarray, ts: float) -> np.ndarray:
    return np.clip(frame.astype(np.float32) + _rng(ts, 3).normal(0, 18, frame.shape), 0, 255).astype(np.uint8)


def blur(frame: np.ndarray, ts: float) -> np.ndarray:
    """Out of focus or dirty lens."""
    k = max(5, (frame.shape[1] // 120) | 1)
    return cv2.GaussianBlur(frame, (k, k), 0)


def jpeg(frame: np.ndarray, ts: float) -> np.ndarray:
    """Heavy compression of a congested Wi-Fi camera."""
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 12])
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if ok else frame


def rain(frame: np.ndarray, ts: float) -> np.ndarray:
    h, w = frame.shape[:2]
    rng = _rng(ts, 4)
    layer = np.zeros((h, w), np.uint8)
    for x, y, length in zip(
        rng.integers(0, w, 350), rng.integers(0, h, 350), rng.integers(8, 22, 350), strict=True
    ):
        cv2.line(layer, (int(x), int(y)), (int(x) - 3, int(y + length)), 200, 1)
    streaks = cv2.GaussianBlur(layer, (3, 3), 0).astype(np.float32)[..., None] / 255.0
    dimmed = frame.astype(np.float32) * 0.8
    return np.clip(dimmed * (1 - streaks * 0.6) + 220 * streaks * 0.6, 0, 255).astype(np.uint8)


def lowres(frame: np.ndarray, ts: float) -> np.ndarray:
    """Camera sub-stream: a quarter of the pixels, scaled back for display."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


PERTURBATIONS: dict[str, Transform] = {
    "dusk": dusk,
    "night_ir": night_ir,
    "noise": noise,
    "blur": blur,
    "jpeg": jpeg,
    "rain": rain,
    "lowres": lowres,
}

LABELS_PT = {
    "none": "original",
    "dusk": "entardecer",
    "night_ir": "noite IR",
    "noise": "ruído",
    "blur": "desfoque",
    "jpeg": "compressão",
    "rain": "chuva",
    "lowres": "baixa resolução",
    "lowfps": "3 fps",
}
