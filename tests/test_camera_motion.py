import cv2
import numpy as np
import pytest

from poolguard.camera_motion import median_shift


def write_video(path, offsets):
    rng = np.random.default_rng(7)
    scene = cv2.GaussianBlur(rng.integers(0, 255, (900, 1600, 3), dtype=np.uint8), (7, 7), 0)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 720))
    for dx in offsets:
        writer.write(np.ascontiguousarray(scene[90:810, dx : dx + 1280]))
    writer.release()


def test_static_camera_has_near_zero_median_shift(tmp_path):
    path = tmp_path / "static.mp4"
    write_video(path, [100] * 30)
    assert median_shift(path) < 1.0


def test_panning_camera_is_detected(tmp_path):
    path = tmp_path / "pan.mp4"
    write_video(path, list(range(0, 300, 10)))
    assert median_shift(path) == pytest.approx(150, rel=0.25)
