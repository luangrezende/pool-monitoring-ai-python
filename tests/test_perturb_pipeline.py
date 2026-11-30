import numpy as np
import pytest

from poolguard.monitor import MonitorSettings, Observation, PoolMonitor
from poolguard.perturb import LABELS_PT, PERTURBATIONS
from poolguard.pipeline import run
from poolguard.sources import Frame
from poolguard.zone import Zone

FRAME = np.random.default_rng(1).integers(0, 255, (180, 320, 3), dtype=np.uint8)


@pytest.mark.parametrize("name", sorted(PERTURBATIONS))
def test_perturbation_keeps_shape_changes_pixels_and_is_deterministic(name):
    transform = PERTURBATIONS[name]
    out = transform(FRAME.copy(), 1.25)
    assert out.shape == FRAME.shape
    assert out.dtype == np.uint8
    assert np.abs(out.astype(int) - FRAME.astype(int)).mean() > 1
    assert np.array_equal(out, transform(FRAME.copy(), 1.25))


def test_every_condition_has_a_report_label():
    assert set(PERTURBATIONS) | {"none", "lowfps"} <= set(LABELS_PT)


class InPoolDetector:
    def detect(self, image, zone):
        return [Observation(1, "person", 0.9, (10, 10, 20, 40), True)]


def test_recording_keeps_real_time_and_analysis_keeps_the_requested_rate(tmp_path):
    import cv2

    frames = [Frame(FRAME, i / 24) for i in range(24 * 3)]
    out = tmp_path / "rec.mp4"
    stats = run(
        frames,
        Zone.from_list([[0, 0], [1, 0], [1, 1], [0, 1]]),
        InPoolDetector(),
        PoolMonitor(),
        [],
        record=out,
        record_fps=12,
        min_interval_s=1 / 12,
    )
    assert stats.frames == 36
    cap = cv2.VideoCapture(str(out))
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS) == pytest.approx(3.0, abs=0.1)
    cap.release()


def test_slow_analysis_is_recorded_at_real_speed(tmp_path):
    import cv2

    frames = [Frame(FRAME, i / 25) for i in range(25 * 4)]
    out = tmp_path / "rec.mp4"
    run(
        frames,
        Zone.from_list([[0, 0], [1, 0], [1, 1], [0, 1]]),
        InPoolDetector(),
        PoolMonitor(),
        [],
        record=out,
        record_fps=8,
        min_interval_s=1 / 8,
    )
    cap = cv2.VideoCapture(str(out))
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS) == pytest.approx(4.0, abs=0.2)
    cap.release()


def test_live_clock_records_how_old_each_decided_frame_was():
    frames = [Frame(FRAME, ts) for ts in (0.0, 0.5, 1.0, 1.5, 2.0)]
    stats = run(
        frames,
        Zone.from_list([[0, 0], [1, 0], [1, 1], [0, 1]]),
        InPoolDetector(),
        PoolMonitor(MonitorSettings(dwell_s=1.5)),
        [],
        clock=iter([0.1, 0.6, 1.2, 1.6, 2.3]).__next__,
    )
    assert stats.lag_ms == pytest.approx([100, 100, 200, 100, 300])
    assert stats.last_ts == 2.0
    assert [e.kind.value for e in stats.events] == ["entered", "alarm_on"]
