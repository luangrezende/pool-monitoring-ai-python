import shutil

import cv2
import numpy as np
import pytest

from poolguard import synth

BOARD = synth.Storyboard(
    id="t",
    camera="fixed camera.",
    base_prompt="empty pool",
    negative_prompt="pan",
    segments=(
        synth.Segment("01-a", "nothing", "no_alarm", 2),
        synth.Segment("02-b", "someone enters", "alarm", 2),
        synth.Segment("03-c", "leaves", "observe", 2),
    ),
)


def solid_png(value: int) -> bytes:
    return cv2.imencode(".png", np.full((72, 128, 3), value, np.uint8))[1].tobytes()


class FakeBackend:
    def __init__(self, tmp_path, cost=100):
        self.tmp_path, self.cost, self.used = tmp_path, cost, 0
        self.starts: list[int] = []
        self.calls: list[str] = []

    def credits_used(self):
        return self.used

    def image(self, prompt, model):
        self.calls.append("image")
        self.used += 10
        return solid_png(10)

    def clip(self, board, segment, start_png):
        self.calls.append(segment.id)
        if start_png:
            start = cv2.imdecode(np.frombuffer(start_png, np.uint8), cv2.IMREAD_COLOR)
            self.starts.append(int(start.mean()))
        last_value = 60 * len(self.calls)
        path = self.tmp_path / f"fake-{segment.id}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (128, 72))
        for _ in range(segment.duration_s * 10):
            writer.write(np.full((72, 128, 3), last_value, np.uint8))
        writer.release()
        self.used += self.cost
        return path.read_bytes()


def quiet(*_):
    pass


def test_each_clip_starts_from_the_previous_clip_last_frame(tmp_path):
    backend = FakeBackend(tmp_path)
    synth.generate(BOARD, tmp_path / "w", backend, budget_credits=10_000, log=quiet)
    assert backend.calls == ["image", "01-a", "02-b", "03-c"]
    assert backend.starts[0] == pytest.approx(10, abs=3)
    assert backend.starts[1] == pytest.approx(120, abs=6)
    assert backend.starts[2] == pytest.approx(180, abs=6)


def test_ledger_records_measured_credits_per_item(tmp_path):
    ledger = synth.generate(BOARD, tmp_path / "w", FakeBackend(tmp_path), 10_000, log=quiet)
    assert [e["credits"] for e in ledger.entries] == [10, 100, 100, 100]
    assert ledger.spent == 310


def test_rerun_never_pays_twice_for_existing_files(tmp_path):
    workdir = tmp_path / "w"
    synth.generate(BOARD, workdir, FakeBackend(tmp_path), 10_000, log=quiet)
    again = FakeBackend(tmp_path)
    synth.generate(BOARD, workdir, again, 10_000, log=quiet)
    assert again.calls == []
    assert synth.plan(BOARD, workdir) == []


def test_budget_stops_before_a_clip_that_would_exceed_it(tmp_path):
    backend = FakeBackend(tmp_path)
    with pytest.raises(RuntimeError, match="teto de 150"):
        synth.generate(BOARD, tmp_path / "w", backend, budget_credits=150, log=quiet)
    assert backend.calls == ["image", "01-a"]
    assert synth.plan(BOARD, tmp_path / "w") == ["02-b.mp4 (2s)", "03-c.mp4 (2s)"]


def test_max_items_makes_a_pilot_round(tmp_path):
    backend = FakeBackend(tmp_path)
    synth.generate(BOARD, tmp_path / "w", backend, 10_000, max_items=2, log=quiet)
    assert backend.calls == ["image", "01-a"]


def textured_clip(path, dx, frames=20):
    rng = np.random.default_rng(3)
    scene = cv2.GaussianBlur(rng.integers(0, 255, (400, 760, 3), dtype=np.uint8), (5, 5), 0)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
    for _ in range(frames):
        writer.write(np.ascontiguousarray(scene[20:380, 30 + dx : 670 + dx]))
    writer.release()


def frame_at(video, seconds):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    ok, frame = cap.read()
    cap.release()
    assert ok
    return frame


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_assemble_registers_drifted_clips_and_returns_ground_truth(tmp_path):
    workdir = tmp_path / "w"
    workdir.mkdir()
    for segment, dx in zip(BOARD.segments, (0, 12, 25), strict=True):
        textured_clip(workdir / f"{segment.id}.mp4", dx)
    out = tmp_path / "out.mp4"
    timeline = synth.assemble(BOARD, workdir, out)

    assert [s["expect"] for s in timeline] == ["no_alarm", "alarm", "observe"]
    assert [s["aligned_px"] for s in timeline] == pytest.approx([0, 12, 25], abs=1.5)
    assert timeline[-1]["end"] == pytest.approx(6.0, abs=0.2)
    first, last = frame_at(out, 0.5), frame_at(out, 4.5)
    assert first.shape == (360, 640, 3)
    assert np.abs(first.astype(int) - last.astype(int)).mean() < 12


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_assemble_crops_instead_of_smearing_the_uncovered_border(tmp_path):
    workdir = tmp_path / "w"
    workdir.mkdir()
    for segment, dx in zip(BOARD.segments, (0, 0, 40), strict=True):
        textured_clip(workdir / f"{segment.id}.mp4", dx)
    out = tmp_path / "out.mp4"
    synth.assemble(BOARD, workdir, out)
    gray = cv2.cvtColor(frame_at(out, 4.5), cv2.COLOR_BGR2GRAY).astype(float)
    right_edge = gray[:, -24:]
    assert right_edge.std(axis=1).mean() > 8


def test_common_crop_keeps_aspect_and_excludes_uncovered_area():
    shifted = np.float32([[1, 0, -40], [0, 1, 10]])
    left, top, width, height = synth.common_crop([np.float32([[1, 0, 0], [0, 1, 0]]), shifted], (640, 360))
    assert left >= 0 and top >= 10
    assert left + width <= 600
    assert width / height == pytest.approx(640 / 360, rel=0.01)


def test_unchained_board_starts_every_clip_from_the_base_image(tmp_path):
    board = synth.Storyboard(**{**BOARD.__dict__, "chain": False})
    backend = FakeBackend(tmp_path)
    synth.generate(board, tmp_path / "w", backend, 10_000, log=quiet)
    assert backend.starts == pytest.approx([10, 10, 10], abs=3)


def test_alignment_refuses_unrelated_frames():
    flat = np.full((360, 640, 3), 128, np.uint8)
    with pytest.raises(RuntimeError, match="alinhar"):
        synth.alignment(flat, flat)


def test_real_backend_requires_key(monkeypatch):
    pytest.importorskip("elevenlabs")
    monkeypatch.delenv(synth.KEY_ENV, raising=False)
    with pytest.raises(RuntimeError, match=synth.KEY_ENV):
        synth.ElevenLabsBackend()


def test_manual_steps_walk_the_storyboard_and_extract_start_frames(tmp_path):
    workdir = tmp_path / "w"
    step = synth.next_manual_step(BOARD, workdir)
    assert step.item == "base.png"
    assert step.start_frame is None

    image = tmp_path / "downloaded.jpg"
    cv2.imwrite(str(image), np.full((72, 128, 3), 40, np.uint8))
    synth.import_file(image, step)
    step = synth.next_manual_step(BOARD, workdir)
    assert step.item == "01-a.mp4"
    assert step.prompt.startswith("fixed camera.")
    assert cv2.imread(str(step.start_frame)).mean() == pytest.approx(40, abs=3)

    video = tmp_path / "downloaded.mp4"
    video.write_bytes(FakeBackend(tmp_path).clip(BOARD, BOARD.segments[0], b""))
    synth.import_file(video, step)
    step = synth.next_manual_step(BOARD, workdir)
    assert step.item == "02-b.mp4"
    assert cv2.imread(str(step.start_frame)).mean() == pytest.approx(60, abs=6)


def test_import_rejects_unreadable_video(tmp_path):
    workdir = tmp_path / "w"
    workdir.mkdir()
    cv2.imwrite(str(workdir / "base.png"), np.zeros((8, 8, 3), np.uint8))
    step = synth.next_manual_step(BOARD, workdir)
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video")
    with pytest.raises(RuntimeError, match="não consegui ler"):
        synth.import_file(junk, step)
