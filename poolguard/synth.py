from __future__ import annotations

import base64
import functools
import json
import shutil
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .stock import api_key

KEY_ENV = "ELEVENLABS_API_KEY"


@dataclass(frozen=True)
class Segment:
    id: str
    prompt: str
    expect: str
    duration_s: int = 8


@dataclass(frozen=True)
class Storyboard:
    id: str
    camera: str
    base_prompt: str
    negative_prompt: str
    segments: tuple[Segment, ...]
    seed: int = 7
    chain: bool = True
    video_model: str = "veo-3.1-fast-generate-001"
    image_model: str = "gemini-3-pro-image"

    @classmethod
    def load(cls, path: Path) -> Storyboard:
        data = json.loads(path.read_text(encoding="utf-8"))
        segments = tuple(Segment(**s) for s in data.pop("segments"))
        return cls(segments=segments, **data)

    @property
    def total_s(self) -> int:
        return sum(s.duration_s for s in self.segments)


class Backend(Protocol):
    def image(self, prompt: str, model: str) -> bytes: ...

    def clip(self, board: Storyboard, segment: Segment, start_png: bytes) -> bytes: ...

    def credits_used(self) -> int | None: ...


class ElevenLabsBackend:
    """Image & Video flows of the ElevenLabs API. Generations that fail are not charged by the service."""

    POLL_S = 10.0

    def __init__(self) -> None:
        from elevenlabs import ElevenLabs

        self._client = ElevenLabs(api_key=api_key(KEY_ENV, "elevenlabs.io/app/settings/api-keys"))

    def credits_used(self) -> int | None:
        try:
            return int(self._client.user.subscription.get().character_count)
        except Exception:  # noqa: BLE001 - spend tracking must never abort a paid run
            return None

    def _call(self, create, request):
        from elevenlabs.core.api_error import ApiError

        try:
            return create(request=request)
        except ApiError as error:
            detail = error.body.get("detail", {}) if isinstance(error.body, dict) else {}
            message = detail.get("message") if isinstance(detail, dict) else None
            raise RuntimeError(f"ElevenLabs {error.status_code}: {message or error.body}") from None

    def _finish(self, result) -> bytes:
        if result.status != "completed":
            raise RuntimeError(
                f"geração falhou: {result.failure_reason} {result.error_message or ''}".strip()
            )
        request = urllib.request.Request(result.content_url, headers={"User-Agent": "poolguard/0.2"})
        with urllib.request.urlopen(request, timeout=300) as response:
            return response.read()

    def image(self, prompt: str, model: str) -> bytes:
        from elevenlabs import ImageGenerationRequest_Gemini3ProImage

        request = ImageGenerationRequest_Gemini3ProImage(prompt=prompt, aspect_ratio="16:9", resolution="2K")
        return self._finish(self._call(self._client.flows.image.create_and_wait, request))

    def clip(self, board: Storyboard, segment: Segment, start_png: bytes) -> bytes:
        import elevenlabs
        from elevenlabs.types.image_reference import ImageReference_InlineBase64

        request_cls = {
            "veo-3.1-fast-generate-001": elevenlabs.VideoGenerationRequest_Veo31FastGenerate001,
            "veo-3.1-generate-001": elevenlabs.VideoGenerationRequest_Veo31Generate001,
        }[board.video_model]
        request = request_cls(
            prompt=f"{board.camera} {segment.prompt}",
            negative_prompt=board.negative_prompt,
            seed=board.seed,
            duration_secs=segment.duration_s,
            aspect_ratio="16:9",
            resolution="720p",
            generate_audio=False,
            start_frame=ImageReference_InlineBase64(
                content_base_64=base64.b64encode(start_png).decode(), mime_type="image/png"
            ),
        )
        create = functools.partial(
            self._client.flows.video.create_and_wait,
            min_poll_interval_in_seconds=self.POLL_S,
            wait_timeout_in_seconds=900,
        )
        return self._finish(self._call(create, request))


def last_frame_png(video: Path) -> bytes:
    cap = cv2.VideoCapture(str(video))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(total - 1, 0))
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(total - 3, 0))
            ok, frame = cap.read()
        if not ok:
            raise OSError(f"cannot read last frame of {video}")
        return cv2.imencode(".png", frame)[1].tobytes()
    finally:
        cap.release()


class Ledger:
    """Append-only spend log next to the generated files, so a rerun knows what was already paid for."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.entries: list[dict] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    @property
    def spent(self) -> int:
        return sum(e.get("credits") or 0 for e in self.entries)

    def add(self, item: str, credits: int | None, seconds: float) -> None:
        self.entries.append({"item": item, "credits": credits, "seconds": round(seconds, 1)})
        self.path.write_text(json.dumps(self.entries, indent=2), encoding="utf-8")


def plan(board: Storyboard, workdir: Path) -> list[str]:
    todo = [] if (workdir / "base.png").exists() else ["base.png (imagem)"]
    todo += [
        f"{s.id}.mp4 ({s.duration_s}s)" for s in board.segments if not (workdir / f"{s.id}.mp4").exists()
    ]
    return todo


class _RoundLimit(Exception):
    pass


def generate(
    board: Storyboard,
    workdir: Path,
    backend: Backend,
    budget_credits: int,
    max_items: int | None = None,
    log=print,
) -> Ledger:
    workdir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(workdir / "ledger.json")
    done = 0

    def charge(item: str, produce) -> bytes:
        nonlocal done
        known = [e["credits"] for e in ledger.entries if e.get("credits") and e["item"].endswith(".mp4")]
        expected = max(known) if known and item.endswith(".mp4") else 0
        if ledger.spent + expected > budget_credits or ledger.spent >= budget_credits:
            raise RuntimeError(
                f"teto de {budget_credits} créditos: gastos {ledger.spent}, "
                f"próximo item deve custar ~{expected}"
            )
        if max_items is not None and done >= max_items:
            raise _RoundLimit
        before, started = backend.credits_used(), time.monotonic()
        log(f"gerando {item}...")
        data = produce()
        after = backend.credits_used()
        credits = after - before if before is not None and after is not None else None
        ledger.add(item, credits, time.monotonic() - started)
        done += 1
        log(f"  ok {item}: {credits if credits is not None else '?'} créditos (total {ledger.spent})")
        return data

    try:
        base = workdir / "base.png"
        if not base.exists():
            base.write_bytes(charge("base.png", lambda: backend.image(board.base_prompt, board.image_model)))
        start = base.read_bytes()
        for segment in board.segments:
            target = workdir / f"{segment.id}.mp4"
            if not target.exists():
                partial = target.with_suffix(".part")
                partial.write_bytes(charge(target.name, lambda s=segment, f=start: backend.clip(board, s, f)))
                partial.replace(target)
            if board.chain:
                start = last_frame_png(target)
    except _RoundLimit:
        log("limite de itens desta rodada atingido")
    return ledger


def first_frame(video: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise OSError(f"cannot read {video}")
    return frame


def alignment(reference: np.ndarray, frame: np.ndarray, min_inliers: int = 30) -> np.ndarray:
    """Similarity transform that maps `frame` onto `reference`, fitted on the static background.

    Moving water and people produce outlier matches; RANSAC keeps the walls, deck and plants.
    """
    orb = cv2.ORB_create(4000)
    ref_kp, ref_desc = orb.detectAndCompute(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), None)
    kp, desc = orb.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
    if ref_desc is None or desc is None:
        raise RuntimeError("sem pontos de referência para alinhar o clipe")
    matches = sorted(
        cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(desc, ref_desc), key=lambda m: m.distance
    )
    src = np.float32([kp[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([ref_kp[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if matrix is None or inliers is None or int(inliers.sum()) < min_inliers:
        raise RuntimeError("não consegui alinhar o clipe ao primeiro (poucos pontos em comum)")
    return matrix


def _valid_box(matrix: np.ndarray, size: tuple[int, int]) -> tuple[float, float, float, float]:
    """Axis-aligned box that stays inside the frame after `matrix` moves it."""
    w, h = size
    corners = cv2.transform(np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), matrix)[0]
    (tl, tr, br, bl) = corners
    return max(tl[0], bl[0], 0), max(tl[1], tr[1], 0), min(tr[0], br[0], w), min(bl[1], br[1], h)


def common_crop(matrices: list[np.ndarray], size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Largest centered box with the frame's aspect ratio that every aligned clip fills with real pixels.

    Cropping instead of filling the uncovered border avoids smeared edges that would jump at each cut.
    """
    boxes = [_valid_box(m, size) for m in matrices]
    x0, y0 = max(b[0] for b in boxes), max(b[1] for b in boxes)
    x1, y1 = min(b[2] for b in boxes), min(b[3] for b in boxes)
    aspect = size[0] / size[1]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    width = min(x1 - x0, (y1 - y0) * aspect)
    height = width / aspect
    left, top = int(np.ceil(cx - width / 2)), int(np.ceil(cy - height / 2))
    return left, top, int(width), int(height)


def assemble(board: Storyboard, workdir: Path, output: Path, fps: int = 24, crf: int = 16) -> list[dict]:
    """Aligns, crops and concatenates the clips in a single high-quality encode; returns the ground truth.

    Every clip is registered onto the first one: video models re-render the start frame slightly shifted, so
    clips drift at each cut even though each clip on its own is still.
    """
    raw = [workdir / f"{s.id}.mp4" for s in board.segments]
    missing = [c.name for c in raw if not c.exists()]
    if missing:
        raise RuntimeError(f"faltam clipes: {', '.join(missing)}")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg não encontrado no PATH")
    reference = first_frame(raw[0])
    size = (reference.shape[1], reference.shape[0])
    identity = np.float32([[1, 0, 0], [0, 1, 0]])
    matrices = [identity] + [alignment(reference, cv2.resize(first_frame(c), size)) for c in raw[1:]]
    left, top, width, height = common_crop(matrices, size)

    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p", str(output),
    ]  # fmt: skip
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    timeline, cursor = [], 0.0
    try:
        for segment, clip, matrix in zip(board.segments, raw, matrices, strict=True):
            cap = cv2.VideoCapture(str(clip))
            clip_fps = cap.get(cv2.CAP_PROP_FPS) or fps
            frames = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
            cap.release()
            length = len(frames) / clip_fps
            for k in range(round(length * fps)):
                frame = cv2.resize(frames[min(int(k * clip_fps / fps), len(frames) - 1)], size)
                if matrix is not identity:
                    frame = cv2.warpAffine(frame, matrix, size, flags=cv2.INTER_LANCZOS4)
                frame = frame[top : top + height, left : left + width]
                encoder.stdin.write(cv2.resize(frame, size, interpolation=cv2.INTER_LANCZOS4).tobytes())
            timeline.append(
                {
                    "id": segment.id,
                    "start": round(cursor, 2),
                    "end": round(cursor + length, 2),
                    "expect": segment.expect,
                    "aligned_px": round(float(np.hypot(matrix[0, 2], matrix[1, 2])), 1),
                }
            )
            cursor += length
    finally:
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("ffmpeg falhou ao montar o vídeo")
    return timeline


@dataclass(frozen=True)
class ManualStep:
    item: str
    target: Path
    prompt: str
    start_frame: Path | None
    duration_s: int = 0


def next_manual_step(board: Storyboard, workdir: Path) -> ManualStep | None:
    """Next thing to generate by hand in the ElevenLabs app, with the start frame already extracted."""
    workdir.mkdir(parents=True, exist_ok=True)
    base = workdir / "base.png"
    if not base.exists():
        return ManualStep("base.png", base, board.base_prompt, None)
    previous = base
    for segment in board.segments:
        target = workdir / f"{segment.id}.mp4"
        if not target.exists():
            start = workdir / f"start-{segment.id}.png"
            start.write_bytes(
                base.read_bytes() if previous == base or not board.chain else last_frame_png(previous)
            )
            return ManualStep(
                target.name, target, f"{board.camera} {segment.prompt}", start, segment.duration_s
            )
        previous = target
    return None


def import_file(source: Path, step: ManualStep) -> None:
    """Puts a file downloaded from the app in the slot of the current step (images are converted to PNG)."""
    if step.item == "base.png":
        image = cv2.imread(str(source))
        if image is None:
            raise RuntimeError(f"não consegui ler a imagem {source}")
        cv2.imwrite(str(step.target), image)
        return
    cap = cv2.VideoCapture(str(source))
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    if not ok:
        raise RuntimeError(f"não consegui ler o vídeo {source}")
    shutil.copyfile(source, step.target)
