from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def stream_url(port: int) -> str:
    return f"udp://127.0.0.1:{port}?overrun_nonfatal=1&fifo_size=5000000"


def start(
    video: Path, port: int, start_s: float = 0.0, end_s: float | None = None, loop: bool = True
) -> subprocess.Popen:
    """Plays a file as a live network camera: real-time, looping, H.264 over MPEG-TS/UDP.

    The monitor then goes through the same path as an IP camera (decode of a live stream, frames it cannot
    keep up with are lost) instead of reading a file at its own pace.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError("ffmpeg not found in PATH (winget install Gyan.FFmpeg)")
    trim = ["-ss", f"{start_s}"] + (["-to", f"{end_s}"] if end_s is not None else [])
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-re", *(["-stream_loop", "-1"] if loop else []), *trim, "-i", str(video),
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency", "-crf", "18", "-g", "25",
        "-f", "mpegts", f"udp://127.0.0.1:{port}?pkt_size=1316",
    ]  # fmt: skip
    return subprocess.Popen(command, stdin=subprocess.DEVNULL)
