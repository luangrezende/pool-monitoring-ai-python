from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

from .stock import Candidate, api_key, cached_json

API_URL = "https://api.pexels.com/videos/search"
KEY_ENV = "PEXELS_API_KEY"
SIGNUP = "pexels.com/api"


def pick_file(files: list[dict], max_width: int = 1280) -> dict | None:
    """Largest MP4 no wider than `max_width`: 720p is enough for the detector and keeps downloads small."""
    mp4 = [f for f in files if f.get("file_type") == "video/mp4" and f.get("width")]
    fitting = [f for f in mp4 if f["width"] <= max_width]
    if fitting:
        return max(fitting, key=lambda f: f["width"])
    return min(mp4, key=lambda f: f["width"]) if mp4 else None


def parse(payload: dict) -> list[Candidate]:
    candidates = []
    for video in payload.get("videos", []):
        chosen = pick_file(video.get("video_files", []))
        if chosen is None:
            continue
        candidates.append(
            Candidate(
                provider="pexels",
                id=int(video["id"]),
                page=video.get("url", ""),
                duration=int(video.get("duration", 0)),
                author=video.get("user", {}).get("name", ""),
                thumbnail=video.get("image", ""),
                download=chosen["link"],
                width=int(chosen["width"]),
                height=int(chosen.get("height", 0)),
            )
        )
    return candidates


def search(query: str, cache_dir: Path, per_page: int = 40, min_duration: int = 8) -> list[Candidate]:
    key = api_key(KEY_ENV, SIGNUP)
    params = {"query": query, "per_page": per_page, "orientation": "landscape"}

    def fetch() -> dict:
        request = urllib.request.Request(
            f"{API_URL}?{urllib.parse.urlencode(params)}", headers={"Authorization": key}
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)

    payload = cached_json(cache_dir, f"pexels|{json.dumps(params, sort_keys=True)}", fetch)
    return [c for c in parse(payload) if c.duration >= min_duration]
