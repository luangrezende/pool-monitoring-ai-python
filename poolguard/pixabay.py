from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .stock import Candidate, api_key, cached_json

API_URL = "https://pixabay.com/api/videos/"
KEY_ENV = "PIXABAY_API_KEY"
SIGNUP = "pixabay.com/api/docs"


def pick_rendition(videos: dict, max_width: int = 1280) -> dict | None:
    """Largest rendition no wider than `max_width`; Pixabay leaves `url` empty for sizes it does not have."""
    available = [v for v in videos.values() if v.get("url") and v.get("width")]
    fitting = [v for v in available if v["width"] <= max_width]
    if fitting:
        return max(fitting, key=lambda v: v["width"])
    return min(available, key=lambda v: v["width"]) if available else None


def parse(payload: dict) -> list[Candidate]:
    candidates = []
    for hit in payload.get("hits", []):
        chosen = pick_rendition(hit.get("videos", {}))
        if chosen is None:
            continue
        candidates.append(
            Candidate(
                provider="pixabay",
                id=int(hit["id"]),
                page=hit.get("pageURL", ""),
                duration=int(hit.get("duration", 0)),
                author=hit.get("user", ""),
                thumbnail=chosen.get("thumbnail", ""),
                download=chosen["url"],
                width=int(chosen["width"]),
                height=int(chosen.get("height", 0)),
            )
        )
    return candidates


def search(query: str, cache_dir: Path, per_page: int = 50, min_duration: int = 8) -> list[Candidate]:
    key = api_key(KEY_ENV, SIGNUP)
    params = {"q": query[:100], "per_page": per_page, "video_type": "film", "safesearch": "true"}

    def fetch() -> dict:
        url = f"{API_URL}?{urllib.parse.urlencode({'key': key, **params})}"
        request = urllib.request.Request(url, headers={"User-Agent": "poolguard/0.2 (+stock search)"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            # The URL carries the key, so only the status and the server's message leave this function.
            body = error.read(300).decode("utf-8", "replace").strip()
            raise RuntimeError(f"Pixabay respondeu {error.code}: {body}") from None

    payload = cached_json(cache_dir, f"pixabay|{json.dumps(params, sort_keys=True)}", fetch)
    return [c for c in parse(payload) if c.duration >= min_duration]
