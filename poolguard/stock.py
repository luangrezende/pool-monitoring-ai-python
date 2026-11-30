from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Candidate:
    provider: str
    id: int
    page: str
    duration: int
    author: str
    thumbnail: str
    download: str
    width: int
    height: int


def api_key(env: str, signup_url: str) -> str:
    key = os.environ.get(env, "").strip()
    if not key:
        raise RuntimeError(f"defina a variável de ambiente {env} com a chave da API ({signup_url})")
    return key


def cached_json(cache_dir: Path, cache_key: str, fetch, max_age_s: float = 24 * 3600) -> dict:
    """Stock APIs ask clients to cache search results for 24 h; this also keeps reruns off the rate limit."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{hashlib.sha256(cache_key.encode()).hexdigest()[:16]}.json"
    if path.exists() and time.time() - path.stat().st_mtime < max_age_s:
        return json.loads(path.read_text(encoding="utf-8"))
    payload = fetch()
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload
