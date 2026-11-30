import os
import time

import pytest

from poolguard import pixabay
from poolguard.stock import cached_json

PAYLOAD = {
    "hits": [
        {
            "id": 555,
            "pageURL": "https://pixabay.com/videos/pool-555/",
            "duration": 21,
            "user": "joao",
            "videos": {
                "large": {
                    "url": "https://cdn/555-large.mp4",
                    "width": 1920,
                    "height": 1080,
                    "thumbnail": "t-l",
                },
                "medium": {
                    "url": "https://cdn/555-medium.mp4",
                    "width": 1280,
                    "height": 720,
                    "thumbnail": "t-m",
                },
                "small": {
                    "url": "https://cdn/555-small.mp4",
                    "width": 960,
                    "height": 540,
                    "thumbnail": "t-s",
                },
                "tiny": {"url": "", "width": 0, "height": 0},
            },
        },
        {"id": 556, "duration": 30, "videos": {"large": {"url": "", "width": 0}}},
    ]
}


def test_parse_picks_720p_rendition_and_skips_hits_without_files():
    candidates = pixabay.parse(PAYLOAD)
    assert [c.id for c in candidates] == [555]
    assert candidates[0].download == "https://cdn/555-medium.mp4"
    assert candidates[0].provider == "pixabay"
    assert candidates[0].thumbnail == "t-m"


def test_search_without_key_explains_where_to_get_it(monkeypatch, tmp_path):
    monkeypatch.delenv(pixabay.KEY_ENV, raising=False)
    with pytest.raises(RuntimeError, match=pixabay.KEY_ENV):
        pixabay.search("pool", tmp_path)


def test_cached_json_reuses_fresh_result_and_refetches_stale(tmp_path):
    calls = []

    def fetch():
        calls.append(1)
        return {"n": len(calls)}

    assert cached_json(tmp_path, "q", fetch) == {"n": 1}
    assert cached_json(tmp_path, "q", fetch) == {"n": 1}
    stale = time.time() - 25 * 3600
    for path in tmp_path.glob("*.json"):
        os.utime(path, (stale, stale))
    assert cached_json(tmp_path, "q", fetch) == {"n": 2}
