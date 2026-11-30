import pytest

from poolguard import pexels

PAYLOAD = {
    "videos": [
        {
            "id": 101,
            "url": "https://www.pexels.com/video/pool-101/",
            "duration": 15,
            "image": "https://images.pexels.com/101.jpg",
            "user": {"name": "Ana"},
            "video_files": [
                {"file_type": "video/mp4", "width": 3840, "height": 2160, "link": "https://v/101-4k.mp4"},
                {"file_type": "video/mp4", "width": 1280, "height": 720, "link": "https://v/101-hd.mp4"},
                {"file_type": "video/mp4", "width": 640, "height": 360, "link": "https://v/101-sd.mp4"},
            ],
        },
        {"id": 102, "duration": 9, "video_files": [{"file_type": "image/gif", "width": 640, "link": "x"}]},
    ]
}


def test_parse_picks_largest_mp4_up_to_720p_and_skips_videos_without_mp4():
    candidates = pexels.parse(PAYLOAD)
    assert [c.id for c in candidates] == [101]
    assert candidates[0].download == "https://v/101-hd.mp4"
    assert candidates[0].author == "Ana"


def test_pick_file_falls_back_to_smallest_overshoot_when_nothing_fits():
    files = [
        {"file_type": "video/mp4", "width": 3840, "link": "4k"},
        {"file_type": "video/mp4", "width": 1920, "link": "fhd"},
    ]
    assert pexels.pick_file(files)["link"] == "fhd"


def test_missing_key_fails_with_instructions(monkeypatch, tmp_path):
    monkeypatch.delenv(pexels.KEY_ENV, raising=False)
    with pytest.raises(RuntimeError, match=pexels.KEY_ENV):
        pexels.search("pool", tmp_path)
