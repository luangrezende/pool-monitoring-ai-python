import pytest

from poolguard.zone import Zone, anchor_point

SQUARE = Zone.from_list([[0.25, 0.5], [0.75, 0.5], [0.75, 1.0], [0.25, 1.0]])


def test_contains_uses_pixels_of_current_resolution():
    assert SQUARE.contains(640, 600, 1280, 720)
    assert not SQUARE.contains(640, 300, 1280, 720)
    assert SQUARE.contains(320, 300, 640, 360)


def test_rejects_degenerate_or_out_of_range_zone():
    with pytest.raises(ValueError):
        Zone.from_list([[0, 0], [1, 1]])
    with pytest.raises(ValueError):
        Zone.from_list([[0, 0], [1.2, 0], [1, 1]])


def test_anchor_is_near_feet_not_center():
    person_on_deck_behind_pool = (600.0, 100.0, 680.0, 340.0)
    x, y = anchor_point(person_on_deck_behind_pool, lift=0.15)
    assert x == 640.0
    assert y == pytest.approx(304.0)
    assert not SQUARE.contains(x, y, 1280, 720)


def test_save_and_load_roundtrip(tmp_path):
    path = tmp_path / "zone.json"
    SQUARE.save(path)
    assert Zone.load(path) == SQUARE
