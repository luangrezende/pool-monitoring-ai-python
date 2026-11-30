from poolguard import scenarios
from poolguard.monitor import Event, EventKind
from poolguard.pipeline import RunStats
from poolguard.zone import Zone

ZONE = Zone.from_list([[0, 0.5], [1, 0.5], [1, 1], [0, 1]])


def scenario(expect, expect_after_s=None):
    return scenarios.Scenario("s", "mixkit", 1, "t", expect, ZONE, expect_after_s=expect_after_s)


def stats_with_alarm_at(ts):
    stats = RunStats()
    if ts is not None:
        stats.events = [Event(EventKind.ENTERED, ts, "person", 1), Event(EventKind.ALARM_ON, ts, "person")]
    return stats


def test_expected_alarm_that_fires_passes():
    verdict = scenarios.judge(scenario("alarm"), stats_with_alarm_at(2.0))
    assert verdict.result == "PASS"
    assert verdict.first_alarm_s == 2.0
    assert verdict.entered["person"] == 1


def test_expected_alarm_that_never_fires_fails():
    assert scenarios.judge(scenario("alarm"), stats_with_alarm_at(None)).result == "FAIL"


def test_alarm_before_the_person_reaches_the_water_fails():
    assert scenarios.judge(scenario("alarm", expect_after_s=3.0), stats_with_alarm_at(1.0)).result == "FAIL"


def test_any_alarm_on_empty_pool_fails():
    assert scenarios.judge(scenario("no_alarm"), stats_with_alarm_at(9.0)).result == "FAIL"


def test_observe_is_never_graded():
    verdict = scenarios.judge(scenario("observe"), stats_with_alarm_at(1.0))
    assert verdict.result == "OBSERVE"
    assert "0/0" in scenarios.report([verdict], "")


TIMELINE = (
    {"id": "empty", "start": 0.0, "end": 8.0, "expect": "no_alarm"},
    {"id": "enters", "start": 8.0, "end": 16.0, "expect": "alarm"},
    {"id": "after", "start": 16.0, "end": 24.0, "expect": "no_alarm"},
)


def timeline_stats(on, off, end=24.0):
    stats = RunStats()
    stats.last_ts = end
    stats.events = [Event(EventKind.ALARM_ON, on, "person")]
    if off is not None:
        stats.events.append(Event(EventKind.ALARM_OFF, off))
    return stats


def test_timeline_passes_when_alarm_lingers_only_within_clear_period():
    results = scenarios.judge_timeline(TIMELINE, timeline_stats(10.0, 20.0), clear_s=5.0, dwell_s=1.5)
    assert [r.result for r in results] == ["PASS", "PASS", "PASS"]
    assert results[1].alarm_s == 6.0


def test_timeline_fails_alarm_on_empty_pool_segment():
    results = scenarios.judge_timeline(TIMELINE, timeline_stats(3.0, 6.0), clear_s=5.0, dwell_s=1.5)
    assert results[0].result == "FAIL"
    assert results[1].result == "FAIL"


def test_timeline_fails_when_alarm_never_turns_off():
    results = scenarios.judge_timeline(TIMELINE, timeline_stats(10.0, None), clear_s=5.0, dwell_s=1.5)
    assert [r.result for r in results] == ["PASS", "PASS", "FAIL"]


def test_manifest_loads_and_every_zone_is_valid():
    loaded = scenarios.load()
    assert len(loaded) >= 8
    assert len({s.id for s in loaded}) == len(loaded)
    assert {s.expect for s in loaded} <= {"alarm", "no_alarm", "observe", "timeline"}
    for s in loaded:
        assert (s.expect == "timeline") == bool(s.timeline), s.id
