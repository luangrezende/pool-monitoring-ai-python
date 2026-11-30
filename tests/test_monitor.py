from poolguard.monitor import EventKind, MonitorSettings, Observation, PoolMonitor, ZoneState

SETTINGS = MonitorSettings(dwell_s=1.5, gap_s=1.0, clear_s=5.0)


def obs(track_id=1, label="person", in_zone=True):
    return Observation(track_id, label, 0.9, (0, 0, 10, 10), in_zone)


def feed(monitor, start, end, observations, step=0.125):
    events = []
    ts = start
    while ts <= end + 1e-9:
        events += monitor.update(ts, observations)
        ts += step
    return events


def kinds(events):
    return [e.kind for e in events]


def test_alarm_only_after_dwell():
    m = PoolMonitor(SETTINGS)
    assert feed(m, 0.0, 1.375, [obs()]) == []
    assert m.state is ZoneState.PENDING
    events = feed(m, 1.5, 1.5, [obs()])
    assert kinds(events) == [EventKind.ENTERED, EventKind.ALARM_ON]
    assert events[1].label == "person"


def test_people_outside_zone_never_alarm():
    m = PoolMonitor(SETTINGS)
    assert feed(m, 0.0, 30.0, [obs(in_zone=False)]) == []
    assert m.state is ZoneState.CLEAR


def test_short_blip_is_ignored():
    m = PoolMonitor(SETTINGS)
    feed(m, 0.0, 0.5, [obs()])
    assert feed(m, 0.625, 10.0, []) == []
    assert m.state is ZoneState.CLEAR


def test_alarm_survives_tracker_id_switch_and_splash_gap():
    m = PoolMonitor(SETTINGS)
    feed(m, 0.0, 2.0, [obs(track_id=1)])
    assert m.state is ZoneState.ALARM
    events = feed(m, 2.125, 4.0, [])
    events += feed(m, 4.125, 8.0, [obs(track_id=7)])
    assert EventKind.ALARM_OFF not in kinds(events)
    assert kinds(events).count(EventKind.ALARM_ON) == 0
    assert m.state is ZoneState.ALARM


def test_diver_hidden_by_splash_keeps_occupancy_counting_from_the_entry():
    m = PoolMonitor()
    feed(m, 18.75, 19.125, [obs()])
    assert feed(m, 19.25, 20.375, []) == []
    events = feed(m, 20.5, 21.0, [obs()])
    alarm = next(e for e in events if e.kind is EventKind.ALARM_ON)
    assert alarm.ts == 20.5


def test_alarm_clears_after_quiet_period():
    m = PoolMonitor(SETTINGS)
    feed(m, 0.0, 2.0, [obs()])
    events = feed(m, 2.125, 7.0, [])
    assert EventKind.ALARM_OFF not in kinds(events)
    events = feed(m, 7.125, 7.5, [])
    assert kinds(events) == [EventKind.LEFT, EventKind.ALARM_OFF]
    assert m.state is ZoneState.CLEAR


def test_alarm_label_prefers_person_over_animal():
    m = PoolMonitor(SETTINGS)
    events = feed(m, 0.0, 1.5, [obs(1, "dog"), obs(2, "person")])
    alarm = next(e for e in events if e.kind is EventKind.ALARM_ON)
    assert alarm.label == "person"
    assert alarm.occupants == ("dog", "person")


def test_track_label_is_majority_vote():
    m = PoolMonitor(SETTINGS)
    feed(m, 0.0, 1.0, [obs(label="person")])
    events = feed(m, 1.125, 1.5, [obs(label="dog")])
    entered = next(e for e in events if e.kind is EventKind.ENTERED)
    assert entered.label == "person"
