from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum


class EventKind(StrEnum):
    ENTERED = "entered"
    LEFT = "left"
    ALARM_ON = "alarm_on"
    ALARM_OFF = "alarm_off"


class ZoneState(StrEnum):
    CLEAR = "clear"
    PENDING = "pending"
    ALARM = "alarm"


@dataclass(frozen=True)
class Observation:
    track_id: int | None
    label: str
    confidence: float
    box: tuple[float, float, float, float]
    in_zone: bool


@dataclass(frozen=True)
class Event:
    kind: EventKind
    ts: float
    label: str | None = None
    track_id: int | None = None
    occupants: tuple[str, ...] = ()


@dataclass(frozen=True)
class MonitorSettings:
    """`gap_s`: how long someone may vanish inside the zone without resetting the count. A diver is hidden
    by the splash and under water for a second or two; leaving the pool means crossing the deck in view."""

    dwell_s: float = 1.5
    gap_s: float = 2.5
    clear_s: float = 5.0


@dataclass
class _Track:
    first_in_zone: float
    last_in_zone: float
    labels: Counter[str] = field(default_factory=Counter)
    entered: bool = False

    @property
    def label(self) -> str:
        return self.labels.most_common(1)[0][0]


class PoolMonitor:
    """Turns per-frame observations into pool events.

    The alarm follows zone occupancy, not individual tracks: a splash makes the tracker drop and re-create
    IDs, and the alarm must not blink when that happens. Tracks only feed the per-occupant log.
    """

    def __init__(self, settings: MonitorSettings | None = None) -> None:
        self.settings = settings or MonitorSettings()
        self.state = ZoneState.CLEAR
        self._occupied_since: float | None = None
        self._last_in_zone: float | None = None
        self._tracks: dict[int, _Track] = {}

    def occupied_for(self, ts: float) -> float:
        return 0.0 if self._occupied_since is None else ts - self._occupied_since

    def update(self, ts: float, observations: list[Observation]) -> list[Event]:
        s = self.settings
        events: list[Event] = []
        inside = [o for o in observations if o.in_zone]

        for o in inside:
            if o.track_id is None:
                continue
            track = self._tracks.get(o.track_id)
            if track is None or ts - track.last_in_zone > s.gap_s:
                track = self._tracks[o.track_id] = _Track(first_in_zone=ts, last_in_zone=ts)
            track.last_in_zone = ts
            track.labels[o.label] += 1
            if not track.entered and ts - track.first_in_zone >= s.dwell_s:
                track.entered = True
                events.append(Event(EventKind.ENTERED, ts, track.label, o.track_id))

        for track_id, track in list(self._tracks.items()):
            if ts - track.last_in_zone > s.clear_s:
                if track.entered:
                    events.append(Event(EventKind.LEFT, ts, track.label, track_id))
                del self._tracks[track_id]

        if inside:
            if self._occupied_since is None:
                self._occupied_since = ts
            self._last_in_zone = ts
            if self.state is ZoneState.CLEAR:
                self.state = ZoneState.PENDING
        elif self._last_in_zone is not None:
            quiet = ts - self._last_in_zone
            if self.state is ZoneState.ALARM and quiet > s.clear_s:
                events.append(Event(EventKind.ALARM_OFF, ts))
                self._reset()
            elif self.state is ZoneState.PENDING and quiet > s.gap_s:
                self._reset()

        if inside and self.state is ZoneState.PENDING and self.occupied_for(ts) >= s.dwell_s:
            self.state = ZoneState.ALARM
            occupants = tuple(sorted(o.label for o in inside))
            label = "person" if "person" in occupants else occupants[0]
            events.append(Event(EventKind.ALARM_ON, ts, label, occupants=occupants))

        return events

    def _reset(self) -> None:
        self.state = ZoneState.CLEAR
        self._occupied_since = None
        self._last_in_zone = None
