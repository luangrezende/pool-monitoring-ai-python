from __future__ import annotations

import json
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .monitor import EventKind
from .pipeline import RunStats
from .zone import Zone

ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = ROOT / "sim"
MANIFEST = SIM_DIR / "scenarios.json"
VIDEO_DIR = SIM_DIR / "videos"
SYNTHETIC_DIR = SIM_DIR / "synthetic"
MIXKIT_URL = "https://assets.mixkit.co/videos/{id}/{id}-720.mp4"


@dataclass(frozen=True)
class Scenario:
    id: str
    source: str
    source_id: int | str
    title: str
    expect: str
    zone: Zone
    start_s: float = 0.0
    end_s: float | None = None
    expect_after_s: float | None = None
    notes: str = ""
    url: str | None = None
    timeline: tuple[dict, ...] = ()

    @property
    def video(self) -> Path:
        if self.source == "synth":
            return SYNTHETIC_DIR / f"{self.source_id}.mp4"
        return VIDEO_DIR / f"{self.source}-{self.source_id}.mp4"

    @property
    def download_url(self) -> str:
        if self.url:
            return self.url
        if self.source == "mixkit":
            return MIXKIT_URL.format(id=self.source_id)
        if self.source == "synth":
            raise RuntimeError(f"vídeo sintético {self.source_id} ainda não gerado: rode `poolguard synth`")
        raise ValueError(f"scenario {self.id} needs an explicit url")


def load(manifest: Path = MANIFEST) -> list[Scenario]:
    data = json.loads(manifest.read_text(encoding="utf-8"))
    return [
        Scenario(
            id=s["id"],
            source=_source(s),
            source_id=s["synth_id"] if _source(s) == "synth" else int(s[f"{_source(s)}_id"]),
            title=s["title"],
            expect=s["expect"],
            zone=Zone.from_list(s["zone"]),
            start_s=float(s.get("start_s", 0.0)),
            end_s=s.get("end_s"),
            expect_after_s=s.get("expect_after_s"),
            notes=s.get("notes", ""),
            url=s.get("url"),
            timeline=tuple(s.get("timeline", ())),
        )
        for s in data["scenarios"]
    ]


def _source(entry: dict) -> str:
    return next(name for name in ("synth", "pixabay", "pexels", "mixkit") if f"{name}_id" in entry)


def find(scenario_id: str) -> Scenario:
    for s in load():
        if s.id == scenario_id or str(s.source_id) == scenario_id:
            return s
    raise KeyError(f"unknown scenario {scenario_id!r}; options: {', '.join(s.id for s in load())}")


def fetch(scenarios: list[Scenario]) -> None:
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    for s in scenarios:
        if s.video.exists():
            continue
        url = s.download_url
        print(f"baixando {s.id} <- {url}")
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        partial = s.video.with_suffix(".part")
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
            while chunk := response.read(1 << 16):
                out.write(chunk)
        partial.replace(s.video)


@dataclass(frozen=True)
class SegmentVerdict:
    id: str
    expect: str
    result: str
    alarm_s: float


@dataclass(frozen=True)
class Verdict:
    scenario: Scenario
    result: str
    first_alarm_s: float | None
    entered: Counter[str]
    stats: RunStats
    segments: tuple[SegmentVerdict, ...] = ()

    @property
    def detail(self) -> str:
        if self.segments:
            graded = [s for s in self.segments if s.result != "OBSERVE"]
            return f"{sum(s.result == 'PASS' for s in graded)}/{len(graded)} trechos"
        if self.first_alarm_s is None:
            return "sem alarme"
        return f"alarme em {self.first_alarm_s:.1f}s"


def alarm_intervals(events, end_ts: float) -> list[tuple[float, float]]:
    intervals, opened = [], None
    for e in events:
        if e.kind is EventKind.ALARM_ON and opened is None:
            opened = e.ts
        elif e.kind is EventKind.ALARM_OFF and opened is not None:
            intervals.append((opened, e.ts))
            opened = None
    if opened is not None:
        intervals.append((opened, end_ts))
    return intervals


def _overlap(intervals: list[tuple[float, float]], start: float, end: float) -> float:
    return sum(max(0.0, min(b, end) - max(a, start)) for a, b in intervals)


def judge_timeline(
    timeline: tuple[dict, ...], stats: RunStats, clear_s: float, dwell_s: float
) -> tuple[SegmentVerdict, ...]:
    """Grades each storyboard segment on its own.

    An alarm segment passes when the alarm is on at some point inside it (plus the dwell time, since the alarm
    is meant to wait for it). A no-alarm segment right after people or animals were in the pool only counts
    once the clear period is over, because the alarm is designed to linger that long.
    """
    intervals = alarm_intervals(stats.events, stats.last_ts)
    verdicts, previous = [], None
    for seg in timeline:
        start, end = float(seg["start"]), float(seg["end"])
        on = _overlap(intervals, start, end)
        if seg["expect"] == "alarm":
            result = "PASS" if _overlap(intervals, start, end + dwell_s) > 0 else "FAIL"
        elif seg["expect"] == "no_alarm":
            grace = clear_s + 0.5 if previous in ("alarm", "observe") else 0.0
            result = "PASS" if _overlap(intervals, start + grace, end) == 0 else "FAIL"
        else:
            result = "OBSERVE"
        verdicts.append(SegmentVerdict(seg["id"], seg["expect"], result, round(on, 1)))
        previous = seg["expect"]
    return tuple(verdicts)


def judge(scenario: Scenario, stats: RunStats, clear_s: float = 5.0, dwell_s: float = 1.5) -> Verdict:
    alarms = [e.ts for e in stats.events if e.kind is EventKind.ALARM_ON]
    first = alarms[0] if alarms else None
    entered = Counter(e.label for e in stats.events if e.kind is EventKind.ENTERED and e.label)
    if scenario.timeline:
        segments = judge_timeline(scenario.timeline, stats, clear_s, dwell_s)
        result = "FAIL" if any(s.result == "FAIL" for s in segments) else "PASS"
        return Verdict(scenario, result, first, entered, stats, segments)
    if scenario.expect == "alarm":
        early = first is not None and scenario.expect_after_s is not None and first < scenario.expect_after_s
        result = "FAIL" if first is None or early else "PASS"
    elif scenario.expect == "no_alarm":
        result = "PASS" if first is None else "FAIL"
    else:
        result = "OBSERVE"
    return Verdict(scenario, result, first, entered, stats)


EXPECT_PT = {"alarm": "disparar", "no_alarm": "não disparar", "observe": "observar", "timeline": "roteiro"}


def report(verdicts: list[Verdict], settings_line: str) -> str:
    lines = [
        "# Simulação PoolGuard",
        "",
        settings_line,
        "",
        "| Cenário | Esperado | Resultado | Detalhe | Entradas | Quadros | Inferência p50 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for v in verdicts:
        entered = ", ".join(f"{n}× {label}" for label, n in v.entered.most_common()) or "-"
        lines.append(
            f"| {v.scenario.id} | {EXPECT_PT[v.scenario.expect]} | **{v.result}** | {v.detail} | {entered} "
            f"| {v.stats.frames} | {v.stats.inference_p50_ms:.0f} ms |"
        )
    graded = [v for v in verdicts if v.result in ("PASS", "FAIL")]
    passed = sum(v.result == "PASS" for v in graded)
    lines += ["", f"**{passed}/{len(graded)} cenários avaliados passaram.**"]
    for v in verdicts:
        if v.segments:
            lines += [
                "",
                f"## {v.scenario.id}: trechos",
                "",
                "| Trecho | Esperado | Resultado | Alarme ligado |",
            ]
            lines.append("| --- | --- | --- | --- |")
            lines += [
                f"| {s.id} | {EXPECT_PT[s.expect]} | **{s.result}** | {s.alarm_s}s |" for s in v.segments
            ]
    return "\n".join(lines) + "\n"
