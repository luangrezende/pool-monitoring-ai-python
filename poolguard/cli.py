from __future__ import annotations

import argparse
import sys
import time
import unicodedata
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2

from . import camera_sim, scenarios
from .alarms import ConsoleSink, JsonlSink, Sink, SnapshotSink, SoundAlarm
from .detector import Detector, DetectorSettings
from .monitor import MonitorSettings, PoolMonitor
from .pipeline import run
from .sources import FileSource, Frame, StreamSource
from .stock import Candidate
from .zone import Zone

OUT_DIR = scenarios.ROOT / "out"


def _detector_args(parser: argparse.ArgumentParser) -> None:
    d, m = DetectorSettings(), MonitorSettings()
    parser.add_argument("--model", default=d.model, help="pesos YOLO (yolo26n/s/m.pt, yolo11s.pt...)")
    parser.add_argument("--device", default=d.device, help="cpu ou 0 (GPU)")
    parser.add_argument("--imgsz", type=int, default=d.imgsz)
    parser.add_argument("--conf", type=float, default=d.confidence)
    parser.add_argument(
        "--lift",
        type=float,
        default=d.anchor_lift,
        help="sobe o ponto de decisão (fração da altura da caixa)",
    )
    parser.add_argument("--dwell", type=float, default=m.dwell_s, help="segundos na zona até o alarme")
    parser.add_argument("--clear", type=float, default=m.clear_s, help="segundos sem ninguém até desligar")


def _build(args: argparse.Namespace) -> tuple[Detector, MonitorSettings]:
    detector = Detector(
        DetectorSettings(
            model=args.model,
            device=args.device,
            imgsz=args.imgsz,
            confidence=args.conf,
            anchor_lift=args.lift,
        )
    )
    return detector, MonitorSettings(dwell_s=args.dwell, clear_s=args.clear)


def cmd_fetch(args: argparse.Namespace) -> int:
    scenarios.fetch(scenarios.load())
    print(f"vídeos em {scenarios.VIDEO_DIR}")
    return 0


def cmd_candidates(args: argparse.Namespace) -> int:
    from . import camera_motion, pexels, pixabay

    provider = {"pixabay": pixabay, "pexels": pexels}[args.provider]
    folder = scenarios.VIDEO_DIR / "candidates"
    seen: dict[int, Candidate] = {}
    for query in args.queries:
        for c in provider.search(query, folder / "cache", per_page=args.per_page):
            seen.setdefault(c.id, c)
    rows = []
    for c in list(seen.values())[: args.max]:
        path = folder / f"{c.provider}-{c.id}.mp4"
        if not path.exists():
            print(f"baixando {c.provider} {c.id} ({c.duration}s, {c.width}x{c.height})")
            request = urllib.request.Request(c.download, headers={"User-Agent": "poolguard"})
            partial = path.with_suffix(".part")
            with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
                while chunk := response.read(1 << 16):
                    out.write(chunk)
            partial.replace(path)
        rows.append((camera_motion.median_shift(path), c, path))
    rows.sort(key=lambda r: r[0])
    lines = [
        f"# Candidatos {args.provider}: {', '.join(args.queries)}",
        "",
        "Câmera fixa = desvio mediano até 4 px. Conferir a cena antes de virar cenário.",
        "",
        "| Id | Duração | Desvio mediano | Câmera | Página | Arquivo |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for shift, c, path in rows:
        kind = "fixa" if shift <= 4 else "move"
        lines.append(f"| {c.id} | {c.duration}s | {shift:.1f} px | {kind} | {c.page} | {path.name} |")
    report = OUT_DIR / f"candidates-{datetime.now():%Y%m%d-%H%M%S}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines) + f"\n\nrelatório: {report}")
    return 0


def _synth_manual(board, workdir: Path, args: argparse.Namespace) -> int:
    from . import synth

    step = synth.next_manual_step(board, workdir)
    if step is not None and args.import_file:
        synth.import_file(Path(args.import_file), step)
        print(f"importado como {step.target}")
        if step.target.suffix == ".mp4":
            from .camera_motion import median_shift

            shift = median_shift(step.target)
            if shift > 4:
                step.target.unlink()
                print(f"câmera se moveu ({shift:.1f} px > 4): clipe descartado, gere de novo o mesmo passo")
                return 1
            print(f"câmera parada ({shift:.1f} px)")
        step = synth.next_manual_step(board, workdir)
    if step is None:
        print("todos os itens prontos; montando o vídeo")
        args.manual = args.import_file = None
        return cmd_synth(args)
    done = sum((workdir / f"{s.id}.mp4").exists() for s in board.segments)
    print(f"roteiro {board.id}: {done}/{len(board.segments)} clipes prontos\n")
    if step.item == "base.png":
        print("PRÓXIMO: imagem-base no app ElevenLabs > Image & Video > Image")
        print("  modelo: Nano Banana Pro (Gemini 3 Pro Image) | proporção 16:9")
    else:
        print(f"PRÓXIMO: {step.item} no app ElevenLabs > Image & Video > Video")
        print(f"  duração {step.duration_s}s | 16:9 | 1 geração | áudio desligado")
        print("  modelo e resolução: os mesmos dos outros clipes deste roteiro")
        print(f"  start frame (envie esta imagem): {step.start_frame}")
        print(f"  negative prompt: {board.negative_prompt}")
    print(f"\nprompt:\n{step.prompt}\n")
    print('depois de baixar: uv run poolguard synth --import "<arquivo baixado>"')
    return 0


def cmd_synth(args: argparse.Namespace) -> int:
    import json

    from . import synth

    board = synth.Storyboard.load(Path(args.board))
    workdir = scenarios.SIM_DIR / "synth" / board.id
    if args.manual or args.import_file:
        return _synth_manual(board, workdir, args)
    todo = synth.plan(board, workdir)
    print(f"roteiro {board.id}: {len(board.segments)} trechos, {board.total_s}s, modelo {board.video_model}")
    print("a gerar: " + (", ".join(todo) if todo else "nada"))
    if todo and not args.yes:
        print(f"simulação: nada foi gasto. Para gerar: --yes --budget <créditos> (teto atual {args.budget})")
        return 0
    if todo:
        ledger = synth.generate(board, workdir, synth.ElevenLabsBackend(), args.budget, args.max_items)
        print(f"gasto registrado: {ledger.spent} créditos em {len(ledger.entries)} gerações")
        if synth.plan(board, workdir):
            return 0
    output = scenarios.SYNTHETIC_DIR / f"{board.id}.mp4"
    timeline = synth.assemble(board, workdir, output)
    (workdir / "timeline.json").write_text(json.dumps(timeline, indent=2), encoding="utf-8")
    print(f"vídeo: {output} ({timeline[-1]['end']:.0f}s)")
    for seg in timeline:
        print(f"  {seg['start']:6.1f}-{seg['end']:6.1f}s {seg['expect']:9} {seg['id']}")
    return 0


def _run_scenario(
    s, detector, monitor_settings, args, out: Path, transform=None, tag: str = ""
) -> scenarios.Verdict:
    detector.reset()
    sinks: list[Sink] = [JsonlSink(out / "events.jsonl"), SnapshotSink(out / f"{s.id}{tag}")]
    if not transform:
        sinks.insert(0, ConsoleSink())
    frames = FileSource(s.video, s.start_s, s.end_s).frames()
    if transform is not None:
        frames = (Frame(transform(f.image, f.ts), f.ts) for f in frames)
    stats = run(
        frames,
        s.zone,
        detector,
        PoolMonitor(monitor_settings),
        sinks,
        record=out / f"{s.id}{tag}.mp4" if args.record else None,
        record_fps=args.fps,
        min_interval_s=1.0 / args.fps,
    )
    return scenarios.judge(s, stats, monitor_settings.clear_s, monitor_settings.dwell_s)


def _settings_line(args: argparse.Namespace) -> str:
    return (
        f"Modelo `{args.model}` em `{args.device}`, imgsz {args.imgsz}, conf {args.conf}, "
        f"âncora +{args.lift:.0%}, análise a {args.fps} fps, alarme após {args.dwell}s na zona."
    )


def _select(only: list[str] | None) -> list[scenarios.Scenario]:
    return [s for s in scenarios.load() if not only or s.id in only or str(s.source_id) in only]


def cmd_sim(args: argparse.Namespace) -> int:
    from .perturb import PERTURBATIONS

    selected = _select(args.only)
    scenarios.fetch(selected)
    detector, monitor_settings = _build(args)
    out = OUT_DIR / f"sim-{datetime.now():%Y%m%d-%H%M%S}"
    transform = PERTURBATIONS[args.perturb] if args.perturb else None
    verdicts = []
    for s in selected:
        print(f"\n== {s.id}: {s.title}")
        verdict = _run_scenario(s, detector, monitor_settings, args, out, transform)
        verdicts.append(verdict)
        print(
            f"-> {verdict.result} ({verdict.detail}; inferência p50 {verdict.stats.inference_p50_ms:.0f} ms)"
        )
    line = _settings_line(args) + (f" Degradação: `{args.perturb}`." if args.perturb else "")
    text = scenarios.report(verdicts, line)
    (out / "report.md").write_text(text, encoding="utf-8")
    print("\n" + text + f"\nsaída: {out}")
    return 0 if all(v.result != "FAIL" for v in verdicts) else 1


ROBUST_DEFAULT = [
    "synth-backyard-episodes",
    "overhead-dive-home-pool",
    "float-infinity-pool",
    "person-in-water-close",
    "empty-reflections",
    "empty-night",
    "empty-waterfall",
    "empty-resort-reflections",
]


def cmd_robustness(args: argparse.Namespace) -> int:
    from .perturb import LABELS_PT, PERTURBATIONS

    selected = _select(args.only or ROBUST_DEFAULT)
    scenarios.fetch(selected)
    detector, monitor_settings = _build(args)
    out = OUT_DIR / f"robust-{datetime.now():%Y%m%d-%H%M%S}"
    conditions = args.conditions or ["none", *PERTURBATIONS, "lowfps"]
    base_fps = args.fps
    cells: dict[tuple[str, str], scenarios.Verdict] = {}
    for condition in conditions:
        args.fps = 3.0 if condition == "lowfps" else base_fps
        transform = PERTURBATIONS.get(condition)
        for s in selected:
            verdict = _run_scenario(s, detector, monitor_settings, args, out, transform, tag=f"-{condition}")
            cells[(s.id, condition)] = verdict
            print(f"{LABELS_PT[condition]:16} {s.id:28} {verdict.result:8} {verdict.detail}", flush=True)
    args.fps = base_fps

    header = "| Cenário | " + " | ".join(LABELS_PT[c] for c in conditions) + " |"
    lines = [
        "# Robustez PoolGuard",
        "",
        _settings_line(args) + " Em `3 fps` a análise cai para 3 quadros por segundo.",
        "",
        header,
        "|" + " --- |" * (len(conditions) + 1),
    ]
    for s in selected:
        row = []
        for c in conditions:
            v = cells[(s.id, c)]
            row.append(f"{v.result}" + (f" ({v.detail})" if v.segments else ""))
        lines.append(f"| {s.id} | " + " | ".join(row) + " |")
    totals = []
    for c in conditions:
        graded = [cells[(s.id, c)] for s in selected if cells[(s.id, c)].result in ("PASS", "FAIL")]
        totals.append(f"{sum(v.result == 'PASS' for v in graded)}/{len(graded)}")
    lines.append("| **passaram** | " + " | ".join(totals) + " |")
    text = "\n".join(lines) + "\n"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(text, encoding="utf-8")
    print("\n" + text + f"\nsaída: {out}")
    return 0


def cmd_live_test(args: argparse.Namespace) -> int:
    s = scenarios.find(args.scenario)
    scenarios.fetch([s])
    detector, monitor_settings = _build(args)
    out = OUT_DIR / f"live-{datetime.now():%Y%m%d-%H%M%S}"
    cap = cv2.VideoCapture(str(s.video))
    length = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 25)
    cap.release()
    if s.end_s is not None:
        length = min(length, s.end_s) - s.start_s
    sinks: list[Sink] = [ConsoleSink(), JsonlSink(out / "events.jsonl"), SnapshotSink(out / "snapshots")]
    process = camera_sim.start(s.video, args.port, s.start_s, s.end_s, loop=False)
    t0 = time.monotonic()
    try:
        stats = run(
            StreamSource(camera_sim.stream_url(args.port), t0=t0).frames(),
            s.zone,
            detector,
            PoolMonitor(monitor_settings),
            sinks,
            record=out / "recording.mp4" if args.record else None,
            max_wall_s=length + 3,
            clock=lambda: time.monotonic() - t0,
        )
    finally:
        process.terminate()
        process.wait(timeout=5)
    verdict = scenarios.judge(s, stats, monitor_settings.clear_s, monitor_settings.dwell_s)
    lag = sorted(stats.lag_ms) or [0.0]
    analysed = stats.frames / max(length, 1e-9)
    lines = [
        f"# Teste ao vivo: {s.id}",
        "",
        "Câmera simulada (H.264 por UDP em tempo real, sem repetição) → monitor → gabarito.",
        "",
        f"- Resultado: **{verdict.result}** ({verdict.detail})",
        f"- Quadros analisados: {stats.frames} em {length:.0f}s ({analysed:.1f} por segundo)",
        f"- Atraso do quadro até a decisão: p50 {lag[len(lag) // 2]:.0f} ms, "
        f"p95 {lag[int(len(lag) * 0.95)]:.0f} ms",
        f"- Inferência p50: {stats.inference_p50_ms:.0f} ms",
    ]
    alarm_on = [e.ts for e in stats.events if e.kind.value == "alarm_on"]
    for seg in s.timeline:
        if seg["expect"] == "alarm":
            hits = [t for t in alarm_on if seg["start"] <= t <= seg["end"] + monitor_settings.dwell_s]
            delay = f"{hits[0] - seg['start']:.1f}s após o início do trecho" if hits else "sem alarme"
            lines.append(f"- Alarme em `{seg['id']}`: {delay}")
    if verdict.segments:
        lines += ["", "| Trecho | Esperado | Resultado | Alarme ligado |", "| --- | --- | --- | --- |"]
        lines += [
            f"| {v.id} | {scenarios.EXPECT_PT[v.expect]} | **{v.result}** | {v.alarm_s}s |"
            for v in verdict.segments
        ]
    text = "\n".join(lines) + "\n"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(text, encoding="utf-8")
    print("\n" + text + f"\nsaída: {out}")
    return 0 if verdict.result != "FAIL" else 1


def _window_title(text: str) -> str:
    """HighGUI on Windows takes the window title as ANSI and shows accents as escape sequences."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def _watch(args: argparse.Namespace, source_url: str, zone: Zone, title: str) -> int:
    detector, monitor_settings = _build(args)
    out = OUT_DIR / f"watch-{datetime.now():%Y%m%d-%H%M%S}"
    sinks: list[Sink] = [ConsoleSink(), JsonlSink(out / "events.jsonl"), SnapshotSink(out / "snapshots")]
    if not args.no_sound:
        sinks.append(SoundAlarm())
    source = FileSource(Path(source_url)) if Path(source_url).is_file() else StreamSource(source_url)
    print(f"monitorando {source_url} (q para sair); eventos em {out}")
    started = time.monotonic()
    stats = run(
        source.frames(),
        zone,
        detector,
        PoolMonitor(monitor_settings),
        sinks,
        display=None if args.no_display else _window_title(f"PoolGuard - {title}"),
        record=out / "recording.mp4" if args.record else None,
        max_wall_s=args.duration,
    )
    elapsed = max(time.monotonic() - started, 1e-9)
    print(
        f"fim: {stats.frames} quadros em {elapsed:.0f}s ({stats.frames / elapsed:.1f} fps analisados), "
        f"inferência p50 {stats.inference_p50_ms:.0f} ms, {len(stats.events)} eventos"
    )
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    if args.scenario:
        s = scenarios.find(args.scenario)
        zone, source, title = s.zone, args.source or str(s.video), s.title
    else:
        if not args.source or not args.zone:
            print("informe --source e --zone (ou --scenario)", file=sys.stderr)
            return 2
        zone, source, title = Zone.load(Path(args.zone)), args.source, args.source
    return _watch(args, source, zone, title)


def cmd_camera(args: argparse.Namespace) -> int:
    s = scenarios.find(args.scenario)
    scenarios.fetch([s])
    process = camera_sim.start(s.video, args.port, s.start_s, s.end_s)
    print(f"câmera simulada '{s.id}' em {camera_sim.stream_url(args.port)} (Ctrl+C para parar)")
    try:
        return process.wait()
    except KeyboardInterrupt:
        process.terminate()
        return 0


def cmd_demo(args: argparse.Namespace) -> int:
    s = scenarios.find(args.scenario)
    scenarios.fetch([s])
    process = camera_sim.start(s.video, args.port, s.start_s, s.end_s)
    try:
        time.sleep(1.0)
        return _watch(args, camera_sim.stream_url(args.port), s.zone, f"{s.title} (câmera simulada)")
    finally:
        process.terminate()
        process.wait(timeout=5)


def cmd_zone(args: argparse.Namespace) -> int:
    import cv2

    from .zone_editor import edit

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        print(f"não consegui ler um quadro de {args.source}", file=sys.stderr)
        return 1
    out = Path(args.out)
    zone = edit(frame, Zone.load(out) if out.exists() else None)
    if zone is None:
        print("cancelado")
        return 1
    zone.save(out)
    print(f"zona salva em {out}: {len(zone.points)} pontos")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="poolguard", description="Segurança de piscina com visão computacional"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("fetch", help="baixa os vídeos dos cenários").set_defaults(func=cmd_fetch)

    p = sub.add_parser("candidates", help="busca vídeos de banco (Pixabay/Pexels) e mede se a câmera é fixa")
    p.add_argument("queries", nargs="+", help='ex.: "backyard pool" "pool jump"')
    p.add_argument("--provider", choices=["pixabay", "pexels"], default="pixabay")
    p.add_argument("--per-page", type=int, default=40)
    p.add_argument("--max", type=int, default=20, help="máximo de vídeos baixados")
    p.set_defaults(func=cmd_candidates)

    p = sub.add_parser("synth", help="gera vídeo sintético de câmera fixa pelo ElevenLabs (pago; --yes)")
    p.add_argument("--board", default=str(scenarios.SIM_DIR / "storyboards" / "backyard-day.json"))
    p.add_argument("--yes", action="store_true", help="autoriza gastar créditos")
    p.add_argument("--budget", type=int, default=0, help="teto de créditos desta geração")
    p.add_argument("--max-items", type=int, help="gera no máximo N itens nesta rodada (piloto)")
    p.add_argument("--manual", action="store_true", help="passo a passo para gerar no app (sem API)")
    p.add_argument("--import", dest="import_file", help="arquivo baixado do app para o passo atual")
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("sim", help="roda os cenários e gera relatório PASS/FAIL")
    p.add_argument("--only", nargs="*", help="ids dos cenários")
    p.add_argument("--fps", type=float, default=8.0, help="quadros analisados por segundo de vídeo")
    p.add_argument("--record", action="store_true", help="grava vídeo anotado por cenário")
    p.add_argument("--perturb", choices=["dusk", "night_ir", "noise", "blur", "jpeg", "rain", "lowres"])
    _detector_args(p)
    p.set_defaults(func=cmd_sim)

    p = sub.add_parser("robustness", help="matriz cenário x degradação (noite, chuva, ruído, compressão...)")
    p.add_argument("--only", nargs="*", help="ids dos cenários (padrão: conjunto de robustez)")
    p.add_argument("--conditions", nargs="*", help="none dusk night_ir noise blur jpeg rain lowres lowfps")
    p.add_argument("--fps", type=float, default=8.0)
    p.add_argument("--record", action="store_true")
    _detector_args(p)
    p.set_defaults(func=cmd_robustness)

    p = sub.add_parser("live-test", help="cenário pela câmera simulada ao vivo, julgado pelo gabarito")
    p.add_argument("--scenario", default="synth-backyard-episodes")
    p.add_argument("--port", type=int, default=5610)
    p.add_argument("--record", action="store_true")
    _detector_args(p)
    p.set_defaults(func=cmd_live_test)

    for name, func, help_text in (
        ("watch", cmd_watch, "monitora uma câmera (URL RTSP/UDP, índice) ou arquivo"),
        ("demo", cmd_demo, "sobe a câmera simulada de um cenário e monitora ao vivo"),
    ):
        p = sub.add_parser(name, help=help_text)
        if name == "watch":
            p.add_argument("--source", help="rtsp://..., udp://..., 0 ou arquivo")
            p.add_argument("--zone", help="JSON da zona (poolguard zone)")
            p.add_argument("--scenario", help="usa zona e vídeo de um cenário")
        else:
            p.add_argument("--scenario", default="jump-water-level")
            p.add_argument("--port", type=int, default=5600)
        p.add_argument("--no-display", action="store_true")
        p.add_argument("--no-sound", action="store_true")
        p.add_argument("--record", action="store_true")
        p.add_argument("--duration", type=float, help="para sozinho após N segundos")
        _detector_args(p)
        p.set_defaults(func=func)

    p = sub.add_parser("camera", help="transmite um cenário como câmera IP (UDP) em tempo real")
    p.add_argument("--scenario", default="jump-water-level")
    p.add_argument("--port", type=int, default=5600)
    p.set_defaults(func=cmd_camera)

    p = sub.add_parser("zone", help="desenha o contorno da piscina sobre um quadro da câmera")
    p.add_argument("--source", required=True)
    p.add_argument("--out", default="zone.json")
    p.set_defaults(func=cmd_zone)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except RuntimeError as error:
        print(f"erro: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
