# PoolGuard

A fixed camera watches a home pool; when a person or a dog gets into the water, PoolGuard raises an alarm. Detection runs locally with YOLO, and the whole chain is tested end to end on real and synthetic footage before any hardware is installed.

**Status:** experimental. It runs against simulated cameras and recorded scenes; it has not been validated on a real installation yet, and it is not a certified safety device. Never rely on it instead of supervision, fences or pool covers.

![PoolGuard on the synthetic backyard scene: a man walks to the edge, dives in, the zone turns red and the alarm stays on while he swims](docs/media/hero-dive.gif)

## What it does, and what it does not

- Detects people, dogs and cats with [YOLO26](https://docs.ultralytics.com/) and keeps their identity across frames with ByteTrack.
- Decides who is **in the water** with a pool polygon you draw once, using where the body meets the floor or the waterline, so people walking on the deck behind the pool do not count.
- Raises the alarm after someone has been in the water for 1.5 s and keeps it on through splashes and dives; logs who entered and left, saves a snapshot and beeps on the local PC.
- Reads RTSP, HTTP or UDP cameras, a local webcam or a video file.

It does **not** yet tell adults from children, raise a separate alert when someone stays under water, or send the alarm anywhere but the local PC (a Home Assistant webhook is next). Swimmers seen from straight above or far away, only 10 to 20 pixels tall, are missed; mount the camera high and at an angle.

| Walking on the deck: no alarm | A dog jumps in: alarm, labeled as a dog |
| --- | --- |
| ![A man walks along the deck and stops at the pool edge; the zone stays cyan and the status reads pool clear](docs/media/deck-no-alarm.gif) | ![A brown dog runs across the deck and jumps into the pool; the zone turns red and the box is labeled dog](docs/media/dog-jumps-in.gif) |
| **Real footage, overhead: a swimmer triggers the alarm** | **Splashing waterfall over an empty pool: no alarm** |
| ![Overhead view of a home pool: a person dives in and swims; the alarm is on](docs/media/real-overhead-dive.gif) | ![An empty pool with a waterfall splashing into it; the status stays pool clear](docs/media/real-waterfall-no-alarm.gif) |

**Compared with what you may already have.** [Frigate](https://frigate.video/) and other NVRs with zones can already flag a person inside a polygon; if that is enough for you, use them. PoolGuard is narrower: it decides "in the water" from where the body meets the floor or the waterline instead of the box overlapping the zone, keeps the alarm on while a diver is hidden by the splash, and ships a test harness with ground truth, degraded conditions and a live-camera test so every change to that logic is measured. Commercial pool alarms (wave sensors in the water, wristbands) do not need a camera and are certified; PoolGuard is neither.

On-screen labels are in Portuguese: *PISCINA LIVRE* means pool clear, *ZONA OCUPADA* someone just entered, *ALARME: PISCINA OCUPADA* alarm.

## Results

Latest run, `yolo26s` on a desktop CPU, 8 analyzed frames per second. The method and full tables are in [docs/testing.md](docs/testing.md).

| Test | Result |
| --- | --- |
| 18 scenarios with ground truth (real stock footage + two synthetic videos) | 13/17 pass, no false alarm; the 4 failures are swimmers too small to detect |
| Robustness: 8 scenarios × original, dusk, infrared night, noise, blur, heavy compression, rain, low resolution, 3 fps | 70/72 pass, no false alarm; a swimming dog is missed under infrared night and heavy compression |
| Live: synthetic scene streamed over UDP through a simulated IP camera | PASS, 11.5 frames analyzed per second, frame-to-decision latency p95 141 ms |

## Quick start

Requires Python 3.12, [uv](https://docs.astral.sh/uv/) and [ffmpeg](https://ffmpeg.org/) on the `PATH`. The first run downloads the YOLO weights (about 20 MB) and the scenario videos it needs.

```bash
git clone https://github.com/luangrezende/pool-monitoring-ai-python.git
cd pool-monitoring-ai-python
uv sync
uv run poolguard demo --scenario synth-backyard-episodes
```

A window opens with the annotated video and the alarm beeps; press `q` to close it, add `--no-sound` to mute it. On Windows, `run.cmd` does the same in one step. Every scenario id is listed in [`sim/scenarios.json`](sim/scenarios.json).

## Use it with a real camera

```bash
uv run poolguard zone --source "rtsp://user:pass@192.168.1.20:554/stream1" --out zone.json   # click the water outline, Enter to save
uv run poolguard watch --source "rtsp://user:pass@192.168.1.20:554/stream1" --zone zone.json
```

Draw the polygon over the water only. Events go to the console and to `out/watch-*/events.jsonl`, with a snapshot of every entry and alarm. `--device 0` runs the detector on an NVIDIA GPU; `--model yolo26m.pt` trades speed for accuracy.

## Commands

| Command | What it does |
| --- | --- |
| `poolguard sim [--only ID ...] [--record] [--perturb noise]` | Runs the scenarios and writes a PASS/FAIL report to `out/sim-*/report.md` |
| `poolguard robustness` | Scenario × degradation matrix |
| `poolguard live-test --scenario ID` | Streams a scenario through the simulated camera and grades it against its ground truth, with latency |
| `poolguard demo --scenario ID` | Simulated camera plus the live monitor window |
| `poolguard camera --scenario ID --port 5600` | Only the simulated camera: H.264 over UDP in real time |
| `poolguard watch --source URL --zone zone.json` | Monitors a camera, device index or file |
| `poolguard zone --source URL --out zone.json` | Draws the pool outline on a camera frame |
| `poolguard fetch` | Downloads every scenario video |
| `poolguard candidates "backyard pool" ...` | Searches Pixabay (`PIXABAY_API_KEY`) and keeps the clips whose camera does not move |
| `poolguard synth --board FILE` | Builds a synthetic scene from a storyboard ([docs/synthetic-video.md](docs/synthetic-video.md)) |

Run them with `uv run`. Detector options on `sim`, `robustness`, `live-test`, `demo` and `watch`: `--model`, `--device`, `--imgsz`, `--conf`, `--lift`, `--dwell`, `--clear`. Command help and console messages are in Portuguese.

## Documentation

- [How it decides](docs/architecture.md): pipeline, zone test, alarm state machine and the measurements behind each default.
- [Testing](docs/testing.md): scenarios, ground truth, robustness matrix, live test and every known failure.
- [Synthetic footage](docs/synthetic-video.md): how the main test scene was generated, what went wrong and how to rebuild it.
- [Roadmap and open issues](docs/PENDENCIAS.md) (in Portuguese).

## License and credits

Code: MIT, see [LICENSE](LICENSE). PoolGuard depends on [Ultralytics](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0: shipping a product built on it requires complying with AGPL-3.0 or an Ultralytics Enterprise license.

Scenario footage: [Mixkit](https://mixkit.co/license/#videoFree) and [Pixabay](https://pixabay.com/service/license-summary/) videos are downloaded on demand from their sources and never committed. The synthetic videos in `sim/synthetic/` were generated with ElevenLabs (Seedream 5.5 and Gemini Omni Flash 1.2) for this project.
