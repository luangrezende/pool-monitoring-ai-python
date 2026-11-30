# Testing

PoolGuard is tested at four levels, from pure logic to a live camera stream. Every number below comes from one run on a desktop CPU (Ryzen 7 7800X3D) with the defaults: `yolo26s.pt`, input size 960, confidence 0.30, 8 analyzed frames per second.

| Level | Command | What it proves |
| --- | --- | --- |
| Unit | `uv run pytest` | Zone geometry, the alarm state machine, scenario grading, synthetic-video assembly, degradations, recording timing (52 tests) |
| Scenarios | `uv run poolguard sim` | The full chain on recorded footage, graded against ground truth |
| Robustness | `uv run poolguard robustness` | The same scenarios under degraded image conditions |
| Live | `uv run poolguard live-test` | Real-time decode of an H.264 stream from a simulated IP camera, with latency |

## Scenarios and ground truth

[`sim/scenarios.json`](../sim/scenarios.json) lists 18 scenes. Each has the pool polygon and an expectation:

- `alarm`: the alarm must fire (optionally not before `expect_after_s`, so walking on the deck before the jump cannot count).
- `no_alarm`: the alarm must never fire.
- `observe`: reported, not graded. Used where the right answer is a product decision, such as a person sitting on the edge with the feet in the water.
- `timeline`: a long video graded segment by segment. An `alarm` segment passes when the alarm is on at some point inside it; a `no_alarm` segment right after someone left only counts once the 5 s clear period is over, because the alarm is designed to linger that long.

Only scenes with a fixed camera are accepted. Camera motion is measured as the median phase-correlation shift against the first frame ([`camera_motion.py`](../poolguard/camera_motion.py)); a drone or crane shot that drifts tens of pixels would make a fixed polygon meaningless.

Latest run:

| Scenario | Scene | Expected | Result |
| --- | --- | --- | --- |
| `synth-backyard-episodes` | Synthetic, wall camera at 45°: deck walk, dive, edge sit, dog | per segment | PASS, 3/3 segments |
| `synth-backyard-day` | Synthetic, 72 s chained version | per segment | PASS, 6/6 segments |
| `overhead-dive-home-pool` | Real, overhead home pool: walks off the deck and dives | alarm after the dive | PASS, alarm at 3.1 s |
| `float-infinity-pool` | Real, person on a float | alarm | PASS |
| `person-in-water-close` | Real, person in the water near the camera | alarm | PASS |
| `jump-water-level` | Real, camera at water level, three people jump | alarm | PASS |
| `deck-walk` | Real, high camera, group walks on the deck | no alarm | PASS |
| `empty-garden-pool` | Real, empty pool in the sun | no alarm | PASS |
| `empty-reflections` | Real, strong reflections of loungers and curtains | no alarm | PASS |
| `empty-resort-reflections` | Real, reflections of curtains and plants | no alarm | PASS |
| `empty-waterfall` | Real, waterfall splashing into an empty pool | no alarm | PASS |
| `empty-infinity` | Real, empty infinity pool under trees | no alarm | PASS |
| `empty-night` | Real, empty pool at dusk with lights | no alarm | PASS |
| `kids-on-edge` | Real, two kids sitting on the far edge | observe | alarm at 1.6 s |
| `garden-pool-overhead` | Real, overhead, swimmers 10 to 20 px tall | alarm | **FAIL** |
| `crowded-overhead` | Real, overhead, crowded public pool | alarm | **FAIL** |
| `overhead-lap-pool` | Real, overhead lap pool | alarm | **FAIL** |
| `far-swimmer` | Real, distant swimmer, only the head visible | alarm | **FAIL** |

**13/17 graded scenarios pass and no scene raises a false alarm.** All four failures are the same limit: the COCO-trained detector does not see swimmers that small. On `garden-pool-overhead` the best person confidence is 0.22 with `yolo26s` at 960 px and 0.43 with `yolo26m` at 1920 px (0.9 s per frame), so tuning thresholds does not fix it; a model fine-tuned on pool footage would.

## Robustness

Every degradation is deterministic, so the same frame always gets the same noise or rain ([`perturb.py`](../poolguard/perturb.py)).

![The same frame of a man swimming under eight conditions; the swimmer is boxed in every tile except infrared night](media/robustness-grid.jpg)

| Scenario | original | dusk | infrared night | noise | blur | heavy compression | rain | low resolution | 3 fps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| person-in-water-close | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| float-infinity-pool | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| overhead-dive-home-pool | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| synth-backyard-episodes | PASS | PASS | **2/3** | PASS | PASS | **2/3** | PASS | PASS | PASS |
| empty-reflections | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| empty-night | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| empty-waterfall | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| empty-resort-reflections | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |

**70/72 cells pass, and no condition creates a false alarm on the four empty pools.** The still above is a single frame: under infrared night the swimmer is missed on that frame, but other frames of the segment catch him and the segment passes. The two failing cells are the dog: swimming seen from above, the detector calls it an airplane (0.80) under infrared night and a person, bench or umbrella under heavy compression. Accepting "any object in the water" would hide that, at the price of false alarms from floats and leaves, so it is left as a known gap.

## Live

`poolguard live-test` plays the scenario once through the simulated camera (ffmpeg, H.264 over MPEG-TS/UDP, real time) and runs the monitor on the stream with a clock aligned to the video, then grades it against the same ground truth.

On `synth-backyard-episodes`, with nothing else using the CPU:

- PASS on every graded segment.
- 11.5 analyzed frames per second (691 frames in 60 s).
- Frame-to-decision latency: p50 94 ms, p95 141 ms.
- Alarm about 2.5 s after the man's dive and about 2.8 s after the dog's jump (1.5 s of that is the intended dwell time).

With another inference job sharing the CPU, the same test still passed at 5.3 frames per second with p95 328 ms; analysis rate, not correctness, is what degrades first.

## Reproducing

```bash
uv sync
uv run pytest
uv run poolguard sim --record          # report and annotated videos in out/sim-*/
uv run poolguard robustness            # about 25 minutes on a desktop CPU
uv run poolguard live-test --scenario synth-backyard-episodes
```

Reports are Markdown files under `out/`. The scenario videos are downloaded on first use; the synthetic ones are in [`sim/synthetic/`](../sim/synthetic/).
