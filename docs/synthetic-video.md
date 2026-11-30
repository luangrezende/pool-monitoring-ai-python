# Synthetic footage

Free stock footage of pools is shot for advertising: moving cameras, close-ups, people already in the water. None of it shows the one thing a home pool camera has to get right, a wall-mounted camera watching someone walk across the deck and get in. So the main test scene was generated.

The result is versioned in [`sim/synthetic/`](../sim/synthetic/) with its ground truth in [`sim/scenarios.json`](../sim/scenarios.json):

| Scenario | Length | How it was built |
| --- | --- | --- |
| `synth-backyard-episodes` | 60 s | Four 15 s episodes, every one starting from the same base image ([storyboard](../sim/storyboards/backyard-episodes.json)) |
| `synth-backyard-day` | 72 s | Nine 8 s clips, each starting from the last frame of the previous one ([storyboard](../sim/storyboards/backyard-day.json)) |

![Synthetic scene seen by PoolGuard: a man walks to the pool edge, dives in and the alarm turns on while he swims](media/hero-dive.gif)

## How it was generated

- Base image: a photorealistic still from a camera about 3 m high on the house wall, looking down at 45° over a backyard pool, generated with Seedream 5.5.
- Clips: Gemini Omni Flash 1.2 at 360p, 16:9, no audio, each clip given the base image as its start frame and a prompt from the storyboard. 360p is the resolution of many security cameras' sub-stream and costs about a third of 720p.
- Both models were used through the ElevenLabs Image & Video app. The ElevenLabs API exposes the same models but requires its Pro plan; on lower plans `poolguard synth --manual` walks through the storyboard step by step and `poolguard synth --import <file>` slots each download in. [`tools/elevenlabs_app_clip.js`](../tools/elevenlabs_app_clip.js) is the Playwright script that drove the web app for each clip.
- Cost of both videos together: about 19,300 ElevenLabs credits.

## What went wrong, and what the tool does about it

| Problem | Measurement | Fix in [`synth.py`](../poolguard/synth.py) |
| --- | --- | --- |
| Chaining clips through their last frame degrades every link | Background sharpness (variance of the Laplacian) fell from 1,202 in the first clip to 145 in the ninth | `"chain": false` in the storyboard: every clip starts from the sharp base image. Sharpness of the episodes video stays between 721 and 872 |
| The model re-renders the start frame slightly shifted, so the scene jumps at every cut | Up to about 60 px of drift after nine chained clips, although each clip on its own drifts less than 0.5 px | Each clip is registered onto the first one (ORB features + RANSAC similarity on the static background); drift after registration is at most 2 px |
| Filling the border uncovered by registration smears the edges | Visible stretched bands at the frame edges | The output is cropped to the area every clip covers and encoded once with x264 instead of going through an intermediate file |
| A clip with a small child alone at the pool edge was blocked by the generator's moderation | Generation refused, not charged | Not worked around; that segment uses an adult. Child scenes need real footage |

`poolguard synth --import` also measures camera motion on every imported clip and rejects one whose camera moved more than 4 px.

## Rebuilding

```bash
uv run poolguard synth --board sim/storyboards/backyard-episodes.json --manual   # next step: prompt and start frame
uv run poolguard synth --board sim/storyboards/backyard-episodes.json --import ~/Downloads/clip.mp4
```

With an ElevenLabs Pro key in `ELEVENLABS_API_KEY`, the API path generates everything under a credit cap and records every charge in a ledger, never paying twice for a clip that is already on disk:

```bash
uv run --group gen poolguard synth --board sim/storyboards/backyard-episodes.json          # plan only
uv run --group gen poolguard synth --board sim/storyboards/backyard-episodes.json --yes --budget 12000
```

The generated footage looks real but is not: water physics, splashes and bodies are plausible rather than measured. It complements recordings from the real camera; it does not replace them.
