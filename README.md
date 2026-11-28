# Pool Monitoring System

Pool monitoring system with object detection using YOLOv8.

## Installation

```bash
pip install -r requirements.txt
```

## Structure

```
detect_pool.py           # Main application
modules/
  config_manager.py      # Configuration management
  pool_boundary.py       # Pool area definition
  point_selector.py      # Interactive point selection
  object_detector.py     # YOLOv8 detection
config.json              # Application configuration (copy of config.example.json)
config.example.json      # Configuration template
pool_config.json         # Pool coordinates (auto-generated)
```

## Usage

1. Copy `config.example.json` to `config.json` and set `video.path`
2. Run: `python detect_pool.py`
3. First run - select pool boundary points:
   - Click to add points
   - Drag to move
   - Right-click to remove
   - Enter to save (minimum 3 points)
4. Next runs - press 'c' to reconfigure or any key to use saved config

Keys during monitoring:
- `q` - Quit
- `d` - Toggle detection

## Configuration

Copy `config.example.json` to `config.json` and edit it. `config.json` is listed in `.gitignore`, so your local copy is not committed:

```bash
cp config.example.json config.json   # Windows: copy config.example.json config.json
```

All settings live in `config.json`. There are no default values: a missing key raises a `KeyError` naming it.

### Parameters

All keys in `config.example.json`:

| Section / key | Meaning |
| --- | --- |
| `video.path` | Video file to monitor (it loops when it ends) |
| `video.display_window_name` | Title of the monitoring window |
| `pool_boundary.min_points` / `max_points` | Minimum / maximum points for the pool polygon |
| `pool_boundary.line_color` | Polygon color, `[B, G, R]` (OpenCV order) |
| `pool_boundary.line_thickness` | Polygon line thickness in pixels |
| `point_selector.point_radius` | Radius of each point in the selector |
| `point_selector.hover_radius` | Distance at which the mouse picks a point |
| `point_selector.window_name` | Title of the point selection window |
| `object_detection.enabled` | Turns YOLOv8 detection on or off |
| `object_detection.model_size` | YOLOv8 size, loaded as `yolov8<size>.pt` (`n`, `s`, `m`, `l`, `x`) |
| `object_detection.confidence_threshold` | Minimum confidence for any detection |
| `object_detection.person_confidence_threshold` | Minimum confidence to label a detected person as `PERSON`; below it the object is labeled `OBJECT` |
| `object_detection.skip_frames` | Run detection every N frames (higher = faster) |
| `object_detection.process_size` | Frame width used for detection; wider frames are scaled down (smaller = faster) |
| `object_detection.alert_delay_seconds` | Seconds the zone must be occupied before the alert |
| `object_detection.grace_period_seconds` | How long the alert persists after the last detection |
| `object_detection.min_detection_area_percent` / `max_detection_area_percent` | Detections whose box covers less / more than this percent of the frame are ignored |
| `object_detection.alert_box_color_in_pool` / `alert_box_color_outside` | Box color `[B, G, R]` for detections inside / outside the pool |
| `object_detection.alert_box_thickness_in_pool` / `alert_box_thickness_outside` | Box thickness for detections inside / outside the pool |
| `object_detection.messages.alert_person` / `alert_object` / `alert_both` | Alert text for a person, an object, or both in the pool |
| `object_detection.display.show_timer_on_boxes` | Show the time in zone on each box label |
| `object_detection.display.show_counter_before_alert` | Show a "Zone occupied" counter before the alert fires |
| `ui.resizable_windows` | Resizable windows (`WINDOW_NORMAL`) instead of fixed size |
| `ui.font_scale` / `ui.font_thickness` | Font of the detection on/off status text |
| `performance.video_frame_delay_ms` | Wait per frame in `cv2.waitKey` (controls playback speed) |
| `hotkeys.quit` | Key to quit |
| `hotkeys.toggle_detection` | Key to toggle detection |
| `hotkeys.reconfigure_boundary` | Key to redo the boundary when a saved one exists |

Keys present in the example file but not used by the code today: `ui.fps_display`, `ui.status_indicator_position` and `hotkeys.clear_points` (clearing points in the selector is fixed to `c`).

## How it Works

Detects objects and people using YOLOv8, checks if detection center is inside pool boundary, triggers alerts based on zone occupation time.

- Detection enters zone → timer starts
- Stays for `alert_delay_seconds` → alert triggers  
- Object leaves zone → alert persists for `grace_period_seconds`

Each tracked object maintains consistent classification (person vs object) throughout its lifetime to prevent alternation.

## License

MIT. See [LICENSE](LICENSE).
