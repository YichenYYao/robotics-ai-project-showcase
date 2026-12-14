# CARLA Autonomous Driving — Project Report

**Evidence in this category:** 3 project(s), 21 embedded screenshot(s), 3 MP4 demo video(s), plus source code, result data, and reproduction notes. A completed evidence package means the stated experiment and its records are present; it does not imply broad generalization or robust real-world performance.

## Skills demonstrated

CARLA scenario execution, camera perception with pretrained YOLO and ByteTrack, lane-centering control, A* waypoint planning, collision logging, and trajectory analysis.

## CARLA Autonomous Lane Following

**Execution mode:** Custom Implementation / Simulation.  
**Software / models:** CARLA 0.9.15, Python 3.10, FFmpeg 6.1.1.

### What was run

CARLA runs synchronously at a 50 ms tick. A waypoint lookahead guides steering, and proportional speed feedback selects throttle or brake. The chase camera is simulator output, recorded in sync with control and resized to 1080p.

### Results

A 15-second Town10HD_Opt rollout traveled 47.16 m with zero collision events, 1.48 cm RMS lane-center error and 3.68 cm maximum absolute error.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `frames` | 300 |
| `distance_m` | 47.1597 |
| `rms_lane_center_error_m` | 0.0148 |
| `max_abs_lane_center_error_m` | 0.0368 |
| `collision_events` | 0 |

**Limitations:** Single non-junction route without other traffic. Lane reference comes from the simulator map. Earlier failed independent trials are retained under runs/.

### Result charts

![CARLA Autonomous Lane Following: lateral error](lane-tracking/media/charts/lateral-error.png)

<sub>lateral error</sub>

![CARLA Autonomous Lane Following: route](lane-tracking/media/charts/route.png)

<sub>route</sub>

### Screenshots

![Early closed-loop tracking along the simulator lane.](lane-tracking/media/screenshots/02-frame-0065.png)

<sub>Early closed-loop tracking along the simulator lane.</sub>

![The vehicle follows the mapped lane mid-run.](lane-tracking/media/screenshots/03-frame-0119.png)

<sub>The vehicle follows the mapped lane mid-run.</sub>

### Demo video

[![Open CARLA Autonomous Lane Following demo video](lane-tracking/media/screenshots/02-frame-0065.png)](lane-tracking/media/demo.mp4)

[Open or download the MP4 demo](lane-tracking/media/demo.mp4)

**Project files:** [README](lane-tracking/README.md) · [Technical notes](lane-tracking/technical-notes.md) · [Source code](lane-tracking/src) · [Project metadata](lane-tracking/project.json) · [Raw metrics](lane-tracking/metrics.json).

## CARLA Driving Perception with YOLO11n and ByteTrack

**Execution mode:** Open-source Simulation / Pretrained Model Inference / Multi-object Tracking.  
**Software / models:** CARLA 0.9.15, Python 3.10.22 (CARLA API), Python 3.12.3 (inference), PyTorch 2.11.0+cu130, CUDA 13.0, Ultralytics 8.4.227, YOLO11n COCO pretrained checkpoint, ByteTrack, OpenCV 5.1.0, FFmpeg 6.1.1, NVIDIA GeForce RTX 3090.

### What was run

Synchronous 20 Hz CARLA RGB sensor capture at 1280×720. Ten Traffic Manager vehicles were spawned. A separate project-scoped Python inference environment replayed the H.264 sensor video through pretrained YOLO11n at image size 640 and confidence 0.18, then tracked frame detections with ByteTrack.

### Results

CARLA recorded a 12-second Town10HD_Opt RGB sensor run (240 frames at 20 Hz) with ten Traffic Manager vehicles. Pretrained YOLO11n + ByteTrack processed every frame on an RTX 3090 at 47.12 pipeline frames/s, producing 225 prediction rows and 19 clip-local tracker IDs. No ground-truth accuracy is claimed.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `capture.ego_frames` | 240 |
| `perception.input_frames` | 240 |
| `perception.processed_frames` | 240 |
| `perception.frame_height` | 720 |
| `perception.class_detection_counts.traffic light` | 71 |
| `perception.class_detection_counts.person` | 81 |
| `perception.class_detection_counts.car` | 25 |
| `perception.class_detection_counts.motorcycle` | 48 |

**Limitations:** No ground-truth labels; detector output may contain false positives and overlapping classifications. One short 12-second Town10HD_Opt run; 19 ByteTrack IDs are clip-local, not CARLA actor IDs. Pretrained model, no custom training. Native CARLA Python cleanup aborted after writing all results; source includes a later unverified cleanup change. No peak VRAM metric. Demo appends a 5-second results card to the 12-second annotated recording; simulator capture is not live hardware footage.

### Result charts

![CARLA Driving Perception with YOLO11n and ByteTrack: detections by class](driving-perception/media/charts/detections-by-class.png)

<sub>detections by class</sub>

![CARLA Driving Perception with YOLO11n and ByteTrack: detections over time](driving-perception/media/charts/detections-over-time.png)

<sub>detections over time</sub>

### Screenshots

![Run summary: 240 frames, ten traffic actors, 19 track IDs, and 47.12 frames/s measured processing rate.](driving-perception/media/screenshots/07-performance-summary.png)

<sub>Run summary: 240 frames, ten traffic actors, 19 track IDs, and 47.12 frames/s measured processing rate.</sub>

![Original CARLA RGB camera view captured in Town10HD_Opt during the 12-second simulation. Ten traffic vehicles were spawned.](driving-perception/media/screenshots/01-carla-camera.png)

<sub>Original CARLA RGB camera view captured in Town10HD_Opt during the 12-second simulation. Ten traffic vehicles were spawned.</sub>

### Demo video

[![Open CARLA Driving Perception with YOLO11n and ByteTrack demo video](driving-perception/media/screenshots/07-performance-summary.png)](driving-perception/media/demo.mp4)

[Open or download the MP4 demo](driving-perception/media/demo.mp4)

**Project files:** [README](driving-perception/README.md) · [Technical notes](driving-perception/technical-notes.md) · [Source code](driving-perception/src) · [Project metadata](driving-perception/project.json) · [Raw metrics](driving-perception/metrics.json).

## CARLA A* Route Planning and Navigation

**Execution mode:** Custom Implementation / Simulation.  
**Software / models:** CARLA 0.9.15, Python, A*, Synchronous simulation.

### What was run

A* searches 2 m CARLA driving-waypoint successors with Euclidean distance heuristic. A lookahead controller follows the route; CARLA sensor frames are synchronized with 20 Hz state samples.

### Results

A* planned a 67.18 m Town10HD_Opt route; the simulated vehicle reached within 3.80 m of the goal with zero collision events.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `finalGoalDistanceM` | 3.7976 |
| `meanSpeedMps` | 4.7953 |
| `meanDistanceToLaneCenterM` | 0.6374 |
| `actualTravelDistanceM` | 58.8198 |
| `frames` | 246 |
| `maximumDistanceToLaneCenterM` | 2.5702 |
| `plannedRouteLengthM` | 67.1847 |
| `goalToleranceM` | 4 |

**Limitations:** Simulation only; no real-vehicle validation.; One successful route in Town10HD_Opt, with no dynamic traffic participants.; The route graph comes from CARLA map waypoints rather than sensor-built mapping.; An initial 1.08 km route attempt did not reach its goal within 45 s; it is preserved separately as runs/route-astar-01.

### Result charts

![CARLA A* Route Planning and Navigation: 01 astar route vs vehicle trace](route-planning/media/charts/01-astar-route-vs-vehicle-trace.png)

<sub>01 astar route vs vehicle trace</sub>

![CARLA A* Route Planning and Navigation: 02 state and control](route-planning/media/charts/02-state-and-control.png)

<sub>02 state and control</sub>

### Screenshots

![Planned path compared with measured vehicle positions; completion, final goal distance, route length, collision count and recorded frame count are read from the real run data.](route-planning/media/screenshots/08-route-planning-result-1920.png)

<sub>Planned path compared with measured vehicle positions; completion, final goal distance, route length, collision count and recorded frame count are read from the real run data.</sub>

![Actual synchronized RGB output from the CARLA vehicle camera during the planned route; frame sampled from the simulator recording.](route-planning/media/screenshots/01-carla-route-camera-01.png)

<sub>Actual synchronized RGB output from the CARLA vehicle camera during the planned route; frame sampled from the simulator recording.</sub>

### Demo video

[![Open CARLA A* Route Planning and Navigation demo video](route-planning/media/screenshots/08-route-planning-result-1920.png)](route-planning/media/demo.mp4)

[Open or download the MP4 demo](route-planning/media/demo.mp4)

**Project files:** [README](route-planning/README.md) · [Technical notes](route-planning/technical-notes.md) · [Source code](route-planning/src) · [Project metadata](route-planning/project.json) · [Raw metrics](route-planning/metrics.json).

---

Results are tied to the stated implementation mode and test scope. Simulation, public-dataset replay, pretrained inference, fine-tuning, and training from scratch are distinct claims; use the project documentation and source records to interpret each one.
