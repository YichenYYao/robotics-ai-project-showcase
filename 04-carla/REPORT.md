# CARLA Autonomous Driving — Category Report

**Evidence package:** 3 completed project(s), 21 indexed screenshot(s), and 3 representative demo video(s). Completion means the source, results, documentation, and evidence were collected for the stated scope; it does not mean every learned policy achieved robust performance.

## Demonstrated capabilities

CARLA scenario execution, camera perception with pretrained YOLO and ByteTrack, lane-centering control, A* waypoint planning, collision logging, and trajectory analysis.

## Project records

### CARLA Autonomous Lane Following

- **Execution mode:** Custom Implementation / Simulation.
- **Technologies:** CARLA 0.9.15, Python 3.10, FFmpeg 6.1.1.
- **Implementation:** CARLA runs synchronously at a 50 ms tick. A waypoint lookahead guides steering, and proportional speed feedback selects throttle or brake. The chase camera is simulator output, recorded in sync with control and resized to 1080p.
- **Measured result:** A 15-second Town10HD_Opt rollout traveled 47.16 m with zero collision events, 1.48 cm RMS lane-center error and 3.68 cm maximum absolute error.
- **Limitations:** Single non-junction route without other traffic. Lane reference comes from the simulator map. Earlier failed independent trials are retained under runs/.
- **Evidence:** [README](lane-tracking/README.md) · [Technical notes](lane-tracking/technical-notes.md) · [Source code](lane-tracking/src) · [Metadata](lane-tracking/project.json) · [Metrics](lane-tracking/metrics.json) · [Demo video](lane-tracking/media/demo.mp4) · [Screenshots](lane-tracking/media/screenshots/).

### CARLA Driving Perception with YOLO11n and ByteTrack

- **Execution mode:** Open-source Simulation / Pretrained Model Inference / Multi-object Tracking.
- **Technologies:** CARLA 0.9.15, Python 3.10.22 (CARLA API), Python 3.12.3 (inference), PyTorch 2.11.0+cu130, CUDA 13.0, Ultralytics 8.4.227, YOLO11n COCO pretrained checkpoint, ByteTrack, OpenCV 5.1.0, FFmpeg 6.1.1.
- **Implementation:** Synchronous 20 Hz CARLA RGB sensor capture at 1280×720. Ten Traffic Manager vehicles were spawned. A separate project-scoped Python inference environment replayed the H.264 sensor video through pretrained YOLO11n at image size 640 and confidence 0.18, then tracked frame detections with ByteTrack.
- **Measured result:** CARLA recorded a 12-second Town10HD_Opt RGB sensor run (240 frames at 20 Hz) with ten Traffic Manager vehicles. Pretrained YOLO11n + ByteTrack processed every frame on an RTX 3090 at 47.12 pipeline frames/s, producing 225 prediction rows and 19 clip-local tracker IDs. No ground-truth accuracy is claimed.
- **Limitations:** No ground-truth labels; detector output may contain false positives and overlapping classifications. One short 12-second Town10HD_Opt run; 19 ByteTrack IDs are clip-local, not CARLA actor IDs. Pretrained model, no custom training. Native CARLA Python cleanup aborted after writing all results; source includes a later unverified cleanup change. No peak VRAM metric. Demo appends a 5-second results card to the 12-second annotated recording; simulator capture is not live hardware footage.
- **Evidence:** [README](driving-perception/README.md) · [Technical notes](driving-perception/technical-notes.md) · [Source code](driving-perception/src) · [Metadata](driving-perception/project.json) · [Metrics](driving-perception/metrics.json) · [Demo video](driving-perception/media/demo.mp4) · [Screenshots](driving-perception/media/screenshots/).

### CARLA A* Route Planning and Navigation

- **Execution mode:** Custom Implementation / Simulation.
- **Technologies:** CARLA 0.9.15, Python, A*, Synchronous simulation.
- **Implementation:** A* searches 2 m CARLA driving-waypoint successors with Euclidean distance heuristic. A lookahead controller follows the route; CARLA sensor frames are synchronized with 20 Hz state samples.
- **Measured result:** A* planned a 67.18 m Town10HD_Opt route; the simulated vehicle reached within 3.80 m of the goal with zero collision events.
- **Limitations:** Simulation only; no real-vehicle validation.; One successful route in Town10HD_Opt, with no dynamic traffic participants.; The route graph comes from CARLA map waypoints rather than sensor-built mapping.; An initial 1.08 km route attempt did not reach its goal within 45 s; it is preserved separately as runs/route-astar-01.
- **Evidence:** [README](route-planning/README.md) · [Technical notes](route-planning/technical-notes.md) · [Source code](route-planning/src) · [Metadata](route-planning/project.json) · [Metrics](route-planning/metrics.json) · [Demo video](route-planning/media/demo.mp4) · [Screenshots](route-planning/media/screenshots/).

## Reproduction and interpretation

Use the linked project README and `reproduction.md` for the exact commands and pinned dependencies. The project metadata records execution mode, environment, sources, and licensing notes. Pretrained inference, fine-tuning, open-source reproduction, and custom implementation are labeled separately; do not infer real-hardware validation from simulation results.
