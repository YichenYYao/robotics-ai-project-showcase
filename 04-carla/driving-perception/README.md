# CARLA RGB Perception with YOLO11n and ByteTrack

## Overview

This project records a real RGB camera sensor from CARLA 0.9.15 in `Town10HD_Opt`, then runs a pretrained Ultralytics YOLO11n detector and ByteTrack on the saved frames. The simulation recorded 240 frames at 20 Hz over 12 seconds and spawned 10 Traffic Manager vehicles. The 3090 completed the detector/annotation pipeline in 5.09 seconds (47.12 processed frames/s).

The project demonstrates a camera-to-detections pipeline and preserves each detection, class, confidence, bounding box and tracker ID. It uses a pretrained model; it does not train or fine-tune YOLO.

## Technical Objectives

- Capture an RGB stream and actor telemetry from a CARLA simulation.
- Run object detection and multi-object tracking on the actual saved camera stream.
- Export annotated video, selected frames, per-frame detections and actor trajectories.
- Measure throughput while documenting that no ground-truth accuracy evaluation was performed.

## Technology Stack

CARLA 0.9.15, CARLA Python API 0.9.15, Python 3.10.22 for simulation capture, Python 3.12.3 for inference, PyTorch 2.11.0+cu130, CUDA runtime 13.0, Ultralytics 8.4.227, OpenCV 5.1.0, FFmpeg, NVIDIA GeForce RTX 3090.

## System Architecture

`CARLA world + Traffic Manager → RGB camera sensor (1280×720, 20 Hz) → H.264 camera recording + pose/actor CSV → YOLO11n pretrained COCO detector → ByteTrack association → H.264 annotated video + JSONL/CSV detections → charts and website assets`.

The recording and perception inference use separate processes. The detector replays the saved simulator video, which makes the perception run reproducible without leaving a CARLA server running.

## Algorithm Explanation

YOLO11n predicts COCO classes, confidence values and axis-aligned image-space boxes at 640-pixel inference size. ByteTrack associates detections across frames using motion and overlap cues, retaining clip-local IDs. The input confidence threshold was 0.18. CARLA Traffic Manager controls the ego and ten traffic vehicles; this project does not implement a custom driving policy.

## Implementation Details

- `src/capture_carla.py` configures synchronous 50 ms simulation ticks, starts the RGB sensor, encodes camera frames and saves ego/traffic telemetry.
- `src/run_perception.py` calls `YOLO.track(..., tracker="bytetrack.yaml")`, writes annotated H.264 output, and records per-frame detections as JSONL and CSV.
- `src/render_media.py` turns saved output into screenshot panels and charts. It does not fabricate detection or speed values.
- `runs/carla-perception-01/capture_carla_executed.py` preserves the exact capture script used for this run; `src/capture_carla.py` includes a later safer cleanup path for future reproductions.
- `runs/carla-perception-01/ego-trajectory.csv` uses CARLA world coordinates in meters and yaw in degrees. `traffic-actors.csv` stores actor positions/speeds in the same frame.

## Experimental Setup and Results

The workstation ran CARLA on the RTX 3090 using a project-scoped RPC port. The camera captured 240 frames at 1280×720 and 20 Hz over 12 seconds. Ten traffic vehicles produced 2,400 actor observations. YOLO11n + ByteTrack processed all 240 frames in 5.093 seconds, for a measured pipeline rate of 47.12 frames/s. The output contains 225 per-frame detection rows and 19 clip-local tracker IDs; predicted class rows were 81 person, 71 traffic-light, 48 motorcycle and 25 car. These are model predictions, not verified object counts. There are no labeled ground-truth boxes, so precision, recall and mAP are not reported.

The capture wrote the camera video, all 240 ego states, all traffic-actor observations, six sampled camera frames and capture metrics. The Python process then aborted in native CARLA actor cleanup with “trying to operate on a destroyed actor”; this happened after all result files were written. The exact log is retained. A revised server-side cleanup implementation is now in `src/capture_carla.py`; it was not exercised in this recorded run. The CARLA server was stopped by its own bounded process group after capture.

The 17-second H.264 demo consists of the 12-second annotated output followed by a 5-second measured-results card. The camera recording is a saved simulation replay, not live hardware footage. Screenshot panels are 1920×1080 presentation exports; the native RGB sensor was 1280×720.

## Limitations

- COCO-pretrained YOLO11n is used without fine-tuning; this is not a custom autonomous-driving perception model.
- Short single-map simulation replay; no real-world camera data or ground-truth labels.
- The 19 tracker IDs are clip-local and do not identify simulator actor IDs.
- Some overlapping predictions (for example person/motorcycle on the same small image region) may be false positives; the project reports predictions without claiming accuracy.
- The capture process had a post-save native cleanup abort; the failure log is preserved and the cleanup code was revised after the run.
- No peak VRAM measurement was captured; no VRAM value is reported.

## Installation

See [reproduction.md](reproduction.md). The workstation uses a project-scoped Python 3.12 detector environment and its existing CARLA Python 3.10 environment. The CARLA simulator, pretrained checkpoint and CUDA packages are not bundled in this project.

## References and Attribution

- CARLA 0.9.15 simulator and Traffic Manager: <https://github.com/carla-simulator/carla/releases/tag/0.9.15>.
- CARLA source and asset licenses: <https://github.com/carla-simulator/carla> (CARLA-specific code: MIT; CARLA assets: CC-BY).
- Ultralytics tracking and ByteTrack configuration: <https://docs.ultralytics.com/modes/track>.
- YOLO11 model documentation and licensing: <https://docs.ultralytics.com/models/yolo11> (YOLO11 models are available under AGPL-3.0 and Enterprise terms).
- The `yolo11n.pt` checkpoint is a pretrained COCO model from the Ultralytics release; its SHA-256 is recorded in `environment.json`. The checkpoint is not copied into the web export.
- Project scripts were written for this experiment. Upstream simulator/model attribution and applicable license terms are retained here; see `sources.md` before redistribution.
