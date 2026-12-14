# Computer Vision — Project Report

**Evidence in this category:** 3 project(s), 18 embedded screenshot(s), 3 MP4 demo video(s), plus source code, result data, and reproduction notes. A completed evidence package means the stated experiment and its records are present; it does not imply broad generalization or robust real-world performance.

## Skills demonstrated

Object detection and multi-object tracking, promptable SAM 2 segmentation, RGB-D point-cloud processing, and pose visualization with measured runtime and explicit data limitations.

## YOLO11n Detection and ByteTrack

**Execution mode:** Pretrained Model Inference.  
**Software / models:** Ultralytics 8.4.227, YOLO11n, ByteTrack, OpenCV 5.1.0.95, PyTorch 2.11.0+cu130.

### What was run

The first 22 seconds of the OpenCV vtest sample were decoded frame by frame. YOLO11n detects objects, ByteTrack associates detections across frames, and the resulting IDs, labels and scores are overlaid on the video. Displayed throughput times the tracking call after warmup.

### Results

All 220 frames had tracks. The run produced 19 distinct track IDs and averaged 75.78 tracking calls/s for a 10 fps source.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `frames` | 220 |
| `tracked_frames` | 220 |
| `duration_s` | 22 |
| `track_calls_per_second` | 75.7785 |
| `source_fps` | 10 |
| `distinct_track_ids` | 19 |

**Limitations:** No identity ground truth was used, so distinct tracker IDs are not an accuracy, unique-person, or ID-switch metric. Throughput excludes source decode, rendering and encoding. The public sample was processed locally on the workstation.

### Screenshots

![Unannotated first frame from the public OpenCV sample.](yolo-bytetrack/media/screenshots/0000-input-frame.png)

<sub>Unannotated first frame from the public OpenCV sample.</sub>

![Annotated replay frame 1 shows the recorded track IDs, class labels and scores.](yolo-bytetrack/media/screenshots/0001-tracked-frame.png)

<sub>Annotated replay frame 1 shows the recorded track IDs, class labels and scores.</sub>

### Demo video

[![Open YOLO11n Detection and ByteTrack demo video](yolo-bytetrack/media/screenshots/0000-input-frame.png)](yolo-bytetrack/media/demo.mp4)

[Open or download the MP4 demo](yolo-bytetrack/media/demo.mp4)

**Project files:** [README](yolo-bytetrack/README.md) · [Technical notes](yolo-bytetrack/technical-notes.md) · [Source code](yolo-bytetrack/src) · [Project metadata](yolo-bytetrack/project.json) · [Raw metrics](yolo-bytetrack/metrics.json).

## SAM 2.1 Point-Prompt Image Segmentation

**Execution mode:** Pretrained Model Inference / Simulation.  
**Software / models:** Python 3.12.3, PyTorch 2.7.1+cu128, torchvision 0.22.1+cu128, SAM 2.1 Hiera Base+, CUDA 12.8, Pillow, NumPy, Matplotlib.

### What was run

Custom inference and media scripts call the official SAM2ImagePredictor. The image embedding is computed once. Two prompt sets are evaluated; the highest-scoring mask proposal from the positive/negative prompt set is exported as a binary and alpha mask.

### Results

Ran official pretrained SAM 2.1 Hiera Base+ on a portfolio-generated CARLA frame; four point prompts yielded a vehicle mask in 84 ms after encoding.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `peak_allocated_vram_mib` | 806.5991 |
| `mask_coverage_fraction` | 0.0756 |
| `image_height_px` | 1080 |
| `selected_mask_index` | 0 |
| `selected_score` | 0.8785 |
| `mask_pixels` | 156841 |
| `image_embedding_seconds` | 0.207 |
| `prompt_inference_seconds` | 0.0839 |

**Limitations:** Single frame and one foreground vehicle; no generalization study.; User-style points are fixed pixel coordinates in the script, not live GUI input.; Demo is a replay of saved inference panels, not a live screen recording.; No ground-truth labels were used; no IoU/Dice accuracy claim.; System-level GPU used memory varies with unrelated processes; only this process allocated 806.6 MiB peak in the measured run.

### Result charts

![SAM 2.1 Point-Prompt Image Segmentation: inference performance](segment-anything/media/charts/inference-performance.png)

<sub>inference performance</sub>

### Screenshots

![Actual point-prompt result with two positive and two negative image-coordinate prompts.](segment-anything/media/screenshots/03-positive-negative-prompts.png)

<sub>Actual point-prompt result with two positive and two negative image-coordinate prompts.</sub>

![Lossless binary output mask rendered as a standalone result visualization.](segment-anything/media/screenshots/05-binary-mask-output.png)

<sub>Lossless binary output mask rendered as a standalone result visualization.</sub>

### Demo video

[![Open SAM 2.1 Point-Prompt Image Segmentation demo video](segment-anything/media/screenshots/03-positive-negative-prompts.png)](segment-anything/media/demo.mp4)

[Open or download the MP4 demo](segment-anything/media/demo.mp4)

**Project files:** [README](segment-anything/README.md) · [Technical notes](segment-anything/technical-notes.md) · [Source code](segment-anything/src) · [Project metadata](segment-anything/project.json) · [Raw metrics](segment-anything/metrics.json).

## RGB-D Point Cloud & Planar Pose Estimation

**Execution mode:** Custom Implementation; Simulation Data Processing; Synthetic Dataset Evaluation.  
**Software / models:** Python 3.12.16, Open3D 0.19.0, NumPy 2.3.1, Pillow 12.3.0, Matplotlib 3.10.8.

### What was run

Open3D point-cloud geometry, sphere least-squares fitting, oriented bounding box centers constrained by known object height, and top-face minimum-area rectangle for cube yaw.

### Results

Processed Isaac Sim RGB-D captures into Open3D point clouds and estimated planar object poses across 33 held-out object instances.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `position_error_m.mean` | 0.0611 |
| `cube_yaw_error_mod_90_deg.mean` | 0.2946 |
| `per_object.cube.mean_position_error_m` | 0.0873 |
| `per_object.sphere.mean_position_error_m` | 0.007785 |
| `per_object.cylinder.mean_position_error_m` | 0.0882 |
| `calibration_frame` | 0 |
| `position_error_m.median` | 0.0793 |
| `position_error_m.p90` | 0.1033 |

**Limitations:** Estimated intrinsics are calibrated from one known-size sphere; principal point and square pixels are assumed.; This is a small synthetic dataset from one viewpoint, not a generalization benchmark.; Pose is planar with roll and pitch constrained; yaw of sphere and cylinder is unobservable.; Source frames are randomized still captures. Demo video is a static montage of result panels, not a live capture.

### Result charts

![RGB-D Point Cloud & Planar Pose Estimation: depth point cloud](rgbd-6d-pose/media/charts/depth-point-cloud.png)

<sub>depth point cloud</sub>

![RGB-D Point Cloud & Planar Pose Estimation: position error by class](rgbd-6d-pose/media/charts/position-error-by-class.png)

<sub>position error by class</sub>

### Screenshots

![Axial-depth conversion and Open3D point-cloud result.](rgbd-6d-pose/media/screenshots/03-radial-depth-point-cloud.png)

<sub>Axial-depth conversion and Open3D point-cloud result.</sub>

![Held-out planar center estimates compared with scene ground truth.](rgbd-6d-pose/media/screenshots/04-heldout-center-errors.png)

<sub>Held-out planar center estimates compared with scene ground truth.</sub>

### Demo video

[![Open RGB-D Point Cloud & Planar Pose Estimation demo video](rgbd-6d-pose/media/screenshots/03-radial-depth-point-cloud.png)](rgbd-6d-pose/media/demo.mp4)

[Open or download the MP4 demo](rgbd-6d-pose/media/demo.mp4)

**Project files:** [README](rgbd-6d-pose/README.md) · [Technical notes](rgbd-6d-pose/technical-notes.md) · [Source code](rgbd-6d-pose/src) · [Project metadata](rgbd-6d-pose/project.json) · [Raw metrics](rgbd-6d-pose/metrics.json).

---

Results are tied to the stated implementation mode and test scope. Simulation, public-dataset replay, pretrained inference, fine-tuning, and training from scratch are distinct claims; use the project documentation and source records to interpret each one.
