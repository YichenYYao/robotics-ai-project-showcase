# Computer Vision — Category Report

**Evidence package:** 3 completed project(s), 18 indexed screenshot(s), and 3 representative demo video(s). Completion means the source, results, documentation, and evidence were collected for the stated scope; it does not mean every learned policy achieved robust performance.

## Demonstrated capabilities

Object detection and multi-object tracking, promptable SAM 2 segmentation, RGB-D point-cloud processing, and pose visualization with measured runtime and explicit data limitations.

## Project records

### YOLO11n Detection and ByteTrack

- **Execution mode:** Pretrained Model Inference.
- **Technologies:** Ultralytics 8.4.227, YOLO11n, ByteTrack, OpenCV 5.1.0.95, PyTorch 2.11.0+cu130.
- **Implementation:** The first 22 seconds of the OpenCV vtest sample were decoded frame by frame. YOLO11n detects objects, ByteTrack associates detections across frames, and the resulting IDs, labels and scores are overlaid on the video. Displayed throughput times the tracking call after warmup.
- **Measured result:** All 220 frames had tracks. The run produced 19 distinct track IDs and averaged 75.78 tracking calls/s for a 10 fps source.
- **Limitations:** No identity ground truth was used, so distinct tracker IDs are not an accuracy, unique-person, or ID-switch metric. Throughput excludes source decode, rendering and encoding. The public sample was processed locally on the workstation.
- **Evidence:** [README](yolo-bytetrack/README.md) · [Technical notes](yolo-bytetrack/technical-notes.md) · [Source code](yolo-bytetrack/src) · [Metadata](yolo-bytetrack/project.json) · [Metrics](yolo-bytetrack/metrics.json) · [Demo video](yolo-bytetrack/media/demo.mp4) · [Screenshots](yolo-bytetrack/media/screenshots/).

### SAM 2.1 Point-Prompt Image Segmentation

- **Execution mode:** Pretrained Model Inference / Simulation.
- **Technologies:** Python 3.12.3, PyTorch 2.7.1+cu128, torchvision 0.22.1+cu128, SAM 2.1 Hiera Base+, CUDA 12.8, Pillow, NumPy, Matplotlib.
- **Implementation:** Custom inference and media scripts call the official SAM2ImagePredictor. The image embedding is computed once. Two prompt sets are evaluated; the highest-scoring mask proposal from the positive/negative prompt set is exported as a binary and alpha mask.
- **Measured result:** Ran official pretrained SAM 2.1 Hiera Base+ on a portfolio-generated CARLA frame; four point prompts yielded a vehicle mask in 84 ms after encoding.
- **Limitations:** Single frame and one foreground vehicle; no generalization study.; User-style points are fixed pixel coordinates in the script, not live GUI input.; Demo is a replay of saved inference panels, not a live screen recording.; No ground-truth labels were used; no IoU/Dice accuracy claim.; System-level GPU used memory varies with unrelated processes; only this process allocated 806.6 MiB peak in the measured run.
- **Evidence:** [README](segment-anything/README.md) · [Technical notes](segment-anything/technical-notes.md) · [Source code](segment-anything/src) · [Metadata](segment-anything/project.json) · [Metrics](segment-anything/metrics.json) · [Demo video](segment-anything/media/demo.mp4) · [Screenshots](segment-anything/media/screenshots/).

### RGB-D Point Cloud & Planar Pose Estimation

- **Execution mode:** Custom Implementation; Simulation Data Processing; Synthetic Dataset Evaluation.
- **Technologies:** Python 3.12.16, Open3D 0.19.0, NumPy 2.3.1, Pillow 12.3.0, Matplotlib 3.10.8.
- **Implementation:** Open3D point-cloud geometry, sphere least-squares fitting, oriented bounding box centers constrained by known object height, and top-face minimum-area rectangle for cube yaw.
- **Measured result:** Processed Isaac Sim RGB-D captures into Open3D point clouds and estimated planar object poses across 33 held-out object instances.
- **Limitations:** Estimated intrinsics are calibrated from one known-size sphere; principal point and square pixels are assumed.; This is a small synthetic dataset from one viewpoint, not a generalization benchmark.; Pose is planar with roll and pitch constrained; yaw of sphere and cylinder is unobservable.; Source frames are randomized still captures. Demo video is a static montage of result panels, not a live capture.
- **Evidence:** [README](rgbd-6d-pose/README.md) · [Technical notes](rgbd-6d-pose/technical-notes.md) · [Source code](rgbd-6d-pose/src) · [Metadata](rgbd-6d-pose/project.json) · [Metrics](rgbd-6d-pose/metrics.json) · [Demo video](rgbd-6d-pose/media/demo.mp4) · [Screenshots](rgbd-6d-pose/media/screenshots/).

## Reproduction and interpretation

Use the linked project README and `reproduction.md` for the exact commands and pinned dependencies. The project metadata records execution mode, environment, sources, and licensing notes. Pretrained inference, fine-tuning, open-source reproduction, and custom implementation are labeled separately; do not infer real-hardware validation from simulation results.
