# RGB-D Point Cloud and Planar Pose Estimation

## Overview

This CPU pipeline converts synchronized Isaac Sim Replicator range images and semantic masks into Open3D point clouds. It estimates object centers and a cube's planar yaw, then compares those estimates with the saved scene pose labels.

## Technical objectives

- Interpret `distance_to_camera` as radial range and convert it to pinhole axial depth.
- Calibrate a focal-length estimate from the known-size sphere in frame 0.
- Unproject semantic object masks to colored 3D point clouds.
- Fit sphere centers and estimate the cube's planar orientation; evaluate against frames 1–11 ground truth.

## Stack and architecture

Python, Open3D 0.19.0, NumPy 2.3.1, Pillow 12.3.0, Matplotlib 3.10.8. The dataflow is RGB + range + semantic RGBA → estimated pinhole intrinsics → mask-filtered Open3D point clouds → world coordinates → center/orientation estimates → comparison with the saved scene manifest.

## Algorithm and implementation

`src/run_pose_pipeline.py` estimates focal length from the frame-0 sphere's known 0.55 m diameter, the fixed camera position and its tight 2D box. It assumes a centered principal point and square pixels. Per-pixel radial range is divided by the normalized ray length to obtain axial Z depth for Open3D. Each semantic mask produces an object point cloud. Sphere translation comes from a least-squares sphere fit. For the tabletop cube and cylinder, XY is estimated from an oriented bounding box and center height is constrained by known object height; cube yaw comes from a minimum-area rectangle on its visible top surface. `src/render_media.py` produces result views from the raw metrics.

## Experimental setup and results

The 12 frames are randomized still captures, not a temporal sequence. Frame 0 is used for calibration; frames 1–11 are held out for evaluation. Across 33 object instances, Run 04 measured 0.0611 m mean position error, 0.0793 m median, and 0.1033 m p90. Per-class mean position error was 0.0873 m for cube, 0.0078 m for sphere, and 0.0882 m for cylinder. Cube yaw error averaged 0.29 degrees modulo 90 degrees. Estimated fx/fy was 1439.5 pixels. All positions use meters, yaw uses degrees in the source manifest and radians in point-cloud math. See `environment.json`, `metrics.json` and `results/gmu-cpu-run-04/` for raw measurements and execution logs.

## Limitations

This is a small synthetic scene with three simple primitives and one camera. Focal length is estimated from a known object, while camera extrinsics are read from the source scene code; the source capture did not save a calibration matrix. The estimated camera intrinsics therefore include calibration error. Pose is planar: roll and pitch are constrained to zero by the tabletop setup, and sphere/cylinder yaw is unobservable; cube yaw is compared modulo 90 degrees. The 11 held-out frames are variations of the same synthetic scene, not a generalization benchmark. Isaac Sim terms govern the source images. The 18-second H.264 demo is a static montage of six result panels, not a live screen recording.

## Installation and reproduction

Use Python 3.12 with Open3D 0.19.0, NumPy, Pillow and Matplotlib. From the project folder run `python src/run_pose_pipeline.py --dataset ../../03-isaac-sim-lab/synthetic-data/results/runs/gmu-04-pathtrace/dataset --run-dir results/local-run-01`. The path must point to the preserved source run. The script refuses to reuse an existing output directory. Media is rendered from the run metrics using `python src/render_media.py`.

## References and attribution

See [`sources.md`](sources.md) and the referenced synthetic-data project's source notes.
