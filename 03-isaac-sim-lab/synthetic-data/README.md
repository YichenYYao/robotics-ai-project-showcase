# Procedural Synthetic Data with Isaac Sim Replicator

## Overview

This workstation run created 12 randomized captures from an Isaac Sim scene containing a cube, sphere and cylinder. Each capture records RGB, colorized semantic segmentation, distance to camera, tight 2D boxes and a manifest of the randomized pose and lighting. The dataset is a small demonstration set, not a training benchmark.

## Technical Objectives

- Randomize object positions, yaw, backdrop color and dome light.
- Emit synchronized RGB, depth, semantic masks and 2D boxes through Replicator's `BasicWriter`.
- Preserve the exact run and check that annotations and pixels are present.

## Technology Stack

Isaac Sim 6.2.0.0, Isaac Lab 2.3.2 environment, Replicator `BasicWriter`, Python 3.12, NumPy, Pillow and FFmpeg 7.1.2. The render workstation used an NVIDIA RTX 3090.

## System Architecture

`src/run-pathtrace.py` builds a USD scene and annotates the three objects with class semantics. Replicator's disk backend writes one file per annotator and frame under `results/runs/gmu-04-pathtrace/dataset/`. `manifest.json` stores the seed, poses and lighting. The PNG/WebP cards in `media/` visualize actual saved frames. Depth is color-mapped only for display, and the box card draws the saved 2D boxes over its matching RGB capture.

## Method

A seeded scene generator varies three object poses, backdrop color and dome illumination. Replicator captures the synchronized RGB and annotation modalities into a fresh run directory.

## Algorithm Explanation

The script uses a seeded Python random generator. Each capture samples backdrop RGB, dome light color and intensity, each object's planar position and yaw, then calls `rep.orchestrator.step`. The `BasicWriter` writes the render product and annotators. The output is a procedural randomized dataset, not learned data and not a camera-domain validation study.

## Implementation Details

- Scene: meter-scale Z-up stage, ground/backdrop, dome and sphere lights, fixed camera.
- Objects and labels: `cube`, `sphere`, `cylinder` with USD geometry and Replicator semantic tags.
- Randomization seed: 117; captures: 12; three objects per frame.
- Runtime output: 1280×720 RGB captures, confirmed from generated PNG dimensions.
- Annotations: RGB, colorized semantic segmentation, float32 distance-to-camera arrays and tight 2D boxes.
- Demo: 12-second sequential replay, one captured sample per second, encoded on the workstation as H.264 at 12 fps and 1920×1080.

## Experimental Setup

Executed on the GMU Ubuntu 24.04 workstation with Isaac Sim 6.2.0.0 and NVIDIA RTX 3090. The preserved raw run is `results/runs/gmu-04-pathtrace/`; the workstation capture log remains with that run. The earlier `gmu-01` through `gmu-03` trials are retained separately and are not used for the website evidence.

## Results

12/12 frames have nonconstant RGB. All 12 have depth arrays with finite positive pixels, semantic masks with object classes, and tight 2D box annotations. There are 36 labeled object instances across the dataset. Samples vary in object position, yaw, backdrop and light values. The output is suitable for a small visualization or pipeline smoke test.

## Limitations

Only three simple geometric primitives and one camera/viewpoint are used. There are 12 samples, no train/validation split, no occlusion or material/domain randomization study, and no downstream detector training. Treat the depth visualization palette as a display transform; use the original float32 arrays for measurement. RGB is verified in the accepted `gmu-04-pathtrace` run; earlier runs with zero-valued RGB are preserved but excluded from metrics.

## Artifacts

The raw capture, annotator outputs and manifest are preserved in `results/runs/gmu-04-pathtrace/`. Gallery images and the replay video are in `media/`.

## Installation

Use the project's Isaac Sim / Isaac Lab environment. Dependencies are listed in `requirements.txt`. Isaac Sim is a large NVIDIA application and should be installed using NVIDIA's official instructions rather than a generic pip-only setup.

## Reproduction Instructions

See [`reproduction.md`](reproduction.md). Run with a fresh output directory because the script creates its target directory and must not overwrite captured data.

## References

- NVIDIA Isaac Sim Replicator getting started: <https://docs.isaacsim.omniverse.nvidia.com/6.2.0/replicator_tutorials/tutorial_replicator_getting_started.html>
- NVIDIA Isaac Sim documentation: <https://docs.isaacsim.omniverse.nvidia.com/6.2.0/index.html>

## Attribution

Scene and randomization code are original project code using NVIDIA Isaac Sim and Replicator APIs. See `sources.md` for official sources and license notes.
