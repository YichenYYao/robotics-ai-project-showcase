# YOLO11n Detection and ByteTrack

## Overview

All 220 frames had tracks. The run produced 19 distinct track IDs and averaged 75.78 tracking calls/s for a 10 fps source.

## Technical objectives and architecture

The first 22 seconds of the OpenCV vtest sample were decoded frame by frame. YOLO11n detects objects, ByteTrack associates detections across frames, and the resulting IDs, labels and scores are overlaid on the video. Displayed throughput times the tracking call after warmup.

## Technology stack and experimental setup

Ultralytics 8.4.227, YOLO11n, ByteTrack, OpenCV 5.1.0.95, PyTorch 2.11.0+cu130 on an NVIDIA GeForce RTX 3090 workstation. See [the recorded configuration](configs/environment.json) and [entry point](src/run.py).

## Results

- [Metrics](metrics.json)
- [Original experiment output](runs/gmu-02/tracks.csv)
- [Demo](media/demo.mp4)

## Limitations

No identity ground truth was used, so distinct tracker IDs are not an accuracy, unique-person, or ID-switch metric. Throughput excludes source decode, rendering and encoding. The public sample was processed locally on the workstation.

## Installation and reproduction

See [dependency versions](requirements.txt) and the [experiment instructions](reproduction.md).

## References and attribution

See [upstream sources](sources.md) and [Chinese technical notes](technical-notes.md).

## Screenshots

- [0000-input-frame](media/screenshots/0000-input-frame.png) · Unannotated first frame from the public OpenCV sample.
- [0001-tracked-frame](media/screenshots/0001-tracked-frame.png) · Annotated replay frame 1 shows the recorded track IDs, class labels and scores.
- [0056-tracked-frame](media/screenshots/0056-tracked-frame.png) · Annotated replay frame 56 shows the recorded track IDs, class labels and scores.
- [0111-tracked-frame](media/screenshots/0111-tracked-frame.png) · Annotated replay frame 111 shows the recorded track IDs, class labels and scores.
- [0165-tracked-frame](media/screenshots/0165-tracked-frame.png) · Annotated replay frame 165 shows the recorded track IDs, class labels and scores.
- [0220-tracked-frame](media/screenshots/0220-tracked-frame.png) · Annotated replay frame 220 shows the recorded track IDs, class labels and scores.
