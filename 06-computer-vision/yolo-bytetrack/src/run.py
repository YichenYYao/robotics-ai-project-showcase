"""Run YOLO and ByteTrack on an official sample clip and archive frame-level tracks."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import time

import cv2
from ultralytics import YOLO, __version__


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    run = args.run
    model = YOLO(run / "yolo11n.pt")
    video = cv2.VideoCapture(str(run / "input.mp4"))
    fps = video.get(cv2.CAP_PROP_FPS)
    if not video.isOpened() or fps <= 0:
        raise RuntimeError("Input video could not be decoded")
    width, height = 1920, 1080
    processes = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pixel_format", "bgr24",
                 "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "-", "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(run / "demo.mp4")]
    model.predict(video.read()[1], device=args.device, verbose=False)
    video.set(cv2.CAP_PROP_POS_FRAMES, 0)
    tracked_ids = set()
    tracked_frames = 0
    frame_number = 0
    inference_seconds = 0.0
    length = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_frames = {round(f * (length - 1) / 4) + 1 for f in range(5)}
    (run / "screenshots").mkdir()
    with subprocess.Popen(processes, stdin=subprocess.PIPE) as encoder, (run / "tracks.csv").open("x") as output:
        writer = csv.writer(output)
        writer.writerow(["frame", "track_id", "class_id", "confidence", "x1", "y1", "x2", "y2"])
        while True:
            ok, frame = video.read()
            if not ok:
                break
            frame_number += 1
            start = time.perf_counter()
            result, = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False, device=args.device)
            inference_seconds += time.perf_counter() - start
            boxes = result.boxes
            if boxes.id is not None:
                tracked_frames += 1
                for identity, cls, score, xyxy in zip(boxes.id.tolist(), boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True):
                    tracked_ids.add(int(identity))
                    writer.writerow([frame_number, int(identity), int(cls), score, *xyxy])
            annotated = cv2.resize(result.plot(), (width, height))
            cv2.rectangle(annotated, (20, 15), (720, 68), (25, 25, 25), -1)
            cv2.putText(annotated, f"YOLO11n / ByteTrack  |  {frame_number / inference_seconds:.1f} track calls/s",
                        (38, 53), cv2.FONT_HERSHEY_SIMPLEX, .94, (255, 255, 255), 2)
            encoder.stdin.write(annotated.tobytes())
            if frame_number in sample_frames:
                cv2.imwrite(str(run / "screenshots" / f"{frame_number:04d}-tracked-frame.png"), annotated)
            if frame_number == 1:
                cv2.imwrite(str(run / "screenshots" / "0000-input-frame.png"), cv2.resize(frame, (width, height)))
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("H.264 encoder failed")
    video.release()
    result = dict(ultralytics_version=__version__, frames=frame_number, tracked_frames=tracked_frames,
                  distinct_track_ids=len(tracked_ids), track_calls_per_second=frame_number / inference_seconds,
                  source_fps=fps, duration_s=frame_number / fps, device=args.device)
    with (run / "metrics.json").open("x") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2))
    if tracked_frames == 0:
        raise SystemExit("No tracks were detected")


if __name__ == "__main__":
    main()
