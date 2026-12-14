#!/usr/bin/env bash
set -euo pipefail
RUN_DIR="${1:?Pass one existing CARLA run directory}"
[[ -f "$RUN_DIR/camera.bgra" && -f "$RUN_DIR/metrics.json" ]]
width=960; height=540; fps=20
video="$RUN_DIR/camera.mp4"
samples="$RUN_DIR/camera-samples"
frame_count=$(($(stat -c %s "$RUN_DIR/camera.bgra") / (width * height * 4)))
if (( frame_count < 5 )); then echo "Need at least five frames to make samples" >&2; exit 3; fi
q1=$((frame_count / 4)); q2=$((frame_count / 2)); q3=$((3 * frame_count / 4)); last=$((frame_count - 1))
[[ ! -e "$video" ]] || { echo "Refusing to overwrite $video" >&2; exit 2; }
[[ ! -e "$samples" ]] || { echo "Refusing to overwrite $samples" >&2; exit 2; }
ffmpeg -nostdin -hide_banner -loglevel warning -f rawvideo -pixel_format bgra \
  -video_size "${width}x${height}" -framerate "$fps" -i "$RUN_DIR/camera.bgra" \
  -vf "scale=1920:1080:flags=lanczos" -c:v libx264 -preset fast -crf 22 \
  -pix_fmt yuv420p -movflags +faststart "$video"
mkdir "$samples"
ffmpeg -nostdin -hide_banner -loglevel warning -i "$video" \
  -vf "select='eq(n,0)+eq(n,$q1)+eq(n,$q2)+eq(n,$q3)+eq(n,$last)'" \
  -fps_mode vfr -start_number 1 "$samples/frame-%02d.png"
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames \
  -show_entries format=duration -of json "$video" > "$RUN_DIR/video-probe.json"
ffmpeg -nostdin -v error -i "$video" -f null -
