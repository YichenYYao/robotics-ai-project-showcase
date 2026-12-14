#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ffmpeg -hide_banner -loglevel error -y \
  -loop 1 -framerate 30 -t 3 -i media/screenshots/01-runtime-and-gpu.png \
  -loop 1 -framerate 30 -t 3 -i media/screenshots/02-streamed-model-response.png \
  -loop 1 -framerate 30 -t 3 -i media/screenshots/03-concurrency-throughput.png \
  -loop 1 -framerate 30 -t 3 -i media/screenshots/04-streaming-latency.png \
  -loop 1 -framerate 30 -t 3 -i media/screenshots/05-3090-memory-watchdog.png \
  -loop 1 -framerate 30 -t 3 -i media/screenshots/06-server-request-log.png \
  -filter_complex '[0:v][1:v][2:v][3:v][4:v][5:v]concat=n=6:v=1:a=0,format=yuv420p[v]' \
  -map '[v]' -r 30 -c:v libx264 -preset medium -crf 20 -movflags +faststart \
  media/demo.mp4
