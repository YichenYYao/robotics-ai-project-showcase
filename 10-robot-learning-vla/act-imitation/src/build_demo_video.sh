#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
source_dir="$project_dir/runs/eval-act-030000-01/videos/pusht_0"
work_dir="$project_dir/media/demo-working-01"
output="$project_dir/media/demo.mp4"
font="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
if [[ -e "$work_dir" || -e "$output" ]]; then
  echo "Refusing to overwrite an existing demo output." >&2
  exit 2
fi
for i in 0 2 4; do
  [[ -f "$source_dir/eval_episode_${i}.mp4" ]] || { echo "Missing recorded evaluation episode $i" >&2; exit 2; }
done
[[ -f "$project_dir/media/screenshots/06-policy-evaluation-status.png" ]] || { echo "Build the evidence card first" >&2; exit 2; }
mkdir -p "$work_dir"
for i in 0 2 4; do
  ffmpeg -hide_banner -loglevel error -y -i "$source_dir/eval_episode_${i}.mp4" -t 4 \
    -vf "scale=1920:1080:force_original_aspect_ratio=decrease:flags=lanczos,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0x101722,drawbox=x=0:y=0:w=iw:h=84:color=0x101722@0.82:t=fill,drawtext=fontfile=${font}:text='30k checkpoint - held-out episode ${i}':x=48:y=22:fontsize=34:fontcolor=white" \
    -an -r 30 -fps_mode cfr -c:v libx264 -preset veryfast -crf 24 -pix_fmt yuv420p "$work_dir/episode-${i}.mp4"
done
ffmpeg -hide_banner -loglevel error -y -loop 1 -framerate 30 -i "$project_dir/media/screenshots/06-policy-evaluation-status.png" -t 5 \
  -vf "scale=1920:1080:flags=lanczos" -an -r 30 -c:v libx264 -preset veryfast -crf 24 -pix_fmt yuv420p "$work_dir/evaluation-status.mp4"
ffmpeg -hide_banner -loglevel error -y -i "$work_dir/episode-0.mp4" -i "$work_dir/episode-2.mp4" -i "$work_dir/episode-4.mp4" -i "$work_dir/evaluation-status.mp4" \
  -filter_complex "[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0[v]" -map "[v]" -an -r 30 -c:v libx264 -preset medium -crf 24 -pix_fmt yuv420p "$output"
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,r_frame_rate -show_entries format=duration -of default=noprint_wrappers=1 "$output" > "$work_dir/ffprobe.txt"
ffmpeg -hide_banner -loglevel error -i "$output" -f null -
cat "$work_dir/ffprobe.txt"
