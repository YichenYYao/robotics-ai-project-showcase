#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/media/demo-native-tool-calls.mp4"
[[ ! -e "$OUT" ]] || { echo "Refusing to overwrite $OUT" >&2; exit 2; }
images=(
  "$ROOT/media/screenshots/01-agent-workflow.png"
  "$ROOT/media/screenshots/02-mcp-tool-calls.png"
  "$ROOT/media/screenshots/03-acceptance-results.png"
  "$ROOT/media/screenshots/04-lane-error-limits.png"
  "$ROOT/media/screenshots/05-evidence-provenance.png"
  "$ROOT/media/screenshots/06-native-tool-plan.png"
)
args=()
filter=""
for i in "${!images[@]}"; do
  [[ -f "${images[$i]}" ]] || { echo "Missing screenshot: ${images[$i]}" >&2; exit 3; }
  args+=( -loop 1 -framerate 30 -t 3 -i "${images[$i]}" )
  filter+="[$i:v]trim=duration=3,setpts=PTS-STARTPTS[v$i];"
done
for i in "${!images[@]}"; do filter+="[v$i]"; done
filter+="concat=n=${#images[@]}:v=1:a=0,fps=30,format=yuv420p[out]"
ffmpeg -nostdin -hide_banner -loglevel warning "${args[@]}" -filter_complex "$filter" \
  -map "[out]" -c:v libx264 -preset medium -crf 23 -threads 4 -movflags +faststart "$OUT"
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames \
  -show_entries format=duration -of json "$OUT" > "$ROOT/media/demo-native-tool-calls-probe.json"
ffmpeg -nostdin -v error -i "$OUT" -f null -
