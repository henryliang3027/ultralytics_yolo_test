#!/usr/bin/env bash
# Run simulate.py (pipeline -> reid-heatmap service) on a cut/output video pair and save the video + sent batches.
#
#   ./simulate.sh --video 20261127_153530_155030 [other simulate.py args, e.g. --keep, --no-show (headless), --speed 1 (real time)]
#
# --dir DIR reads the pair from DIR instead of cut/output.
# --video is the time part of the file name (51_203_/51_205_ prefix optional, .mp4 optional); the pair read is
#   cut/output/51_203_<time>.mp4 (top) and cut/output/51_205_<time>.mp4 (bottom)
# and the results go to
#   results/shared_gallery_sim/reid_heatmap_<time>.mp4 / .jsonl
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
VIDEO_DIR="$ROOT/cut/output"
OUT_DIR="$ROOT/results/shared_gallery_sim"
SERVICE="http://127.0.0.1:8765"

usage() { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

input=""
extra=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --video|--input) [[ $# -ge 2 ]] || usage 1; input="$2"; shift 2 ;;
        --video=*|--input=*) input="${1#*=}"; shift ;;
        --dir) [[ $# -ge 2 ]] || usage 1; VIDEO_DIR="$2"; shift 2 ;;
        --dir=*) VIDEO_DIR="${1#*=}"; shift ;;
        -h|--help) usage 0 ;;
        *) extra+=("$1"); shift ;;
    esac
done
[[ -n "$input" ]] || { echo "error: --video is required" >&2; usage 1; }

stamp="$(basename "$input")"
stamp="${stamp%.mp4}"
stamp="${stamp#51_203_}"
stamp="${stamp#51_205_}"
top="$VIDEO_DIR/51_203_${stamp}.mp4"
bottom="$VIDEO_DIR/51_205_${stamp}.mp4"
for f in "$top" "$bottom"; do
    [[ -f "$f" ]] || { echo "error: not found: $f" >&2; exit 1; }
done

if ! curl -sf "$SERVICE/health" > /dev/null; then
    echo "error: gallery service not reachable at $SERVICE" >&2
    echo "  start it: cd ~/Documents/Github/ext/reid-heatmap && docker compose up -d service" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"
out="$OUT_DIR/reid_heatmap_${stamp}"
echo "[simulate.sh] top    $top"
echo "[simulate.sh] bottom $bottom"
echo "[simulate.sh] output $out.mp4 / .jsonl"

cd "$HERE"
exec "$ROOT/pvenv/bin/python" simulate.py --source pipeline --id-type both \
    --top "$top" --bottom "$bottom" \
    --title "Shared gallery (reid-heatmap service)" --speed 0 \
    --save "$out.mp4" --dump "$out.jsonl" \
    "${extra[@]}"
