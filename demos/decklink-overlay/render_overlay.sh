#!/usr/bin/env bash
# Render an HTML5 overlay animation to a transparent PNG sequence with headless Chrome.
#
#   render_overlay.sh [frames] [fps] [loop-seconds] [out-dir]
#
# The page draws frame N deterministically from ?frame=, so the sequence is an exact loop of
# `fps * loop-seconds` frames. Encode it for the graph with, for example:
#
#   ffmpeg -framerate 30 -i frame_%04d.png -c:v png -pix_fmt rgba overlay.mov
#
# and overlay it in a filter_video graph:
#
#   movie=overlay.mov:loop=1,setpts=N/(30*TB)[ov];[in][ov]overlay=x=0:y=0:eof_action=repeat
set -euo pipefail
frames=${1:-120}
fps=${2:-30}
loop=${3:-4}
here=$(cd "$(dirname "$0")" && pwd)
out=${4:-$here/frames}
chrome=${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}
[[ -x "$chrome" ]] || { echo "ERROR: Chrome not found (set CHROME=)" >&2; exit 1; }

mkdir -p "$out"
rm -f "$out"/frame_*.png
for ((i = 0; i < frames; i++)); do
    printf -v name '%s/frame_%04d.png' "$out" "$i"
    "$chrome" --headless=new --disable-gpu --hide-scrollbars \
        --window-size=1920,1080 --default-background-color=00000000 \
        --screenshot="$name" \
        "file://$here/overlay.html?frame=$i&fps=$fps&loop=$loop" >/dev/null 2>&1
    (( i % 20 == 19 )) && echo "rendered $((i + 1))/$frames frames"
done
echo "frames in $out"
