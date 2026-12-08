#!/usr/bin/env bash
# Build the IOSurface monitor window.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
clang -fobjc-arc -O2 -o "$here/viewer" "$here/viewer.m" \
    -framework Cocoa -framework QuartzCore -framework IOSurface \
    -framework Metal -framework MetalKit -framework CoreVideo
echo "built $here/viewer"
