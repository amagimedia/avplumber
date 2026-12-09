#!/usr/bin/env bash
# Build the IOSurface monitor window. ObjC++ so it can include src/ipc/SurfaceInfo.hpp.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
clang++ -std=c++17 -fobjc-arc -O2 -I "$repo/src" -I "$repo/deps/include" \
    -o "$here/viewer" "$here/viewer.mm" \
    -framework Cocoa -framework QuartzCore -framework IOSurface \
    -framework Metal -framework MetalKit -framework CoreVideo
echo "built $here/viewer"
