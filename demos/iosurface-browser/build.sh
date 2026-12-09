#!/usr/bin/env bash
# Build the macOS IOSurface publisher addon for Node/Electron.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
node_include=$(node -p "require('path').resolve(process.execPath, '../../include/node')" 2>/dev/null || true)
if [[ ! -f "$node_include/node_api.h" ]]; then
    node_include=$(dirname "$(find /opt/homebrew /usr/local -name node_api.h 2>/dev/null | head -1)")
fi
[[ -f "$node_include/node_api.h" ]] || { echo "node_api.h not found; install Node headers" >&2; exit 1; }
mkdir -p "$here/build/Release"
clang++ -std=c++17 -O2 -fPIC -bundle -undefined dynamic_lookup \
    -I "$node_include" -I "$repo/src" -I "$repo/deps/include" \
    -o "$here/build/Release/iosurface_browser.node" "$here/iosurface_browser.cc" \
    -framework IOSurface -framework CoreFoundation
echo "built $here/build/Release/iosurface_browser.node"
