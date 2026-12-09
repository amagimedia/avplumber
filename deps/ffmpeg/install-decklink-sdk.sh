#!/usr/bin/env bash
# Install the Blackmagic DeckLink SDK headers for an FFmpeg built with --enable-decklink.
#
# Blackmagic publishes the SDK as a zip behind a download form, so this script does not fetch it:
# pass the zip or an already unpacked SDK (the "Blackmagic DeckLink SDK <version>" directory).
# Headers are installed to /opt/decklink/include, which is what FFmpeg's configure needs:
#
#   deps/ffmpeg/install-decklink-sdk.sh ~/Downloads/Blackmagic_DeckLink_SDK_14.3.zip
#   ./configure ... --enable-decklink --extra-cflags="-I/opt/decklink/include"
#
# This is the FFmpeg-side half of the setup in
# https://gist.github.com/afriza/879fed4ede539a5a6501e0f046f71463, with a current SDK instead of
# the 10.11.4 that pre-14 FFmpeg releases needed. FFmpeg n9.1 drives the versioned `*_v14_2_1`
# interfaces, which current SDKs still ship (16.6 was tested with a 16.4 driver).
#
# The runtime library (libDeckLinkAPI.so) is part of the Desktop Video driver, not the SDK; install
# the driver package first and run `sudo ldconfig`, or FFmpeg opens no device at runtime.
set -euo pipefail

usage() { echo "usage: $0 <DeckLink-SDK.zip|SDK-directory> [destination]" >&2; exit 2; }
[[ $# -ge 1 && $# -le 2 ]] || usage
src=$1
dest=${2:-/opt/decklink}

if [[ -f "$dest/include/DeckLinkAPI.h" && -f "$dest/include/DeckLinkAPIVersion.h" ]]; then
    echo "DeckLink SDK already installed in $dest/include"
    exit 0
fi
[[ -e "$src" ]] || { echo "ERROR: $src does not exist" >&2; exit 1; }

work=$(mktemp -d "${TMPDIR:-/tmp}/decklink-sdk.XXXXXX")
trap 'rm -rf "$work"' EXIT

if [[ -d "$src" ]]; then
    root=$src
else
    command -v unzip >/dev/null || { echo "ERROR: unzip is required" >&2; exit 1; }
    unzip -q "$src" -d "$work"
    root=$work
fi

# The zip holds one "Blackmagic DeckLink SDK <version>" directory; a directory argument may be
# that directory itself or the folder it was unpacked into.
include=$(find "$root" -maxdepth 4 -type f -path '*/Linux/include/DeckLinkAPI.h' -print | head -n 1)
[[ -n "$include" ]] || {
    echo "ERROR: $src has no Linux/include/DeckLinkAPI.h" >&2
    exit 1
}
include=$(dirname "$include")

# FFmpeg compiles and links the SDK's dispatch source itself, so the whole include directory is
# needed, not only the headers.
api_version=$(sed -n 's/^#define BLACKMAGIC_DECKLINK_API_VERSION[[:space:]]*\(0x[0-9a-fA-F]*\).*/\1/p' \
    "$include/DeckLinkAPIVersion.h" | head -n 1)
api_version_string=$(sed -n 's/^#define BLACKMAGIC_DECKLINK_API_VERSION_STRING[[:space:]]*"\([^"]*\)".*/\1/p' \
    "$include/DeckLinkAPIVersion.h" | head -n 1)
[[ -n "$api_version" ]] || { echo "ERROR: cannot read the API version from DeckLinkAPIVersion.h" >&2; exit 1; }

if (( api_version < 0x0e020000 )); then
    echo "WARNING: DeckLink SDK ${api_version_string:-$api_version} predates 14.2; FFmpeg n9.1's 14.x" \
         "interfaces need a current SDK" >&2
fi

install -d "$dest"
rm -rf "$dest/include"
cp -a "$include" "$dest/include"
echo "DeckLink SDK ${api_version_string:-$api_version} ($api_version) installed in $dest/include"
echo "Configure FFmpeg with --enable-decklink --extra-cflags=\"-I$dest/include\""
