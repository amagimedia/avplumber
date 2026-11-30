# syntax=docker/dockerfile:1
FROM node:24-bookworm AS native
WORKDIR /src/demos/mixer/desktop
COPY --from=source-tree src/nodes/hwaccel/TexInfoMessage.hpp /src/src/nodes/hwaccel/
COPY --from=source-tree deps/dma-browser/addons/fdpass/texinfo.h /src/deps/dma-browser/addons/fdpass/
COPY receiver.cc .
RUN c++ -std=c++17 -O2 -fPIC -shared -I/usr/local/include/node receiver.cc -o receiver.node

# The window icon is rendered from its SVG here: Electron needs a PNG, and git keeps no binaries.
FROM node:24-bookworm AS icon
RUN apt-get update && apt-get install -y --no-install-recommends librsvg2-bin && rm -rf /var/lib/apt/lists/*
COPY icon.svg /icon/
RUN rsvg-convert -w 256 -h 256 /icon/icon.svg -o /icon/icon.png

# Compose builds the HTML input browser first. Share its Linux Electron binary
# and graphics libraries. The GUI has its own process, profile and display.
FROM browser-runtime
# Electron reads the Linux menu bar colours from GTK.
ENV GTK_THEME=Adwaita:dark
WORKDIR /opt/mixer-desktop
COPY --chmod=0444 *.cjs *.html package.json ./
COPY --from=icon --chmod=0444 /icon/icon.png .
COPY --from=native --chmod=0555 /src/demos/mixer/desktop/receiver.node .
RUN node -e 'if (require("./package.json").devDependencies.electron !== require("/opt/dma-browser/node_modules/electron/package.json").version) process.exit(1)' \
    && chmod 4755 /opt/dma-browser/node_modules/electron/dist/chrome-sandbox
HEALTHCHECK NONE
ENTRYPOINT ["/bin/sh", "-ec", "mkdir -p -m 700 \"$XDG_RUNTIME_DIR\" && exec /opt/dma-browser/node_modules/electron/dist/electron --ozone-platform=\"$MIXER_GUI_PLATFORM\" /opt/mixer-desktop"]
