# IOSurface browser and monitor IPC (macOS)

The macOS counterpart of the [DMA-BUF](dmabuf.md) hand-off. Frames travel as IOSurfaces instead of
DMA-BUF fds, but the behaviour is the same: one local peer per socket, a pooled surface held until
the consumer acknowledges it, and optional `subscription`/`peer_demand` so an idle monitor costs
nothing upstream.

There are two directions:

-   **Browser input** - `iosurface_source` listens on a socket; an Electron/Chromium producer (the
    addon in [`demos/iosurface-browser`](../demos/iosurface-browser)) connects and publishes frames.
    The graph reads the surface with no copy.
-   **Monitor output** - `iosurface_sink` serves one viewer; the viewer binds the surface directly
    as a Metal texture and ACKs after the GPU presents it. `demos/iosurface-monitor` is that viewer.

## Wire protocol

The socket is `AF_UNIX` `SOCK_STREAM` (macOS has no `SOCK_SEQPACKET` and no `accept4`). Messages are
fixed size, so the receiver reads them in full:

-   **`SurfaceHello`** (72 bytes, first message, consumer → producer): magic `AVPH`, version, and the
    bootstrap name of the consumer's Mach receive port.
-   **`SurfaceInfo`** (80 bytes, producer → consumer, one per frame): magic `AVPS`, version,
    `handle_kind`, geometry, `fourcc`, stride, modifier/offsets, `timestamp_ns`, and the frame
    `token`. See [`src/ipc/SurfaceInfo.hpp`](../src/ipc/SurfaceInfo.hpp).
-   **Release ACK** (16 bytes, consumer → producer): the existing `ACK1` record from
    [`dmabuf_ack.h`](../deps/dma-browser/addons/fdpass/dmabuf_ack.h), reused verbatim. `kind` 0
    releases the frame named by `token`; `kind` 1/2 are drain markers.

The handle itself does not travel on the socket. The consumer allocates a Mach receive port,
registers it with the bootstrap server and sends its name in `SurfaceHello`. The producer looks the
name up and sends one IOSurface send right per frame in a Mach message
(`IOSurfaceCreateMachPort` / `IOSurfaceLookupFromMachPort`). A Mach port is used rather than a global
`IOSurfaceID` because Chromium does not mark its surfaces global.

`SurfaceInfo` is also the portable half of the protocol: a receiver tells it from dma-browser's
legacy 48-byte `TexInfo` by the `AVPS` magic. Linux keeps using `TexInfo` for now.

## Lifetime

Each connection has a pool of `pool_size` surfaces (2..16). The producer copies a frame into a free
surface, sends `SurfaceInfo` + the Mach right, and holds the surface until the ACK. When the pool is
full new frames are dropped, never overwriting a surface the consumer still holds. A new connection
gets a fresh pool, so a crashed viewer's surfaces cannot be reused.

`iosurface_source` keeps the ACK channel per connection: frames retain it, so an ACK can never reach
a later connection. `hold_frames` paces returns exactly like `ipc_dmabuf_source` (one buffer back
per buffer handed out).

## Copy semantics

-   `iosurface_sink` copies the BGRA frame once into the surface (the input is CPU/CUDA, not
    IOSurface-backed); the viewer then reads it zero-copy.
-   `iosurface_source` locks the received surface read-only and wraps its base address directly in
    an `av::VideoFrame` - no copy.
-   The Electron addon copies once inside Electron (render → readback → IOSurface); the hand-off to
    avplumber is zero-copy. A standard addon cannot reach Chromium's `SharedImage`/`GpuMemoryBuffer`,
    so true Chromium-GPU zero-copy would need a Chromium patch.

## Electron shared textures (macOS)

Electron 44's `sharedTexture.importSharedTexture` accepts a macOS `handle.ioSurface` Buffer that
holds the `IOSurfaceRef` pointer, valid in the process that imports it. The desktop app uses this:
`demos/mixer/desktop/receiver.cc` receives the `SurfaceInfo` and Mach right, looks the surface up
with `IOSurfaceLookupFromMachPort`, and returns the pointer; `monitors.cjs` imports it and ACKs on
`allReferencesReleased`, exactly as the Linux `nativePixmap` path does with a DMA-BUF fd.

The surface must carry a real `kIOSurfacePixelFormat` fourcc (`'BGRA'` as a CFNumber). A CFString
there is ignored, `IOSurfaceGetPixelFormat` reads back 0, and Chromium rejects the import with
"IOSurface pixel format does not match specified shared image format".

## Bootstrap note

`bootstrap_register`/`bootstrap_look_up` are deprecated but need no launchd plist and work for
non-sandboxed same-user processes. They are isolated in
[`src/ipc/MachPortChannel.hpp`](../src/ipc/MachPortChannel.hpp); if that changes, the helper can move
to an XPC Mach service (a launchd `MachServices` entry) without touching the nodes.

## Demo

    demos/iosurface-monitor/build.sh
    PYTHONPATH=. python3 demos/iosurface-monitor/monitor.py --device "<card>" --seconds 20
    # browser input:
    demos/iosurface-browser/build.sh
    AVP_SURFACE_SOCKET=/tmp/page.sock AVP_SURFACE_URL=https://example.com npm --prefix demos/iosurface-browser start

`monitor.py --file` keeps the legacy publish-file mode.
