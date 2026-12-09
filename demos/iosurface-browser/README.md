# IOSurface browser producer (macOS)

Publishes an Electron/Chromium page as IOSurfaces into avplumber's
[`iosurface_source`](../../doc/NODES.md#iosurface_source) — the macOS counterpart of the
[DMA-BUF browser input](../../doc/dmabuf.md). The addon connects to the source's socket, receives a
`SurfaceHello`, and sends one `SurfaceInfo` + IOSurface Mach right per frame. The source reads the
surface without copying and acknowledges each frame when the graph lets it go.

```
./build.sh
AVP_SURFACE_SOCKET=/tmp/page.sock AVP_SURFACE_URL=https://example.com npm start
```

`publisher.js` pushes a synthetic pattern and runs under plain Node, so the addon can be checked
without Electron:

```
node publisher.js /tmp/page.sock 3 640 360
```

The full loop — addon → `iosurface_source` → `iosurface_sink` → the Metal viewer — is one command
(needs the viewer built once):

```
PYTHONPATH=. python3 demos/iosurface-browser/roundtrip.py --seconds 15
```

A standard Electron addon cannot reach Chromium's `SharedImage`/`GpuMemoryBuffer`, so the frame is
copied once inside Electron (render → readback → IOSurface). The hand-off to avplumber is
zero-copy. This is the same shape as dma-buf on Linux, where Chromium copies into its capture pool
before handing off.
