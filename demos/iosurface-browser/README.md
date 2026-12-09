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

The page renders in an offscreen `BrowserWindow`: no window is shown and no display server is
involved. Chromium's paint event hands the frame over as a `NativeImage`; the addon copies its
BGRA bytes once into an IOSurface. A static page paints once; the mixer's `repeat_last_frame`
carries it. `AVP_SURFACE_OPAQUE=1` drops the page's alpha for an opaque capture.

A mixer config with a browser source starts one of these per page itself (headless, on the page's
`iosurface_source` socket); `AVP_ELECTRON` overrides the Electron binary and
`AVP_MIXER_BROWSER_LOG=<prefix>` writes each capture's output to `<prefix>-<id>.log`.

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
copied once inside the offscreen renderer (paint → IOSurface). The hand-off to avplumber is
zero-copy. This is the same shape as dma-buf on Linux, where Chromium copies into its capture pool
before handing off.
