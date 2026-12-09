// Electron main: render a page offscreen and publish it into an iosurface_source.
//
//   AVP_SURFACE_SOCKET=/tmp/page.sock AVP_SURFACE_URL=https://example.com npm start
//
// The page lives in an offscreen BrowserWindow: Chromium paints into its own GPU surface with no
// window and no display server involvement, and the paint event hands us a NativeImage whose BGRA
// bytes are copied once into an IOSurface. The hand-off to avplumber is zero-copy (IOSurface Mach
// right, acknowledged per frame). A static page paints once; repeat_last_frame carries it.
const { app, BrowserWindow } = require('electron');
const addon = require('./build/Release/iosurface_browser.node');

const socket = process.env.AVP_SURFACE_SOCKET;
const url = process.env.AVP_SURFACE_URL || 'about:blank';
const fps = Math.max(1, Number(process.env.AVP_SURFACE_FPS || 30));
const width = Math.max(16, Number(process.env.AVP_SURFACE_WIDTH || 640));
const height = Math.max(16, Number(process.env.AVP_SURFACE_HEIGHT || 360));
// A key or a blended layer needs the page's own alpha; an opaque page paints every pixel.
const transparent = process.env.AVP_SURFACE_OPAQUE !== '1';
const minInterval = 1000 / fps;
const started = process.hrtime.bigint();

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// The mixer spawns this process with the graph; its iosurface_source may not be listening yet.
async function connectPublisher() {
  for (;;) {
    try {
      return addon.open(socket);
    } catch (error) {
      await sleep(200);
    }
  }
}

app.whenReady().then(async () => {
  if (!socket) {
    console.error('AVP_SURFACE_SOCKET is required');
    app.quit();
    return;
  }
  if (process.platform === 'darwin' && app.dock) app.dock.hide();   // a capture daemon, not an app
  const publisher = await connectPublisher();
  const win = new BrowserWindow({
    width,
    height,
    show: false,
    frame: false,
    transparent,
    backgroundColor: transparent ? '#00000000' : '#ff000000',
    webPreferences: { offscreen: true, backgroundThrottling: false },
  });
  if (typeof win.webContents.setFrameRate === 'function') win.webContents.setFrameRate(fps);
  let lastPaint = 0;
  win.webContents.on('paint', (_event, _dirty, image) => {
    if (!image || image.getSize().width <= 0) return;   // the initial empty-paint event
    const now = performance.now();
    if (lastPaint && now - lastPaint < minInterval - 1) return;   // the page may paint faster than the source needs
    lastPaint = now;
    const { width: w, height: h } = image.getSize();
    if (process.env.AVP_SURFACE_DEBUG) console.log('paint', w, h);
    addon.push(publisher, image.toBitmap(), w, h, Number(process.hrtime.bigint() - started));
  });
  try {
    await win.loadURL(url);
  } catch (error) {
    console.error('loadURL failed:', error);
  }
  if (process.env.AVP_SURFACE_DEBUG) console.log('loaded', url);
  lastPaint = 0;   // the loaded page's first paint must not be throttled behind the blank one
  win.webContents.invalidate();
  app.on('before-quit', () => addon.close(publisher));
});

app.on('window-all-closed', () => app.quit());
