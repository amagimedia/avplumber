// Electron main: capture a page and publish it into an iosurface_source.
//
//   AVP_SURFACE_SOCKET=/tmp/page.sock AVP_SURFACE_URL=https://example.com npm start
//
// capturePage() returns a NativeImage; toBitmap() is BGRA on macOS. This is one copy inside
// Electron; the hand-off to avplumber is zero-copy (IOSurface Mach right).
const { app, BrowserWindow } = require('electron');
const addon = require('./build/Release/iosurface_browser.node');

const socket = process.env.AVP_SURFACE_SOCKET;
const url = process.env.AVP_SURFACE_URL || 'about:blank';
const fps = Number(process.env.AVP_SURFACE_FPS || 30);

app.whenReady().then(async () => {
  if (!socket) {
    console.error('AVP_SURFACE_SOCKET is required');
    app.quit();
    return;
  }
  const win = new BrowserWindow({ width: 640, height: 360, show: false });
  await win.loadURL(url);
  const publisher = addon.open(socket);
  const timer = setInterval(async () => {
    try {
      const image = await win.webContents.capturePage();
      const { width, height } = image.getSize();
      addon.push(publisher, image.toBitmap(), width, height, Date.now() * 1e6);
      addon.poll(publisher);
    } catch (error) {
      console.error(error);
    }
  }, 1000 / fps);
  app.on('before-quit', () => {
    clearInterval(timer);
    addon.close(publisher);
  });
});

app.on('window-all-closed', () => app.quit());
