// Electron main: render a page offscreen and publish it into an iosurface_source.
//
//   AVP_SURFACE_SOCKET=/tmp/page.sock AVP_SURFACE_URL=https://example.com npm start
//
// The page lives in an offscreen BrowserWindow: Chromium paints into its own GPU surface with no
// window and no display server involvement, and the paint event hands us a NativeImage whose BGRA
// bytes are copied once into an IOSurface. The hand-off to avplumber is zero-copy (IOSurface Mach
// right, acknowledged per frame). A static page paints once; repeat_last_frame carries it.
const fs = require('node:fs');
const net = require('node:net');
const path = require('node:path');
const { app, BrowserWindow, ipcMain } = require('electron');
const addon = require('./build/Release/iosurface_browser.node');

const socket = process.env.AVP_SURFACE_SOCKET;
const audioSocket = process.env.AVP_SURFACE_AUDIO_SOCKET || '';
const url = process.env.AVP_SURFACE_URL || 'about:blank';
const fps = Math.max(1, Number(process.env.AVP_SURFACE_FPS || 30));
const width = Math.max(16, Number(process.env.AVP_SURFACE_WIDTH || 640));
const height = Math.max(16, Number(process.env.AVP_SURFACE_HEIGHT || 360));
// A key or a blended layer needs the page's own alpha; an opaque page paints every pixel.
const transparent = process.env.AVP_SURFACE_OPAQUE !== '1';
const minInterval = 1000 / fps;
const started = process.hrtime.bigint();

// A capture daemon: media must start without a gesture, as it does under dma-browser.
app.commandLine.appendSwitch('autoplay-policy', 'no-user-gesture-required');

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// Raw interleaved f32le stereo 48 kHz for pyplumber.mixer.inputs.build_browser_audio: the
// mixer's input connects here as a client, so this process owns the socket.
const MAX_PENDING_BYTES = 8 * 1024 * 1024;   // 8 MiB of backpressure per client
const audioClients = new Set();
let audioServer = null;

function startAudioServer() {
  if (!audioSocket) return;
  try {
    fs.mkdirSync(path.dirname(audioSocket), { recursive: true });
    fs.unlinkSync(audioSocket);
  } catch {
    // no stale socket
  }
  audioServer = net.createServer((connection) => {
    connection.setNoDelay(true);
    const client = { socket: connection, pending: 0, dropped: 0 };
    audioClients.add(client);
    if (process.env.AVP_SURFACE_DEBUG) console.log('audio client connected');
    connection.on('drain', () => { client.pending = connection.writableLength; });
    connection.on('close', () => {
      audioClients.delete(client);
      if (process.env.AVP_SURFACE_DEBUG) console.log('audio client left, dropped', client.dropped);
    });
    connection.on('error', () => {
      audioClients.delete(client);
    });
  });
  audioServer.on('error', (error) => console.error('audio server error:', error.message));
  audioServer.listen(audioSocket, () => {
    if (process.env.AVP_SURFACE_DEBUG) console.log('audio listening', audioSocket);
  });
}

function stopAudioServer() {
  for (const client of audioClients) {
    try { client.socket.destroy(); } catch { /* already gone */ }
  }
  audioClients.clear();
  try { audioServer?.close(); } catch { /* already closed */ }
  audioServer = null;
}

let audioFrames = 0;
let audioLoggedAt = 0;

function publishAudio(frame) {
  const pcm = frame && frame.pcm;
  if (!(pcm instanceof Uint8Array) || pcm.byteLength === 0) return;
  if (process.env.AVP_SURFACE_DEBUG) {
    if (audioFrames === 0) console.log('audio frames arriving, first', pcm.byteLength, 'bytes');
    if (++audioFrames % 240 === 0) {
      const now = performance.now();
      console.log('audio frames', audioFrames, 'clients', audioClients.size,
                  'rate', (240000 / Math.max(now - audioLoggedAt, 1)).toFixed(1), '/s');
      audioLoggedAt = now;
    }
  }
  const bytes = Buffer.from(pcm.buffer, pcm.byteOffset, pcm.byteLength);
  for (const client of audioClients) {
    if (client.pending + bytes.length > MAX_PENDING_BYTES) {
      client.dropped++;
      continue;
    }
    try {
      client.socket.write(bytes);
      client.pending = client.socket.writableLength;
    } catch {
      client.dropped++;
    }
  }
}

ipcMain.on('iosurface-audio', (_event, frame) => publishAudio(frame));
ipcMain.on('iosurface-audio-debug', (_event, message) => {
  if (process.env.AVP_SURFACE_DEBUG) console.log('renderer:', message);
});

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
  startAudioServer();
  const publisher = await connectPublisher();
  const win = new BrowserWindow({
    width,
    height,
    show: false,
    frame: false,
    transparent,
    backgroundColor: transparent ? '#00000000' : '#ff000000',
    webPreferences: {
      offscreen: true,
      backgroundThrottling: false,
      preload: path.join(__dirname, 'preload.js'),
      sandbox: false,   // the preload needs Node to reach the main process's audio socket
      autoplayPolicy: 'no-user-gesture-required',
    },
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
  app.on('before-quit', () => {
    stopAudioServer();
    addon.close(publisher);
  });
});

app.on('window-all-closed', () => app.quit());
