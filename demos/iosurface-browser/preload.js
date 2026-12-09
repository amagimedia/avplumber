// Capture the page's audio for the mixer's browser-source audio socket.
//
// The main process listens on AVP_SURFACE_AUDIO_SOCKET and avplumber's input reads raw f32le
// stereo at 48 kHz from it (pyplumber.mixer.inputs.build_browser_audio). Media elements are
// routed through one AudioContext, an AudioWorklet batches 1024 interleaved frames, and a
// constant source of silence keeps the stream clocked on a silent page. Mirrors dma-browser's
// AudioCapturePipeline; a page that already owns an element's Web Audio source falls back to
// captureStream().
const { ipcRenderer } = require('electron');

const SAMPLE_RATE = 48000;
const BATCH_SAMPLES = 1024;

const WORKLET_SOURCE = `
class AvpAudioCollector extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.batch = (options && options.processorOptions && options.processorOptions.batchSamples) || 1024;
    this.buffer = new Float32Array(this.batch * 2);   // interleaved stereo
    this.offset = 0;
  }
  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const frames = input[0].length;
    for (let i = 0; i < frames; i++) {
      const left = input[0] ? input[0][i] : 0;
      const right = input[1] ? input[1][i] : left;
      this.buffer[this.offset++] = left;
      this.buffer[this.offset++] = right;
      if (this.offset >= this.buffer.length) {
        const chunk = this.buffer.slice(0);
        this.port.postMessage({ pcm: chunk.buffer, frames: this.batch }, [chunk.buffer]);
        this.offset = 0;
      }
    }
    return true;
  }
}
registerProcessor('avp-audio-collector', AvpAudioCollector);
`;

const enabled = Boolean(process.env.AVP_SURFACE_AUDIO_SOCKET);
const debug = (message) => {
  if (process.env.AVP_SURFACE_DEBUG) ipcRenderer.send('iosurface-audio-debug', message);
};
const elementSources = new WeakMap();   // one MediaElementAudioSourceNode per element, ever
const bindings = new WeakMap();
let contextPromise = null;
let collector = null;
let master = null;
let installed = false;

function ensureCollector() {
  contextPromise ??= createCollector().catch((error) => {
    contextPromise = null;
    throw error;
  });
  return contextPromise;
}

async function createCollector() {
  const context = new AudioContext({ sampleRate: SAMPLE_RATE });
  const url = URL.createObjectURL(new Blob([WORKLET_SOURCE], { type: 'application/javascript' }));
  try {
    await context.audioWorklet.addModule(url);
  } finally {
    URL.revokeObjectURL(url);
  }
  const node = new AudioWorkletNode(context, 'avp-audio-collector', {
    channelCount: 2,
    channelCountMode: 'explicit',
    numberOfInputs: 1,
    numberOfOutputs: 0,
    processorOptions: { batchSamples: BATCH_SAMPLES },
  });
  node.port.onmessage = (event) => {
    const data = event.data;
    if (!(data.pcm instanceof ArrayBuffer)) return;
    if (!node.sentFirstChunk) {
      node.sentFirstChunk = true;
      debug(`first pcm chunk, ${data.frames} frames`);
    }
    ipcRenderer.send('iosurface-audio', {
      pcm: new Uint8Array(data.pcm),
      channels: 2,
      sampleRate: context.sampleRate,
    });
  };
  const gain = context.createGain();
  gain.connect(node);
  // A page with no media element still leaves a clocked stream of silence.
  const silence = context.createConstantSource();
  silence.offset.value = 0;
  silence.connect(gain);
  silence.start();
  context.resume().then(() => debug(`audio context ${context.state}`)).catch(() => {});
  debug(`collector ready (${context.sampleRate} Hz)`);
  collector = node;
  master = gain;
  return context;
}

function scan(node) {
  if (node instanceof HTMLMediaElement) bind(node);
  if (node instanceof Element) node.querySelectorAll('audio,video').forEach(bind);
}

function bind(element) {
  if (!element.isConnected) {
    bindings.get(element)?.();
    bindings.delete(element);
    return;
  }
  if (bindings.has(element)) return;
  debug(`binding <${element.tagName.toLowerCase()}> ${element.currentSrc.slice(0, 80)}`);
  ensureCollector()
    .then((context) => {
      if (element.isConnected && !bindings.has(element)) {
        bindings.set(element, connect(context, element));
      }
    })
    .catch(() => {});
}

function connect(context, element) {
  const listeners = new AbortController();
  const signal = listeners.signal;
  const gain = context.createGain();
  gain.connect(master);
  const updateGain = () => {
    gain.gain.value = element.muted || element.paused ? 0 : element.volume;
  };
  for (const event of ['volumechange', 'play', 'pause']) element.addEventListener(event, updateGain, signal);
  updateGain();
  try {
    element.autoplay = true;
    element.play?.().catch?.(() => {});
  } catch {
    // A page may refuse play; a later gesture or load retries.
  }

  let fileSource = null;
  let stream = null;
  const tracks = new Map();
  const updateTracks = () => {
    const audioTracks = stream?.getAudioTracks() ?? [];
    for (const [track, trackNode] of tracks) {
      if (!audioTracks.includes(track)) {
        trackNode.disconnect();
        tracks.delete(track);
      }
    }
    for (const track of audioTracks) {
      if (tracks.has(track)) continue;
      const trackNode = context.createMediaStreamSource(new MediaStream([track]));
      trackNode.connect(gain);
      tracks.set(track, trackNode);
    }
  };
  const disconnect = () => {
    for (const trackNode of tracks.values()) trackNode.disconnect();
    tracks.clear();
    stream?.removeEventListener('addtrack', updateTracks);
    stream?.removeEventListener('removetrack', updateTracks);
    stream = null;
    fileSource = null;
  };
  const rebind = () => {
    disconnect();
    if (element.srcObject instanceof MediaStream) {
      stream = element.srcObject;
    } else if (element.currentSrc) {
      try {
        fileSource = elementSources.get(element);
        if (!fileSource) {
          fileSource = context.createMediaElementSource(element);
          elementSources.set(element, fileSource);
        }
        fileSource.connect(gain);
      } catch {
        try {
          stream = element.captureStream();
        } catch {
          // The current resource may prohibit capture; a later load retries.
        }
      }
    }
    stream?.addEventListener('addtrack', updateTracks);
    stream?.addEventListener('removetrack', updateTracks);
    updateTracks();
  };
  element.addEventListener('loadedmetadata', rebind, signal);
  element.addEventListener('emptied', rebind, signal);
  rebind();
  return () => {
    listeners.abort();
    disconnect();
    gain.disconnect();
  };
}

function install() {
  if (installed) return;
  installed = true;
  const ready = () => {
    const media = document.querySelectorAll('audio,video');
    debug(`ready: ${media.length} media element(s)`);
    ensureCollector().catch(() => {});
    media.forEach(bind);
  };
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', ready, { once: true });
  } else {
    ready();
  }
  new MutationObserver((mutations) => {
    for (const mutation of mutations) {
      mutation.removedNodes.forEach(scan);
      mutation.addedNodes.forEach(scan);
    }
  }).observe(document, { childList: true, subtree: true });
}

if (enabled) {
  debug(`preload loaded for ${location.href} (${document.readyState})`);
  install();
}
