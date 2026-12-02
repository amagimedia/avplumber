import type { IpcBridge } from './IpcBridge';

const WORKLET_NAME = 'dma-collector';

/**
 * Inline AudioWorkletProcessor source (runs in the AudioWorklet global scope,
 * which is a separate JS world). Batches interleaved float32 PCM into chunks
 * of `batchSamples` frames and `postMessage`s them back to the renderer.
 */
const WORKLET_SOURCE = `
class DmaCollectorProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.batchSamples = (options && options.processorOptions && options.processorOptions.batchSamples) || 1024;
    this.buffer = new Float32Array(this.batchSamples * 2);
    this.offset = 0;
    this.channels = 0;
  }
  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const ch = input.length;
    if (ch !== this.channels) {
      this.channels = ch;
      this.buffer = new Float32Array(this.batchSamples * ch);
      this.offset = 0;
    }
    const frames = input[0].length;
    for (let i = 0; i < frames; i++) {
      for (let c = 0; c < ch; c++) {
        const lane = input[c];
        this.buffer[this.offset++] = lane ? lane[i] : 0;
      }
      if (this.offset >= this.buffer.length) {
        const chunk = this.buffer.slice(0);
        this.port.postMessage({ pcm: chunk.buffer, channels: ch, sampleRate, frames: this.batchSamples }, [chunk.buffer]);
        this.offset = 0;
      }
    }
    return true;
  }
}
registerProcessor(${JSON.stringify(WORKLET_NAME)}, DmaCollectorProcessor);
`;

export interface AudioCapturePipelineOptions {
  readonly windowId: string;
  readonly bridge: IpcBridge;
}

export class AudioCapturePipeline {
  private readonly opts: AudioCapturePipelineOptions;
  private collectorReady: Promise<AudioContext> | null = null;
  private collector: AudioWorkletNode | null = null;
  private masterGain: GainNode | null = null;
  // Web Audio permits one MediaElementAudioSourceNode per element, also after DOM reinsertion.
  private readonly elementSources = new WeakMap<HTMLMediaElement, MediaElementAudioSourceNode>();
  private readonly unbind = new WeakMap<HTMLMediaElement, () => void>();
  private installed = false;

  constructor(opts: AudioCapturePipelineOptions) {
    this.opts = opts;
  }

  public install(): void {
    if (this.installed) return;
    this.installed = true;
    const ready = (): void => {
      // The mixer can connect before the page adds its first media element.
      void this.ensureCollector().catch(() => {});
      document.querySelectorAll<HTMLMediaElement>('audio,video').forEach((el) => this.syncElement(el));
    };
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', ready, { once: true });
    } else {
      ready();
    }
    const observer = new MutationObserver((mutations) => {
      for (const m of mutations) {
        m.removedNodes.forEach((node) => this.scanNode(node));
        m.addedNodes.forEach((node) => this.scanNode(node));
      }
    });
    observer.observe(document, { childList: true, subtree: true });
  }

  private scanNode(node: Node): void {
    if (node instanceof HTMLMediaElement) this.syncElement(node);
    if (node instanceof Element) {
      node.querySelectorAll<HTMLMediaElement>('audio,video').forEach((el) => this.syncElement(el));
    }
  }

  private syncElement(el: HTMLMediaElement): void {
    if (!el.isConnected) {
      this.unbind.get(el)?.();
      this.unbind.delete(el);
      return;
    }
    if (this.unbind.has(el)) return;
    void this.ensureCollector()
      .then((ctx) => {
        if (el.isConnected && !this.unbind.has(el)) this.unbind.set(el, this.connectStream(ctx, el));
      })
      .catch(() => {});
  }

  private connectStream(ctx: AudioContext, el: HTMLMediaElement): () => void {
    const listeners = new AbortController();
    const options = { signal: listeners.signal };
    const gain = ctx.createGain();
    gain.connect(this.masterGain!);
    const updateGain = (): void => {
      gain.gain.value = el.muted || el.paused ? 0 : el.volume;
    };
    for (const event of ['volumechange', 'play', 'pause']) el.addEventListener(event, updateGain, options);
    updateGain();

    let stream: MediaStream | null = null;
    const sources = new Map<MediaStreamTrack, MediaStreamAudioSourceNode>();
    const updateTracks = (): void => {
      const tracks = stream?.getAudioTracks() ?? [];
      for (const [track, node] of sources) {
        if (!tracks.includes(track)) {
          node.disconnect();
          sources.delete(track);
        }
      }
      for (const track of tracks) {
        if (sources.has(track)) continue;
        const source = ctx.createMediaStreamSource(new MediaStream([track]));
        source.connect(gain);
        sources.set(track, source);
      }
    };
    let fileSource: MediaElementAudioSourceNode | undefined;
    const disconnect = (): void => {
      fileSource?.disconnect(this.masterGain!);
      fileSource = undefined;
      stream?.removeEventListener('addtrack', updateTracks);
      stream?.removeEventListener('removetrack', updateTracks);
      stream = null;
    };
    const bind = (): void => {
      disconnect();
      if (el.srcObject instanceof MediaStream) {
        stream = el.srcObject;
      } else if (el.currentSrc) {
        try {
          fileSource = this.elementSources.get(el);
          if (!fileSource) {
            fileSource = ctx.createMediaElementSource(el);
            fileSource.connect(ctx.destination);
            this.elementSources.set(el, fileSource);
          }
          // The element source already follows playback, mute and volume.
          fileSource.connect(this.masterGain!);
        } catch {
          // A page may already own the element's Web Audio source.
          try {
            stream = (el as HTMLMediaElement & { captureStream(): MediaStream }).captureStream();
          } catch {
            // The current resource may prohibit capture. A subsequent load retries.
          }
        }
      }
      stream?.addEventListener('addtrack', updateTracks);
      stream?.addEventListener('removetrack', updateTracks);
      updateTracks();
    };
    el.addEventListener('loadedmetadata', bind, options);
    el.addEventListener('emptied', bind, options);
    bind();
    return () => {
      listeners.abort();
      disconnect();
      updateTracks();
      gain.disconnect();
    };
  }

  /**
   * Elements bound in the same tick share one pending setup; each would otherwise build its own
   * AudioContext and collector, and connecting across contexts throws. A failed setup is retried.
   */
  private ensureCollector(): Promise<AudioContext> {
    this.collectorReady ??= this.createCollector().catch((err: unknown) => {
      this.collectorReady = null;
      throw err;
    });
    return this.collectorReady;
  }

  private async createCollector(): Promise<AudioContext> {
    const ctx = new AudioContext({ sampleRate: 48000 });
    const blob = new Blob([WORKLET_SOURCE], { type: 'application/javascript' });
    const url = URL.createObjectURL(blob);
    try {
      await ctx.audioWorklet.addModule(url);
    } finally {
      URL.revokeObjectURL(url);
    }
    const collector = new AudioWorkletNode(ctx, WORKLET_NAME, {
      channelCount: 2,
      channelCountMode: 'explicit',
      numberOfInputs: 1,
      numberOfOutputs: 0,
      processorOptions: { batchSamples: 1024 },
    });
    collector.port.onmessage = (event: MessageEvent) => this.handleWorkletMessage(event);
    const masterGain = ctx.createGain();
    masterGain.gain.value = 1.0;
    masterGain.connect(collector);
    // Keep the headerless PCM socket clocked, including during navigation to a silent page.
    const silence = ctx.createConstantSource();
    silence.offset.value = 0;
    silence.connect(masterGain);
    silence.start();
    this.collector = collector;
    this.masterGain = masterGain;
    return ctx;
  }

  private handleWorkletMessage(event: MessageEvent): void {
    const data = event.data as {
      pcm: ArrayBuffer;
      channels: number;
      sampleRate: number;
      frames: number;
    };
    if (!(data.pcm instanceof ArrayBuffer)) return;
    this.opts.bridge.sendAudioFrameDirect({
      windowId: this.opts.windowId,
      pcm: new Uint8Array(data.pcm),
      sampleRate: data.sampleRate,
      channels: data.channels,
      timestampNs: BigInt(Date.now()) * 1_000_000n,
    });
  }
}
