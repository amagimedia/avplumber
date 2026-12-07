import { afterEach, describe, expect, it, vi } from 'vitest';
import { AudioCapturePipeline } from '../../../src/preload/AudioCapturePipeline';
import type { IpcBridge } from '../../../src/preload/IpcBridge';

// Minimal Web Audio graph: like the real API, connecting nodes of different contexts throws.
class FakeNode {
  public readonly inputs: FakeNode[] = [];
  public readonly disconnect = vi.fn();
  constructor(public readonly context: FakeAudioContext) {}
  public connect(target: FakeNode): void {
    if (target.context !== this.context) throw new Error('InvalidAccessError');
    target.inputs.push(this);
  }
}

class FakeGainNode extends FakeNode {
  public readonly gain = { value: 0 };
}

class FakeAudioWorkletNode extends FakeNode {
  public static readonly created: FakeAudioWorkletNode[] = [];
  public readonly port: { onmessage: unknown } = { onmessage: null };
  constructor(context: FakeAudioContext) {
    super(context);
    FakeAudioWorkletNode.created.push(this);
  }
}

class FakeStream extends EventTarget {
  constructor(public tracks: object[]) { super(); }
  public getAudioTracks(): object[] { return this.tracks; }
}

class FakeAudioContext {
  public static readonly created: FakeAudioContext[] = [];
  public readonly createMediaStreamSource = vi.fn((_stream: FakeStream) => new FakeNode(this));
  public readonly destination = new FakeNode(this);
  public readonly audioWorklet = { addModule: (_url: string) => Promise.resolve() };
  constructor() {
    FakeAudioContext.created.push(this);
  }
  public readonly createMediaElementSource = vi.fn((_el: unknown) => new FakeNode(this));
  public createConstantSource() {
    return Object.assign(new FakeNode(this), { offset: { value: 1 }, start: vi.fn() });
  }
  public createGain(): FakeGainNode {
    return new FakeGainNode(this);
  }
}

describe('AudioCapturePipeline', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    FakeAudioContext.created.length = 0;
    FakeAudioWorkletNode.created.length = 0;
  });

  it('mixes a file and a live element, following track and stream replacement', async () => {
    const file = Object.assign(new EventTarget(), { isConnected: true, currentSrc: 'clip.wav' });
    const first = new FakeStream([{}]);
    const live = Object.assign(new EventTarget(), { isConnected: true, srcObject: first, volume: 1 });
    vi.stubGlobal('MediaStream', FakeStream);
    vi.stubGlobal('AudioContext', FakeAudioContext);
    vi.stubGlobal('AudioWorkletNode', FakeAudioWorkletNode);
    vi.stubGlobal(
      'MutationObserver',
      class {
        public observe = vi.fn();
      },
    );
    vi.stubGlobal('document', {
      readyState: 'complete',
      documentElement: {},
      querySelectorAll: () => [file, live],
    });
    const bridge = { sendAudioFrameDirect: vi.fn() } as unknown as IpcBridge;

    new AudioCapturePipeline({ windowId: 'w', bridge }).install();
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(FakeAudioContext.created).toHaveLength(1);
    expect(FakeAudioWorkletNode.created).toHaveLength(1);
    const masterGain = FakeAudioWorkletNode.created[0]?.inputs[0];
    const ctx = FakeAudioContext.created[0]!;
    expect(masterGain?.inputs).toContain(ctx.createMediaElementSource.mock.results[0]!.value);
    const streamGain = masterGain?.inputs.find(node => node.inputs.length > 0) as FakeGainNode;
    expect(streamGain.inputs).toEqual([ctx.createMediaStreamSource.mock.results[0]!.value]);
    expect(streamGain.gain.value).toBe(1);

    first.tracks = [{}];
    first.dispatchEvent(new Event('addtrack'));
    expect(ctx.createMediaStreamSource.mock.results[0]!.value.disconnect).toHaveBeenCalledOnce();
    live.srcObject = new FakeStream([{}]);
    live.dispatchEvent(new Event('loadedmetadata'));
    expect(ctx.createMediaStreamSource.mock.results[1]!.value.disconnect).toHaveBeenCalledOnce();
    expect(ctx.createMediaStreamSource.mock.calls[2]![0].tracks).toEqual(live.srcObject.tracks);
    first.dispatchEvent(new Event('addtrack'));
    expect(ctx.createMediaStreamSource).toHaveBeenCalledTimes(3);
    live.volume = 0.4;
    live.dispatchEvent(new Event('volumechange'));
    expect(streamGain.gain.value).toBe(0.4);
  });
});
