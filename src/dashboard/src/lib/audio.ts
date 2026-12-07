import { classifyClip } from './api';
import type { KeyEvent, Prediction } from './types';

const SAMPLE_RATE = 44_100;
const RING_SECONDS = 3;
const RING_SAMPLES = SAMPLE_RATE * RING_SECONDS; // 132300
const CHUNK_SIZE = 2048;
const CLIP_SAMPLES = 4_410; // 100 ms
const CLIP_PRE_SAMPLES = 1_102;
const CLIP_POST_SAMPLES = 3_308;
const REFRACTORY_MS = 140;

export interface OnsetHandler {
  (ev: KeyEvent): void;
}

interface PendingPeak {
  /** absolute sample index (monotonic, never wrapped) of the peak */
  sample: number;
  /** RMS at the moment of detection — used to pulse the level meter */
  rms: number;
}

export class AudioCapture {
  private ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private processor: ScriptProcessorNode | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private mute: GainNode | null = null;
  private running = false;

  private ring = new Float32Array(RING_SAMPLES);
  private writeIndex = 0;
  private totalSamples = 0;

  private baseline = 0.02;
  private refractoryUntil = 0;
  private armed = true;

  private pendingPeaks: PendingPeak[] = [];
  private counter = 0;

  threshold = 0.08; // user-adjustable via SENSITIVITY slider

  onOnset: OnsetHandler | null = null;
  onLevel: ((rms: number) => void) | null = null;
  onError: ((err: Error) => void) | null = null;

  async start(): Promise<void> {
    if (this.running) return;

    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        sampleRate: SAMPLE_RATE,
        channelCount: 1,
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });

    try {
      this.ctx = new AudioContext({ sampleRate: SAMPLE_RATE });
      if (this.ctx.sampleRate !== SAMPLE_RATE) {
        throw new Error(
          `Audio device runs at ${this.ctx.sampleRate} Hz; ${SAMPLE_RATE} Hz is required`,
        );
      }

      this.source = this.ctx.createMediaStreamSource(this.stream);
      this.processor = this.ctx.createScriptProcessor(CHUNK_SIZE, 1, 1);

      // Zero-gain node: keeps the graph pulling samples WITHOUT playing the
      // mic back through the speakers (direct processor->destination = feedback).
      this.mute = this.ctx.createGain();
      this.mute.gain.value = 0;

      this.processor.onaudioprocess = (e) => {
        this.processChunk(e.inputBuffer.getChannelData(0));
      };

      this.source.connect(this.processor);
      this.processor.connect(this.mute);
      this.mute.connect(this.ctx.destination);

      await this.ctx.resume();
      this.running = true;
    } catch (err) {
      await this.stop();
      throw err;
    }
  }

  private processChunk(chunk: Float32Array): void {
    const firstSample = this.totalSamples;
    let sum = 0;
    let peakMagnitude = -1;
    let peakOffset = 0;

    // Write the whole chunk into the ring and find this chunk's peak.
    for (let i = 0; i < chunk.length; i++) {
      const v = chunk[i];
      this.ring[this.writeIndex] = v;
      this.writeIndex = (this.writeIndex + 1) % RING_SAMPLES;
      sum += v * v;
      const m = Math.abs(v);
      if (m > peakMagnitude) {
        peakMagnitude = m;
        peakOffset = i;
      }
    }
    this.totalSamples += chunk.length;

    const rms = Math.sqrt(sum / chunk.length);

    // Slow-moving baseline — gate so keystrokes don't pollute it.
    if (rms < this.baseline * 1.4) {
      this.baseline = this.baseline * 0.98 + rms * 0.02;
    }

    this.onLevel?.(rms);

    const now = performance.now();
    if (rms > this.baseline + this.threshold && this.armed && now > this.refractoryUntil) {
      this.armed = false;
      this.refractoryUntil = now + REFRACTORY_MS;
      this.pendingPeaks.push({ sample: firstSample + peakOffset, rms });
    }
    if (rms < this.baseline + this.threshold * 0.5) {
      this.armed = true;
    }

    this.flushReadyClips();
  }

  /**
   * A clip is only extractable once the 3308 post-peak samples have actually
   * been captured. Reading them earlier (as a literal reading of the spec
   * suggests) would pull stale data from 3 seconds ago out of the ring.
   */
  private flushReadyClips(): void {
    const ready: PendingPeak[] = [];
    const still: PendingPeak[] = [];
    for (const p of this.pendingPeaks) {
      if (p.sample + CLIP_POST_SAMPLES <= this.totalSamples - 1) ready.push(p);
      else still.push(p);
    }
    this.pendingPeaks = still;
    for (const p of ready) {
      const clip = this.extractClip(p.sample);
      void this.handleOnset(clip, p.rms);
    }
  }

  private extractClip(peakAbs: number): Float32Array {
    const clip = new Float32Array(CLIP_SAMPLES);
    const start = peakAbs - CLIP_PRE_SAMPLES;
    for (let i = 0; i < CLIP_SAMPLES; i++) {
      const abs = start + i;
      if (abs < 0 || abs >= this.totalSamples) {
        clip[i] = 0;
        continue;
      }
      const idx = ((abs % RING_SAMPLES) + RING_SAMPLES) % RING_SAMPLES;
      clip[i] = this.ring[idx];
    }
    return clip;
  }

  private async handleOnset(clip: Float32Array, rms: number): Promise<void> {
    try {
      // Explicit little-endian 32-bit float encoding.
      const pcm = new ArrayBuffer(clip.length * Float32Array.BYTES_PER_ELEMENT);
      const view = new DataView(pcm);
      for (let i = 0; i < clip.length; i++) {
        view.setFloat32(i * Float32Array.BYTES_PER_ELEMENT, clip[i], true);
      }

      const predictions = await classifyClip(pcm);
      const ranked = padToFour(predictions);

      const ev: KeyEvent = {
        id: ++this.counter,
        timestamp: Date.now(),
        top: ranked[0],
        candidates: ranked,
      };
      this.onOnset?.(ev);
      // Pulse the meter so the UI reacts to the detection.
      this.onLevel?.(Math.max(rms, 0.2));
    } catch (err) {
      this.onError?.(err instanceof Error ? err : new Error(String(err)));
    }
  }

  async stop(): Promise<void> {
    this.running = false;
    if (this.processor) this.processor.onaudioprocess = null;
    this.processor?.disconnect();
    this.source?.disconnect();
    this.mute?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    if (this.ctx && this.ctx.state !== 'closed') await this.ctx.close();
    this.ctx = null;
    this.stream = null;
    this.processor = null;
    this.source = null;
    this.mute = null;
    this.pendingPeaks = [];
  }

  get isRunning(): boolean {
    return this.running;
  }
}

function padToFour(predictions: Prediction[]): Prediction[] {
  const four = predictions.slice(0, 4);
  while (four.length < 4) four.push({ key: '—', confidence: 0 });
  return four;
}

export type { Prediction };
