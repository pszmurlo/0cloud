/// <reference lib="webworker" />
// On-device AI worker core: CLIP (MobileCLIP-S0) embeddings, thumbnails, palettes, Whisper.
// Built twice (see ml.worker.ts and ml-jsep.worker.ts), once per ONNX Runtime WebGPU engine.
import type * as TF from '@huggingface/transformers';
import { expose, emit, transfer } from '../lib/rpc';
import { extractPalette } from '../lib/color';

/**
 * native: ORT's newest WebGPU engine (C++ EP over WebGPU). Fastest when it works, but young:
 *   any WebGPU failure is reported as ENGINE_FAILED so the main thread can switch engines.
 * jsep: ORT's mature JavaScript WebGPU engine. Falls back to WASM inside the worker.
 */
export type Engine = 'native' | 'jsep';
export const ENGINE_FAILED = 'ENGINE_FAILED';

export function startMl(T: typeof TF, engine: Engine) {
const { env, AutoTokenizer, AutoProcessor, CLIPTextModelWithProjection, CLIPVisionModelWithProjection, RawImage, pipeline } = T;
const ortVersion: string = (env.backends.onnx as any).versions?.web ?? '';
if (engine === 'jsep') {
  // onnxruntime-web/webgpu is swapped for the JSEP build in this worker (see vite.config.ts),
  // so point ORT at the matching binaries instead of the asyncify ones Transformers.js picks.
  const ort: any = env.backends.onnx;
  const base = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ortVersion}/dist/`;
  ort.wasm.wasmPaths = { mjs: `${base}ort-wasm-simd-threaded.jsep.mjs`, wasm: `${base}ort-wasm-simd-threaded.jsep.wasm` };
}
/** Network errors are not the engine's fault; everything else on WebGPU is. */
const engineFailure = (err: any) => {
  const msg = String(err?.message ?? err);
  if (msg.startsWith(ENGINE_FAILED)) return err;
  if (/fetch|network|load failed|\b40[34]\b/i.test(msg)) return err;
  return new Error(`${ENGINE_FAILED} ${msg}`);
};

env.allowLocalModels = false;
env.useBrowserCache = true;

const CLIP_ID = 'Xenova/mobileclip_s0';
const ASR_ID = 'onnx-community/whisper-tiny';

type Device = 'webgpu' | 'wasm';
let device: Device = 'wasm';
let deviceReady: Promise<Device> | null = null;

async function detectDevice(): Promise<Device> {
  try {
    const gpu = (navigator as any).gpu;
    if (gpu) {
      const adapter = await gpu.requestAdapter();
      if (adapter) return 'webgpu';
    }
  } catch {}
  return 'wasm';
}

const progress = (scope: string) => (p: any) => {
  if (p.status === 'progress' || p.status === 'done' || p.status === 'initiate') {
    emit('model-progress', { scope, file: p.file, loaded: p.loaded ?? 0, total: p.total ?? 0, status: p.status });
  }
};

let tokenizer: any, textModel: any, processor: any, visionModel: any;
let textReady: Promise<void> | null = null;
let visionReady: Promise<void> | null = null;
let asr: any = null;
let asrReady: Promise<void> | null = null;

async function getDevice() {
  if (!deviceReady) deviceReady = detectDevice().then((d) => (device = d));
  return deviceReady;
}

/**
 * Load a model on the best device. WebGPU can expose an adapter yet still fail at
 * execution time (driver bugs, software adapters), so we smoke-test it and drop to WASM.
 */
async function withFallback<T>(load: (d: Device) => Promise<T>, test?: (m: T) => Promise<unknown>): Promise<T> {
  const d = await getDevice();
  try {
    const m = await load(d);
    // Run the smoke test twice: some engines only surface a failed shader compile on the next run.
    if (d === 'webgpu' && test) { await test(m); await test(m); }
    return m;
  } catch (err) {
    if (d === 'wasm') throw err;
    if (engine === 'native') throw engineFailure(err);
    console.warn('WebGPU unusable here, falling back to WASM', err);
    device = 'wasm';
    deviceReady = Promise.resolve('wasm');
    emit('device', { device, engine, reason: String((err as any)?.message ?? err) });
    return load('wasm');
  }
}

/**
 * Some GPUs/drivers pass the load-time smoke test and then fail on real inputs
 * (e.g. "setPipeline ... is not of type 'GPUComputePipeline'"). When a WebGPU run
 * throws, drop every model, reload on WASM and retry the call once.
 */
let generation = 0;
async function disposeModels() {
  const ms = [textModel, visionModel, asr];
  textModel = visionModel = asr = null;
  textReady = visionReady = asrReady = null;
  for (const m of ms) {
    try { await m?.dispose?.(); } catch {}
  }
}
async function gpuSafe<T>(run: () => Promise<T>): Promise<T> {
  await getDevice();
  const g = generation, d = device;
  try {
    return await run();
  } catch (err: any) {
    if (d !== 'webgpu') throw err;
    if (engine === 'native') throw engineFailure(err);
    if (g === generation) {
      generation++;
      console.warn('WebGPU failed during inference, switching to WASM', err);
      device = 'wasm';
      deviceReady = Promise.resolve('wasm');
      await disposeModels();
      emit('device', { device, engine, reason: String(err?.message ?? err) });
    }
    return run();
  }
}

function ensureText() {
  if (!textReady)
    textReady = (async () => {
      tokenizer = await AutoTokenizer.from_pretrained(CLIP_ID, { progress_callback: progress('clip') });
      textModel = await withFallback(
        (d) => CLIPTextModelWithProjection.from_pretrained(CLIP_ID, { device: d, dtype: 'q8', progress_callback: progress('clip') } as any),
        (m: any) => m(tokenizer(['test'], { padding: 'max_length', truncation: true })),
      );
    })();
  return textReady;
}

function ensureVision() {
  if (!visionReady)
    visionReady = (async () => {
      processor = await AutoProcessor.from_pretrained(CLIP_ID, { progress_callback: progress('clip') } as any);
      visionModel = await withFallback(
        (d) => CLIPVisionModelWithProjection.from_pretrained(CLIP_ID, { device: d, dtype: 'fp32', progress_callback: progress('clip') } as any),
        async (m: any) => m(await processor(new RawImage(new Uint8ClampedArray(64 * 64 * 3).fill(128), 64, 64, 3))),
      );
    })();
  return visionReady;
}

function ensureAsr() {
  if (!asrReady)
    asrReady = (async () => {
      asr = await withFallback(
        (d) =>
          pipeline('automatic-speech-recognition', ASR_ID, {
            device: d,
            dtype: d === 'webgpu' ? { encoder_model: 'fp32', decoder_model_merged: 'q4' } : 'q8',
            progress_callback: progress('whisper'),
          } as any),
        (p: any) => p(new Float32Array(16000)),
      );
    })();
  return asrReady;
}

function normalize(v: Float32Array) {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  s = Math.sqrt(s) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= s;
  return v;
}

const embedTexts = (texts: string[]) => gpuSafe(() => embedTextsOnce(texts));
async function embedTextsOnce(texts: string[]): Promise<Float32Array[]> {
  await ensureText();
  const out: Float32Array[] = [];
  const B = 32;
  for (let i = 0; i < texts.length; i += B) {
    const chunk = texts.slice(i, i + B);
    const inputs = tokenizer(chunk, { padding: 'max_length', truncation: true });
    const { text_embeds } = await textModel(inputs);
    const d = text_embeds.dims[1];
    const data = text_embeds.data as Float32Array;
    for (let j = 0; j < chunk.length; j++) out.push(normalize(Float32Array.from(data.subarray(j * d, (j + 1) * d))));
  }
  return out;
}

/** Long text (PDF / transcripts): embed a few windows and average, so meaning beyond 77 tokens counts. */
async function embedLongText(text: string): Promise<Float32Array | null> {
  const clean = text.replace(/\s+/g, ' ').trim();
  if (clean.length < 3) return null;
  const words = clean.split(' ');
  const windows: string[] = [];
  for (let i = 0; i < words.length && windows.length < 6; i += 45) windows.push(words.slice(i, i + 50).join(' '));
  const vecs = await embedTexts(windows);
  const acc = new Float32Array(vecs[0].length);
  vecs.forEach((v, k) => {
    const w = k === 0 ? 2 : 1; // the opening usually carries the topic
    for (let i = 0; i < v.length; i++) acc[i] += v[i] * w;
  });
  return normalize(acc);
}

async function canvasBlob(c: OffscreenCanvas, q = 0.82) {
  try {
    return await c.convertToBlob({ type: 'image/webp', quality: q });
  } catch {
    return await c.convertToBlob({ type: 'image/jpeg', quality: q });
  }
}

function fit(w: number, h: number, max: number) {
  const s = Math.min(1, max / Math.max(w, h));
  return [Math.max(1, Math.round(w * s)), Math.max(1, Math.round(h * s))];
}

async function processImage({ blob, wantEmbedding = true }: { blob: Blob; wantEmbedding?: boolean }) {
  let bmp: ImageBitmap;
  try {
    bmp = await createImageBitmap(blob);
  } catch {
    const t = blob.type || 'this format';
    throw new Error(/hei[cf]/i.test(t) ? 'HEIC images can\'t be decoded by this browser' : `the file is damaged or this browser can't decode ${t}`);
  }
  const { width: W, height: H } = bmp;

  // Thumbnail (grid + canvas) and preview (inspector).
  const [tw, th] = fit(W, H, 420);
  const tc = new OffscreenCanvas(tw, th);
  const tctx = tc.getContext('2d')!;
  tctx.imageSmoothingQuality = 'high';
  tctx.drawImage(bmp, 0, 0, tw, th);
  const thumb = await canvasBlob(tc, 0.8);

  const [pw, ph] = fit(W, H, 1600);
  let preview: Blob;
  if (pw === tw && ph === th) preview = thumb;
  else {
    const pc = new OffscreenCanvas(pw, ph);
    const pctx = pc.getContext('2d')!;
    pctx.imageSmoothingQuality = 'high';
    pctx.drawImage(bmp, 0, 0, pw, ph);
    preview = await canvasBlob(pc, 0.86);
  }

  // Palette from a 64px downsample.
  const [sw, sh] = fit(W, H, 64);
  const sc = new OffscreenCanvas(sw, sh);
  const sctx = sc.getContext('2d', { willReadFrequently: true })!;
  sctx.drawImage(bmp, 0, 0, sw, sh);
  const palette = extractPalette(sctx.getImageData(0, 0, sw, sh).data, 6);

  let embedding: Float32Array | null = null;
  if (wantEmbedding) {
    // CLIP input from the thumbnail (>= 256px on short side is plenty for 256px MobileCLIP).
    const [cw, ch] = fit(W, H, 512);
    const cc = new OffscreenCanvas(cw, ch);
    const cctx = cc.getContext('2d', { willReadFrequently: true })!;
    cctx.drawImage(bmp, 0, 0, cw, ch);
    const id = cctx.getImageData(0, 0, cw, ch);
    const raw = new RawImage(id.data, cw, ch, 4).rgb();
    try {
      embedding = await gpuSafe(async () => {
        await ensureVision();
        const { image_embeds } = await visionModel(await processor(raw));
        return normalize(Float32Array.from(image_embeds.data as Float32Array));
      });
    } catch (err: any) {
      bmp.close();
      if (String(err?.message).startsWith(ENGINE_FAILED)) throw err;
    throw new Error(`AI vision model failed: ${err?.message ?? err}`);
    }
  }
  bmp.close();
  const list: Transferable[] = embedding ? [embedding.buffer] : [];
  return transfer({ width: W, height: H, thumb, preview, palette, embedding }, list);
}

async function transcribe(a: { pcm: Float32Array; language?: string }) {
  return gpuSafe(() => transcribeOnce(a));
}
async function transcribeOnce({ pcm, language }: { pcm: Float32Array; language?: string }) {
  await ensureAsr();
  const out = await asr(pcm, {
    chunk_length_s: 30,
    stride_length_s: 5,
    return_timestamps: false,
    language: language || 'english',
    task: 'transcribe',
  });
  const text = (Array.isArray(out) ? out.map((o: any) => o.text).join(' ') : out.text ?? '').trim();
  return { text };
}

expose({
  async init() {
    const d = await getDevice();
    const isolated = (self as any).crossOriginIsolated ?? false;
    return { device: d, engine, ortVersion, isolated, threads: navigator.hardwareConcurrency };
  },
  async warm() {
    await Promise.all([ensureText(), ensureVision()]);
    return { device };
  },
  async embedTexts({ texts }: { texts: string[] }) {
    const v = await embedTexts(texts);
    return transfer(v, v.map((x) => x.buffer));
  },
  async embedLongText({ text }: { text: string }) {
    const v = await embedLongText(text);
    return v ? transfer(v, [v.buffer]) : null;
  },
  processImage,
  transcribe,
  device: () => device,
});
}
