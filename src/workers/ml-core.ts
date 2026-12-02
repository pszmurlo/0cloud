/// <reference lib="webworker" />
// On-device AI worker core: SigLIP 2 image/text embeddings, thumbnails, palettes, Whisper.
// Built twice (see ml.worker.ts and ml-jsep.worker.ts), once per ONNX Runtime WebGPU engine.
import type * as TF from '@huggingface/transformers';
import { expose, emit, transfer } from '../lib/rpc';
import { extractPalette } from '../lib/color';
import { MODEL_ID, TEXT_DTYPE, TEXT_MAX_TOKENS, VISION_DTYPES } from '../lib/models';
import { PROBE_SIZE, PROBE_TEXT, cosine, decodeRef, probePixels } from '../lib/probe';
import { REF_TEXT, REF_VISION } from '../lib/probe-ref';

/**
 * native: ORT's newest WebGPU engine (C++ EP over WebGPU). Fastest when it works, but young:
 *   any WebGPU failure is reported as ENGINE_FAILED so the main thread can switch engines.
 * jsep: ORT's mature JavaScript WebGPU engine. Falls back to WASM inside the worker.
 */
export type Engine = 'native' | 'jsep';
export const ENGINE_FAILED = 'ENGINE_FAILED';

export function startMl(T: typeof TF, engine: Engine) {
const { env, AutoTokenizer, AutoProcessor, SiglipTextModel, SiglipVisionModel, RawImage, pipeline } = T;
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

const ASR_ID = 'onnx-community/whisper-tiny';

type Device = 'webgpu' | 'wasm';
let device: Device = 'wasm';
let gpuF16 = false;
let deviceReady: Promise<Device> | null = null;

async function detectDevice(): Promise<Device> {
  try {
    const gpu = (navigator as any).gpu;
    if (gpu) {
      const adapter = await gpu.requestAdapter();
      if (adapter) {
        gpuF16 = adapter.features.has('shader-f16');
        return 'webgpu';
      }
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
 * execution time (driver bugs, software adapters), or worse, run fine and return wrong
 * numbers. So on WebGPU each model must pass a known-answer test (see lib/probe.ts) before
 * it is used; otherwise that model runs on WASM (or, on the newest engine, the engine is
 * switched). `check` returns the agreement (cosine) with the CPU reference.
 */
const MIN_AGREEMENT = 0.97;
async function withFallback<T>(
  name: string,
  load: (d: Device) => Promise<T>,
  check?: (m: T) => Promise<number>,
  gpuOk = true,
): Promise<T> {
  const d = await getDevice();
  if (d === 'webgpu' && gpuOk) {
    let m: T | undefined;
    try {
      m = await load('webgpu');
      if (check) {
        // Run it twice: some engines only surface a failed shader compile on the next run.
        const agreement = Math.min(await check(m), await check(m));
        if (!(agreement >= MIN_AGREEMENT))
          throw new Error(`the ${name} gave wrong results on WebGPU (${(agreement * 100).toFixed(0)}% agreement with the CPU reference)`);
      }
      return m;
    } catch (err: any) {
      try { await (m as any)?.dispose?.(); } catch {}
      if (engine === 'native') throw engineFailure(err);
      console.warn(`WebGPU unusable for the ${name}, running it on WASM`, err);
      emit('model-device', { model: name, device: 'wasm', engine, reason: String(err?.message ?? err) });
    }
  }
  const m = await load('wasm');
  if (check) {
    const agreement = await check(m);
    if (!(agreement >= MIN_AGREEMENT)) console.error(`The ${name} disagrees with its CPU reference on WASM (${agreement}). Regenerate src/lib/probe-ref.ts.`);
  }
  return m;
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

const tokenize = (texts: string[]) =>
  tokenizer(texts.map((t) => t.toLowerCase()), { padding: 'max_length', truncation: true, max_length: TEXT_MAX_TOKENS });

function ensureText() {
  if (!textReady)
    textReady = (async () => {
      tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID, { progress_callback: progress('clip') });
      const ref = decodeRef(REF_TEXT);
      textModel = await withFallback(
        'search text model',
        (d) => SiglipTextModel.from_pretrained(MODEL_ID, { device: d, dtype: TEXT_DTYPE, progress_callback: progress('clip') } as any),
        async (m: any) => cosine((await m(tokenize([PROBE_TEXT]))).pooler_output.data, ref),
        false, // CPU only: see TEXT_DTYPE in lib/models.ts
      );
    })();
  return textReady;
}

function ensureVision() {
  if (!visionReady)
    visionReady = (async () => {
      processor = await AutoProcessor.from_pretrained(MODEL_ID, { progress_callback: progress('clip') } as any);
      const ref = decodeRef(REF_VISION);
      visionModel = await withFallback(
        'image model',
        (d) => SiglipVisionModel.from_pretrained(MODEL_ID, {
          device: d,
          dtype: d === 'wasm' ? VISION_DTYPES.wasm : gpuF16 ? VISION_DTYPES.gpuF16 : VISION_DTYPES.gpu,
          progress_callback: progress('clip'),
        } as any),
        async (m: any) => cosine((await m(await processor(new RawImage(probePixels(), PROBE_SIZE, PROBE_SIZE, 3)))).pooler_output.data, ref),
      );
    })();
  return visionReady;
}

function ensureAsr() {
  if (!asrReady)
    asrReady = (async () => {
      asr = await withFallback(
        'speech model',
        (d) =>
          pipeline('automatic-speech-recognition', ASR_ID, {
            device: d,
            dtype: d === 'webgpu' ? { encoder_model: 'fp32', decoder_model_merged: 'q4' } : 'q8',
            progress_callback: progress('whisper'),
          } as any),
        // No known answer for speech yet: this only checks that it runs.
        async (p: any) => (await p(new Float32Array(16000)), 1),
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
    const { pooler_output } = await textModel(tokenize(chunk));
    const d = pooler_output.dims[1];
    const data = pooler_output.data as Float32Array;
    for (let j = 0; j < chunk.length; j++) out.push(normalize(Float32Array.from(data.subarray(j * d, (j + 1) * d))));
  }
  return out;
}

/** Long text (PDF / transcripts): embed a few windows and average, so meaning beyond 64 tokens counts. */
async function embedLongText(text: string): Promise<Float32Array | null> {
  const clean = text.replace(/\s+/g, ' ').trim();
  if (clean.length < 3) return null;
  const words = clean.split(' ');
  const windows: string[] = [];
  // ~35 words fit in 64 tokens even for Polish, which tokenizes longer than English.
  for (let i = 0; i < words.length && windows.length < 8; i += 30) windows.push(words.slice(i, i + 35).join(' '));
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

/** Image vector from a decoded picture (512 px is plenty for the model's 256 px input). */
async function embedBitmap(bmp: ImageBitmap): Promise<Float32Array> {
  const [cw, ch] = fit(bmp.width, bmp.height, 512);
  const cc = new OffscreenCanvas(cw, ch);
  const cctx = cc.getContext('2d', { willReadFrequently: true })!;
  cctx.imageSmoothingQuality = 'high';
  cctx.drawImage(bmp, 0, 0, cw, ch);
  const raw = new RawImage(cctx.getImageData(0, 0, cw, ch).data, cw, ch, 4).rgb();
  try {
    return await gpuSafe(async () => {
      await ensureVision();
      const { pooler_output } = await visionModel(await processor(raw));
      return normalize(Float32Array.from(pooler_output.data as Float32Array));
    });
  } catch (err: any) {
    if (String(err?.message).startsWith(ENGINE_FAILED)) throw err;
    throw new Error(`AI vision model failed: ${err?.message ?? err}`);
  }
}

/** Re-embed an already indexed picture from its stored preview (model upgrades). */
async function embedImage({ blob }: { blob: Blob }) {
  const bmp = await createImageBitmap(blob);
  try {
    const v = await embedBitmap(bmp);
    return transfer(v, [v.buffer]);
  } finally {
    bmp.close();
  }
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
    try {
      embedding = await embedBitmap(bmp);
    } catch (err) {
      bmp.close();
      throw err;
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

/** Raw (unchecked) embeddings of the probe image and phrase, for the known-answer test. */
async function probeVectors() {
  await Promise.all([ensureText(), ensureVision()]);
  const { pooler_output: t } = await textModel(tokenize([PROBE_TEXT]));
  const { pooler_output: v } = await visionModel(await processor(new RawImage(probePixels(), PROBE_SIZE, PROBE_SIZE, 3)));
  return {
    text: normalize(Float32Array.from(t.data as Float32Array)),
    vision: normalize(Float32Array.from(v.data as Float32Array)),
    device,
  };
}

expose({
  probeVectors,
  forceWasm() { device = 'wasm'; deviceReady = Promise.resolve('wasm'); return disposeModels(); },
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
  embedImage,
  transcribe,
  device: () => device,
});
}
