// Main-thread facade over the two workers + OPFS media reads.
import { RpcClient } from './rpc';
import type { Swatch } from './color';

export interface Item {
  id: number; root: string; path: string; name: string; kind: 'image' | 'pdf' | 'audio';
  mime: string; size: number; mtime: number; added: number; width: number; height: number;
  duration: number; pages: number; palette: Swatch[]; status: string; hasBody: boolean;
}
export interface ItemDetail extends Item { body: string; tags: string[] }

export const db = new RpcClient(new Worker(new URL('../workers/db.worker.ts', import.meta.url), { type: 'module' }));
/**
 * The ML worker comes in two builds, one per ONNX Runtime WebGPU engine. We start on the
 * newest engine and, the first time it fails on this device, switch to the mature JSEP one
 * (which itself drops to WASM if WebGPU fails there too) and retry the call. The switch is
 * remembered per ORT version, so a newer ORT release gets tried again.
 */
type MlEngine = 'native' | 'jsep';
const SKIP_NATIVE = '0cloud.skipNativeWebGPU';
const ENGINE_ERROR = /^(ENGINE_FAILED|ENGINE_RESTART)/;

class MlClient {
  engine: MlEngine;
  private client: RpcClient;
  private listeners: [string, (d: any) => void][] = [];

  constructor() {
    let skip = false;
    try { skip = localStorage.getItem(SKIP_NATIVE) === __ORT_VERSION__; } catch {}
    this.engine = !('gpu' in navigator) || skip ? 'jsep' : 'native';
    this.client = this.spawn(this.engine);
  }

  private spawn(engine: MlEngine) {
    const w = engine === 'native'
      ? new Worker(new URL('../workers/ml.worker.ts', import.meta.url), { type: 'module' })
      : new Worker(new URL('../workers/ml-jsep.worker.ts', import.meta.url), { type: 'module' });
    const c = new RpcClient(w);
    for (const [ev, fn] of this.listeners) c.on(ev, fn);
    return c;
  }

  private fallBack(reason: string) {
    console.warn('Newest WebGPU engine failed, switching to the stable one:', reason);
    try { localStorage.setItem(SKIP_NATIVE, __ORT_VERSION__); } catch {}
    const old = this.client;
    this.engine = 'jsep';
    this.client = this.spawn('jsep');
    old.dispose('ENGINE_RESTART');
    const detail = reason.replace(ENGINE_ERROR, '').trim();
    for (const [ev, fn] of this.listeners) if (ev === 'device') fn({ device: 'webgpu', engine: 'jsep', reason: detail });
  }

  async call<T = any>(method: string, args?: any, transfer: Transferable[] = []): Promise<T> {
    for (;;) {
      const c = this.client;
      try {
        return await c.call<T>(method, args, transfer);
      } catch (err: any) {
        const msg = String(err?.message ?? err);
        if (!ENGINE_ERROR.test(msg)) throw err;
        if (c === this.client && this.engine === 'native') this.fallBack(msg);
        else if (c === this.client) throw new Error(msg.replace(ENGINE_ERROR, '').trim());
        // The engine changed under this call: run it again on the new one.
      }
    }
  }

  on(event: string, fn: (data: any) => void) {
    this.listeners.push([event, fn]);
    this.client.on(event, fn);
  }
}

export const ml = new MlClient();

// ---- OPFS media (thumbnails/previews written by the db worker) ----
let mediaDir: Promise<FileSystemDirectoryHandle> | null = null;
const urlCache = new Map<string, Promise<string | null>>();

function dir() {
  if (!mediaDir) mediaDir = navigator.storage.getDirectory().then((r) => r.getDirectoryHandle('media', { create: true }));
  return mediaDir;
}

/** The stored preview (or thumbnail) of an item, as a Blob. */
export async function mediaBlob(id: number): Promise<Blob | null> {
  const d = await dir();
  for (const v of ['p', 't']) {
    try { return await (await d.getFileHandle(`${id}.${v}`)).getFile(); } catch {}
  }
  return null;
}

export function mediaUrl(id: number, variant: 't' | 'p' = 't'): Promise<string | null> {
  const key = `${id}.${variant}`;
  let p = urlCache.get(key);
  if (!p) {
    p = dir()
      .then((d) => d.getFileHandle(key))
      .then((h) => h.getFile())
      .then((f) => URL.createObjectURL(f))
      .catch(() => (variant === 'p' ? mediaUrl(id, 't') : null));
    urlCache.set(key, p);
  }
  return p;
}

export function forgetMedia(id: number) {
  for (const v of ['t', 'p']) {
    const k = `${id}.${v}`;
    urlCache.get(k)?.then((u) => u && URL.revokeObjectURL(u));
    urlCache.delete(k);
  }
}

const bitmapCache = new Map<number, Promise<ImageBitmap | null>>();
/** Rounded, pre-baked bitmap for the canvas renderer. */
export function thumbBitmap(id: number, size = 160): Promise<ImageBitmap | null> {
  let p = bitmapCache.get(id);
  if (!p) {
    p = (async () => {
      try {
        const d = await dir();
        const f = await (await d.getFileHandle(`${id}.t`)).getFile();
        const src = await createImageBitmap(f);
        const s = size / Math.max(src.width, src.height);
        const w = Math.max(1, Math.round(src.width * s)), h = Math.max(1, Math.round(src.height * s));
        const c = new OffscreenCanvas(w, h);
        const ctx = c.getContext('2d')!;
        const r = Math.min(w, h) * 0.08;
        ctx.beginPath();
        ctx.roundRect(0, 0, w, h, r);
        ctx.clip();
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(src, 0, 0, w, h);
        src.close();
        return c.transferToImageBitmap();
      } catch {
        return null;
      }
    })();
    bitmapCache.set(id, p);
  }
  return p;
}
export function forgetBitmap(id: number) { bitmapCache.delete(id); }
