// Dev-only engine diagnostics: run the same inputs through every engine and print the vectors.
import { RpcClient } from './lib/rpc';
import { cosine, decodeRef } from './lib/probe';
import { REF_TEXT, REF_VISION } from './lib/probe-ref';
const refV = decodeRef(REF_VISION), refT = decodeRef(REF_TEXT);
const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const out = document.getElementById('out')!;
const log = (s: string) => (out.textContent += '\n' + s);
const params = new URLSearchParams(location.search);
const engines = (params.get('engines') ?? 'native,jsep,wasm').split(',');
const files: string[] = params.get('files') ? params.get('files')!.split(',') : [];
const results: Record<string, any> = {};
for (const eng of engines) {
  const w = eng === 'native'
    ? new Worker(new URL('./workers/ml.worker.ts', import.meta.url), { type: 'module' })
    : new Worker(new URL('./workers/ml-jsep.worker.ts', import.meta.url), { type: 'module' });
  const c = new RpcClient(w);
  c.on('model-device', (d: any) => log(`${eng}: ${d.model} moved to the CPU: ${d.reason}`));
  try {
    if (eng === 'wasm') await c.call('forceWasm');
    const t0 = performance.now();
    const p = await c.call<any>('probeVectors');
    const imgs: number[][] = [];
    for (const f of files) {
      const blob = await (await fetch(f)).blob();
      const r = await c.call<any>('processImage', { blob });
      imgs.push(Array.from(r.embedding as Float32Array));
    }
    const texts = await c.call<Float32Array[]>('embedTexts', { texts: ['red dress', 'a photo of a woman in a red dress', 'selfie'] });
    results[eng] = { device: p.device, ms: performance.now() - t0, text: Array.from(p.text), vision: Array.from(p.vision), imgs, texts: texts.map((t) => Array.from(t)) };
    log(`${eng}: ran in ${Math.round(performance.now() - t0)}ms · image model ${pct(cosine(p.vision, refV))} · text model ${pct(cosine(p.text, refT))} agreement with the CPU reference`);
  } catch (err: any) {
    results[eng] = { error: String(err?.message ?? err) };
    log(`${eng}: FAILED ${err?.message ?? err}`);
  }
  w.terminate();
}
(window as any).__diag = results;
log('(models that fail the check on WebGPU are moved to the CPU, so every line should read ~100%)');
log('DONE');
