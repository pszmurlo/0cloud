// Known-answer test for the on-device AI engines.
//
// A WebGPU engine can load fine, run without errors and still return wrong numbers (driver or
// shader bugs). Embeddings from such a run look valid but make search and clustering random.
// So after a model loads on WebGPU we embed a fixed synthetic image and a fixed phrase and
// compare them with reference vectors computed once on the CPU (scripts/make-reference.mjs).
// When they disagree, the engine is not trusted and the next one is tried.

/** Inputs of the known-answer test. Regenerate probe-ref.ts after changing them or the models. */
export const PROBE_TEXT = 'a photo of a red dress';
export const PROBE_SIZE = 256;

/** A deterministic 256x256 RGB picture (pure pixel math, so every browser produces the same bytes). */
export function probePixels(): Uint8ClampedArray {
  const S = PROBE_SIZE;
  const px = new Uint8ClampedArray(S * S * 3);
  for (let y = 0; y < S; y++)
    for (let x = 0; x < S; x++) {
      const i = (y * S + x) * 3;
      const u = x / S, v = y / S;
      // sky-to-grass gradient
      let r = 90 + 80 * v, g = 140 + 60 * (1 - v), b = 220 - 150 * v;
      // a red disc (sun / dress-ish blob)
      const d = Math.hypot(u - 0.5, v - 0.45);
      if (d < 0.22) { r = 210; g = 30 + 40 * d; b = 40; }
      // stripes at the bottom
      if (v > 0.8 && Math.floor(u * 16) % 2 === 0) { r = 40; g = 40; b = 50; }
      px[i] = r; px[i + 1] = g; px[i + 2] = b;
    }
  return px;
}

export function cosine(a: ArrayLike<number>, b: ArrayLike<number>) {
  let s = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { s += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return s / (Math.sqrt(na * nb) || 1);
}

export function decodeRef(b64: string): Float32Array {
  const bin = atob(b64);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new Float32Array(u8.buffer);
}
