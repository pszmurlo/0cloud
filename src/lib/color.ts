// Perceptual color utilities: sRGB <-> OKLab, k-means palette extraction.
export type Lab = [number, number, number];
export interface Swatch { L: number; a: number; b: number; hex: string; w: number }

const toLinear = (c: number) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
const toGamma = (c: number) => (c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055);

// Lookup table: 8-bit sRGB -> linear.
const LIN = new Float32Array(256);
for (let i = 0; i < 256; i++) LIN[i] = toLinear(i / 255);

export function rgbToOklab(r: number, g: number, b: number): Lab {
  const lr = LIN[r], lg = LIN[g], lb = LIN[b];
  const l = Math.cbrt(0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb);
  const m = Math.cbrt(0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb);
  const s = Math.cbrt(0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

export function oklabToRgb(L: number, a: number, b: number): [number, number, number] {
  const l = Math.pow(L + 0.3963377774 * a + 0.2158037573 * b, 3);
  const m = Math.pow(L - 0.1055613458 * a - 0.0638541728 * b, 3);
  const s = Math.pow(L - 0.0894841775 * a - 1.291485548 * b, 3);
  const r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
  const g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
  const bb = -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s;
  const c = (x: number) => Math.round(Math.min(1, Math.max(0, toGamma(x))) * 255);
  return [c(r), c(g), c(bb)];
}

export function hexToRgb(hex: string): [number, number, number] {
  const h = hex.replace('#', '');
  const v = h.length === 3 ? h.split('').map((x) => x + x).join('') : h;
  return [parseInt(v.slice(0, 2), 16), parseInt(v.slice(2, 4), 16), parseInt(v.slice(4, 6), 16)];
}

export function rgbToHex(r: number, g: number, b: number) {
  return '#' + [r, g, b].map((x) => x.toString(16).padStart(2, '0')).join('');
}

export function hexToOklab(hex: string): Lab {
  const [r, g, b] = hexToRgb(hex);
  return rgbToOklab(r, g, b);
}

export function labDist(p: Lab | Swatch, q: Lab | Swatch) {
  const a = Array.isArray(p) ? p : [p.L, p.a, p.b];
  const b = Array.isArray(q) ? q : [q.L, q.a, q.b];
  // Slightly up-weight chroma so "red" vs "orange" separates better than light vs dark.
  const dL = a[0] - b[0], da = (a[1] - b[1]) * 1.4, db = (a[2] - b[2]) * 1.4;
  return Math.sqrt(dL * dL + da * da + db * db);
}

/** Extract a k-colour palette from RGBA pixels using k-means++ in OKLab. */
export function extractPalette(px: Uint8ClampedArray, k = 6): Swatch[] {
  const n = px.length / 4;
  const pts: Lab[] = [];
  for (let i = 0; i < n; i++) {
    if (px[i * 4 + 3] < 128) continue;
    pts.push(rgbToOklab(px[i * 4], px[i * 4 + 1], px[i * 4 + 2]));
  }
  if (!pts.length) return [];
  k = Math.min(k, pts.length);
  // k-means++ seeding (deterministic pseudo-random).
  let seed = 1337;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const cents: Lab[] = [pts[Math.floor(rnd() * pts.length)]];
  const d2 = new Float64Array(pts.length).fill(Infinity);
  while (cents.length < k) {
    const c = cents[cents.length - 1];
    let sum = 0;
    for (let i = 0; i < pts.length; i++) {
      const d = labDist(pts[i], c) ** 2;
      if (d < d2[i]) d2[i] = d;
      sum += d2[i];
    }
    let r = rnd() * sum, j = 0;
    for (; j < pts.length - 1 && r > d2[j]; j++) r -= d2[j];
    cents.push([...pts[j]] as Lab);
  }
  const assign = new Int32Array(pts.length);
  for (let it = 0; it < 12; it++) {
    const acc = cents.map(() => [0, 0, 0, 0]);
    for (let i = 0; i < pts.length; i++) {
      let best = 0, bd = Infinity;
      for (let c = 0; c < k; c++) {
        const d = labDist(pts[i], cents[c]);
        if (d < bd) { bd = d; best = c; }
      }
      assign[i] = best;
      const a = acc[best];
      a[0] += pts[i][0]; a[1] += pts[i][1]; a[2] += pts[i][2]; a[3]++;
    }
    for (let c = 0; c < k; c++) if (acc[c][3]) cents[c] = [acc[c][0] / acc[c][3], acc[c][1] / acc[c][3], acc[c][2] / acc[c][3]];
  }
  const counts = new Array(k).fill(0);
  for (let i = 0; i < pts.length; i++) counts[assign[i]]++;
  // Merge near-duplicate clusters for a cleaner palette.
  const sw: Swatch[] = cents
    .map((c, i) => ({ L: c[0], a: c[1], b: c[2], w: counts[i] / pts.length, hex: rgbToHex(...oklabToRgb(c[0], c[1], c[2])) }))
    .filter((s) => s.w > 0.01)
    .sort((x, y) => y.w - x.w);
  const out: Swatch[] = [];
  for (const s of sw) {
    const dup = out.find((o) => labDist(o, s) < 0.04);
    if (dup) dup.w += s.w;
    else out.push(s);
  }
  return out;
}

export const kindIcon: Record<string, string> = { image: '◐', pdf: '▤', audio: '◉' };

// ---------- Colour words in search queries ----------
// CLIP (especially a small one) is weak at colour: for "red dress" it happily ranks any
// person in a dress first. So colour words in a query also score each item's dominant
// palette. A word covers a region of OKLab (hue range, chroma and lightness limits), not one
// swatch, so "red" matches crimson, scarlet and dark red alike, but not skin tones.
interface ColorRegion { hue?: [number, number]; cMin?: number; cMax?: number; lMin?: number; lMax?: number }
const R = (hue: [number, number] | undefined, cMin = 0, cMax = 1, lMin = 0, lMax = 1): ColorRegion => ({ hue, cMin, cMax, lMin, lMax });
const REGIONS: Record<string, ColorRegion> = {
  red: R([8, 42], 0.1, 1, 0.28, 0.78),
  orange: R([44, 75], 0.11, 1, 0.6),
  yellow: R([78, 115], 0.09, 1, 0.7),
  gold: R([70, 100], 0.08, 1, 0.55),
  green: R([118, 178], 0.06),
  teal: R([178, 225], 0.05),
  blue: R([228, 278], 0.06),
  navy: R([235, 278], 0.05, 1, 0, 0.42),
  purple: R([280, 335], 0.06),
  pink: R([335, 375], 0.06, 1, 0.6),
  brown: R([30, 80], 0.04, 0.15, 0.2, 0.56),
  beige: R([55, 110], 0.02, 0.08, 0.8),
  black: R(undefined, 0, 0.05, 0, 0.24),
  white: R(undefined, 0, 0.04, 0.9),
  gray: R(undefined, 0, 0.03, 0.35, 0.86),
};
const ALIASES: Record<string, string> = {
  red: 'red', scarlet: 'red', crimson: 'red', burgundy: 'red', maroon: 'red',
  orange: 'orange', yellow: 'yellow', golden: 'gold', gold: 'gold',
  green: 'green', olive: 'green', lime: 'green', emerald: 'green',
  teal: 'teal', turquoise: 'teal', cyan: 'teal', aqua: 'teal',
  blue: 'blue', azure: 'blue', navy: 'navy',
  purple: 'purple', violet: 'purple', lilac: 'purple', lavender: 'purple', magenta: 'pink',
  pink: 'pink', rose: 'pink', brown: 'brown', tan: 'brown', beige: 'beige',
  black: 'black', white: 'white', gray: 'gray', grey: 'gray', silver: 'gray',
};

/** Colour words in a query ("a red dress" -> ['red']). "black and white" means monochrome, not two colours. */
export function colorTermsIn(text: string): string[] {
  const t = text.toLowerCase().replace(/black\s*(and|&|n)\s*white|b\s*&\s*w/g, ' ');
  const out = new Set<string>();
  for (const w of t.split(/[^a-z]+/)) if (ALIASES[w]) out.add(ALIASES[w]);
  return [...out];
}

/** How strongly a palette shows a colour word, in [0, 1]. */
export function colorTermScore(term: string, palette: Swatch[]): number {
  const r = REGIONS[term];
  if (!r) return 0;
  let best = 0;
  for (const sw of palette) {
    const C = Math.hypot(sw.a, sw.b);
    let m = 1;
    if (r.hue) {
      let h = (Math.atan2(sw.b, sw.a) * 180) / Math.PI;
      if (h < r.hue[0]) h += 360;
      const d = h <= r.hue[1] ? 0 : Math.min(h - r.hue[1], r.hue[0] + 360 - h);
      m *= Math.exp(-((d / 10) ** 2));
    }
    if (C < r.cMin!) m *= Math.exp(-(((r.cMin! - C) / 0.025) ** 2));
    if (C > r.cMax!) m *= Math.exp(-(((C - r.cMax!) / 0.025) ** 2));
    if (sw.L < r.lMin!) m *= Math.exp(-(((r.lMin! - sw.L) / 0.06) ** 2));
    if (sw.L > r.lMax!) m *= Math.exp(-(((sw.L - r.lMax!) / 0.06) ** 2));
    // A colour covering ~45% of the picture counts fully; small accents count less.
    const s = m * Math.pow(Math.min(1, sw.w * 2.2), 0.6);
    if (s > best) best = s;
  }
  return best;
}
