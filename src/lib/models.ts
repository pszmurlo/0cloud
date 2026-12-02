// Model choices shared by the ML worker and scripts/make-reference.mjs.
export const CLIP_ID = 'Xenova/mobileclip_s0';
export const VISION_DTYPE = 'fp32';
/**
 * Text tower precision. fp16 matches fp32 retrieval quality on COCO captions at half the
 * download; the 8-bit model loses ~6 points of recall@1 and returns garbage on ORT's JSEP
 * WebGPU engine. fp16 runs on WebGPU (with shader-f16) and on WASM alike, so every device
 * produces the same query vectors.
 */
export const TEXT_DTYPE = 'fp16';
