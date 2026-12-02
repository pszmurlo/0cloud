// Model choices shared by the ML worker, the index and scripts/make-reference.mjs.
//
// SigLIP 2 base (256 px) won a benchmark on 1,000 COCO photos / 5,000 captions
// (text-to-image recall@1): MobileCLIP-S0 60%, MobileCLIP2-S2 68%, MobileCLIP2-B 69%,
// SigLIP 2 base 71%. It is also multilingual (Polish queries find the same photos as
// English ones), Apache-2.0, and has official Transformers.js exports.
export const MODEL_ID = 'onnx-community/siglip2-base-patch16-256-ONNX';

/**
 * Image model precision. fp16 needs shader-f16 on WebGPU; without it the GPU runs fp32 (same
 * vectors, twice the download). On WASM fp16 weights run fine on the CPU.
 */
export const VISION_DTYPES = { gpuF16: 'fp16', gpu: 'fp32', wasm: 'fp16' } as const;

/**
 * Text model precision and device. 4-bit (q4f16) matches fp16 recall; the 8-bit model loses
 * 2.5 points and most of its Polish. Its 256k-token embedding table is a single ~390 MB tensor,
 * over Safari's WebGPU buffer limits, so the text model always runs on the CPU (WASM): one
 * query takes ~40 ms there.
 */
export const TEXT_DTYPE = 'q4f16';
/** SigLIP 2 was trained on lowercased text padded to 64 tokens. */
export const TEXT_MAX_TOKENS = 64;

/** Changing this re-embeds the whole library (from stored previews and text, no files needed). */
export const INDEX_KEY = `${MODEL_ID}|${TEXT_DTYPE}|3`;
