// ML worker on ONNX Runtime's mature JSEP WebGPU engine, with WASM inside as the last resort.
// The `?jsep` import is resolved by the ort-engine plugin in vite.config.ts.
import * as T from '@huggingface/transformers?jsep';
import { startMl } from './ml-core';

startMl(T, 'jsep');
