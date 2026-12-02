// ML worker on ONNX Runtime's newest WebGPU engine (the default when WebGPU is available).
import * as T from '@huggingface/transformers';
import { startMl } from './ml-core';

startMl(T, 'native');
