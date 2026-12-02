/// <reference types="vite/client" />
declare module 'virtual:pwa-register' {
  export function registerSW(opts?: { immediate?: boolean }): (reload?: boolean) => Promise<void>;
}
declare module '@huggingface/transformers?jsep' {
  export * from '@huggingface/transformers';
}
declare const __ORT_VERSION__: string;
