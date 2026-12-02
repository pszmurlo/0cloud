import { readFileSync } from 'node:fs';
import { defineConfig } from 'vite';
import { VitePWA } from 'vite-plugin-pwa';

const isolationHeaders = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'credentialless',
};

// ONNX Runtime's 27 MB WASM binary is loaded from jsdelivr (Transformers.js sets wasmPaths)
// and cached by the service worker, so drop the unused local copy: it exceeds
// Cloudflare Pages' 25 MiB per-file limit.
const dropOrtWasm = {
  name: 'drop-ort-wasm',
  enforce: 'post' as const,
  generateBundle(_: unknown, bundle: Record<string, unknown>) {
    for (const k of Object.keys(bundle)) if (/ort-wasm.*\.wasm$/.test(k)) delete bundle[k];
  },
};

// Two ONNX Runtime WebGPU engines ship side by side, each in its own ML worker:
// - ml.worker.ts imports Transformers.js as is, which uses `onnxruntime-web/webgpu`: ORT's
//   newest (native C++) WebGPU engine. It is the default.
// - ml-jsep.worker.ts imports `@huggingface/transformers?jsep`. This plugin gives that copy
//   ORT's default build instead, whose JSEP WebGPU engine is the mature one (and does WASM).
// The app starts on the newest engine and switches when it fails (see lib/store.ts).
const ortEngines = {
  name: 'ort-engines',
  enforce: 'pre' as const,
  async resolveId(this: any, id: string, importer: string | undefined, opts: any) {
    if (id === '@huggingface/transformers?jsep') {
      const r = await this.resolve('@huggingface/transformers', importer, { ...opts, skipSelf: true });
      return r && { ...r, id: `${r.id}?jsep` };
    }
    if (id === 'onnxruntime-web/webgpu' && importer?.endsWith('?jsep')) {
      return this.resolve('onnxruntime-web', importer.slice(0, -5), { ...opts, skipSelf: true });
    }
    if (importer?.endsWith('?jsep') && !id.startsWith('\0')) {
      // Any other import from the jsep copy resolves normally.
      return this.resolve(id, importer.slice(0, -5), { ...opts, skipSelf: true });
    }
  },
};
const ortVersion = JSON.parse(readFileSync(new URL('./node_modules/onnxruntime-web/package.json', import.meta.url), 'utf8')).version;

export default defineConfig({
  base: './',
  define: { __ORT_VERSION__: JSON.stringify(ortVersion) },
  server: { headers: isolationHeaders },
  preview: { headers: isolationHeaders },
  optimizeDeps: { exclude: ['@sqlite.org/sqlite-wasm', '@huggingface/transformers'] },
  worker: { format: 'es', plugins: () => [ortEngines, dropOrtWasm] },
  build: {
    target: 'es2022',
    chunkSizeWarningLimit: 4000,
    // diag.html: engine diagnostics page (compares every AI engine on this device).
    rollupOptions: { input: { main: 'index.html', diag: 'diag.html' } },
  },
  plugins: [
    dropOrtWasm,
    VitePWA({
      registerType: 'autoUpdate',
      injectRegister: false,
      includeAssets: ['icons/*.svg', 'icons/*.png'],
      manifest: {
        id: './',
        name: '0Cloud — Private Media Vault',
        short_name: '0Cloud',
        description: 'A zero-cloud semantic vault for photos, design references, PDFs and voice notes. Everything is indexed on your device.',
        start_url: './',
        scope: './',
        display: 'standalone',
        display_override: ['window-controls-overlay', 'standalone'],
        background_color: '#07070b',
        theme_color: '#07070b',
        categories: ['productivity', 'photo', 'utilities'],
        icons: [
          { src: 'icons/icon-192.png', sizes: '192x192', type: 'image/png' },
          { src: 'icons/icon-512.png', sizes: '512x512', type: 'image/png' },
          { src: 'icons/icon-maskable-512.png', sizes: '512x512', type: 'image/png', purpose: 'maskable' },
          { src: 'icons/icon.svg', sizes: 'any', type: 'image/svg+xml' },
        ],
        // File Handling API: let the installed app open media directly from the OS.
        file_handlers: [
          {
            action: './',
            accept: {
              'image/*': ['.jpg', '.jpeg', '.png', '.webp', '.gif', '.avif', '.bmp'],
              'application/pdf': ['.pdf'],
              'audio/*': ['.mp3', '.m4a', '.wav', '.ogg', '.webm', '.flac', '.aac'],
            },
          },
        ],
        launch_handler: { client_mode: 'focus-existing' },
      } as any,
      workbox: {
        globPatterns: ['**/*.{js,css,html,svg,png,woff2,wasm,mjs}'],
        maximumFileSizeToCacheInBytes: 24 * 1024 * 1024,
        navigateFallback: 'index.html',
        // Take over as soon as a new version is installed, so fixes reach open tabs on reload
        // instead of waiting until every 0Cloud tab is closed.
        skipWaiting: true,
        clientsClaim: true,
        runtimeCaching: [
          {
            // ONNX Runtime + tesseract engine binaries (code only, never your data).
            urlPattern: ({ url }) => url.hostname === 'cdn.jsdelivr.net',
            handler: 'CacheFirst',
            options: { cacheName: 'engine-cdn', expiration: { maxEntries: 60 } },
          },
        ],
      },
    }),
  ],
});
