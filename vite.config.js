import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  resolve: { conditions: ['onnxruntime-web-use-extern-wasm', 'module', 'browser'] },
  optimizeDeps: { exclude: ['onnxruntime-web/webgpu', 'onnxruntime-web/wasm'] },
  worker: { format: 'es' },
  server: { watch: { ignored: ['**/.venv/**'] } },
  build: { target: 'es2022' },
});
