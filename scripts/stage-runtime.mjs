import { copyFile, mkdir } from 'node:fs/promises';

await mkdir('public/runtime', { recursive: true });
for (const flavor of ['', '.asyncify']) {
  for (const extension of ['mjs', 'wasm']) {
    const name = `ort-wasm-simd-threaded${flavor}.${extension}`;
    await copyFile(`node_modules/onnxruntime-web/dist/${name}`, `public/runtime/${name}`);
  }
}
