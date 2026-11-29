import { loadModelBytes } from './model-cache.js';
import { rankLogits } from './predictions.js';

async function loadRuntime(root, backend) {
  const runtime = backend === 'webgpu'
    ? await import('onnxruntime-web/webgpu')
    : await import('onnxruntime-web/wasm');
  runtime.env.wasm.wasmPaths = new URL('runtime/', root).href;
  runtime.env.wasm.numThreads = 1;
  runtime.env.wasm.proxy = false;
  return runtime;
}

async function canUseFp16Gpu() {
  try {
    const adapter = await navigator.gpu?.requestAdapter();
    return Boolean(adapter?.features.has('shader-f16'));
  } catch {
    return false;
  }
}

export async function getManifest(root) {
  const response = await fetch(new URL('models/manifest.json', root));
  if (!response.ok) throw new Error('The model manifest could not be loaded.');
  return response.json();
}

export function probeValues(shape) {
  const length = shape.reduce((product, axis) => product * axis, 1);
  return Float32Array.from({ length }, (_, i) => ((i % 29) - 14) / 16);
}

export function createClassifier(root, manifest, status, { variant: onlyVariant, backend: onlyBackend } = {}) {
  const { input, output, artifacts, labels } = manifest;
  const active = Object.values(artifacts).map(artifact => artifact.sha256);
  let candidates;
  let selected;

  async function logits(session, Tensor, data) {
    const tensor = new Tensor(input.type, data, input.shape);
    try {
      const results = await session.run({ [input.name]: tensor });
      const result = results[output.name];
      try {
        return Float32Array.from(await result.getData());
      } finally {
        for (const value of Object.values(results)) value.dispose();
      }
    } finally {
      tensor.dispose();
    }
  }

  async function initialize(backend, variant) {
    const artifact = artifacts[variant];
    status({ phase: 'checking-cache', backend, variant });
    const start = performance.now();
    const { bytes, source } = await loadModelBytes(new URL(`models/${artifact.file}`, root), artifact, active,
      (received, total) => status({ phase: 'download', backend, variant, received, total }));
    const loadMs = performance.now() - start;
    status({ phase: 'initializing', source, backend, variant });
    const setup = performance.now();
    const { InferenceSession, Tensor } = await loadRuntime(root, backend);
    const session = await InferenceSession.create(bytes, {
      executionProviders: [backend],
      graphOptimizationLevel: 'all',
    });
    try {
      const result = await logits(session, Tensor, probeValues(input.shape));
      const expected = manifest.probe.logits;
      const delta = Math.max(...result.map((value, i) => Math.abs(value - expected[i])));
      if (result.length !== expected.length || !Number.isFinite(delta) || delta > manifest.probe.maxLogitError) {
        throw new Error('Backend predictions differ from the verified model.');
      }
      return { session, Tensor, backend, variant, source, loadMs, initMs: performance.now() - setup, probeMaxLogitDelta: delta };
    } catch (error) {
      await session.release().catch(() => {});
      throw error;
    }
  }

  return {
    async classify(data, { raw = false } = {}) {
      if (!candidates) {
        if (onlyBackend && onlyVariant) {
          candidates = [[onlyBackend, onlyVariant]];
        } else {
          candidates = await canUseFp16Gpu() ? [['webgpu', 'fp16']] : [];
          candidates.push(['wasm', 'fp16Weights'], ['wasm', 'fp32']);
        }
      }
      let lastError;
      while (selected || candidates.length) {
        try {
          const sessionReused = Boolean(selected);
          selected ??= await initialize(...candidates.shift());
          status({ phase: 'classifying' });
          const inferenceStart = performance.now();
          const values = await logits(selected.session, selected.Tensor, data);
          const predictions = rankLogits(values, labels, output.topK);
          const { session, Tensor, ...metrics } = selected;
          return {
            predictions,
            metrics: {
              ...metrics, sessionReused,
              loadMs: sessionReused ? 0 : metrics.loadMs,
              initMs: sessionReused ? 0 : metrics.initMs,
              inferenceMs: performance.now() - inferenceStart,
            },
            ...(raw && { logits: values }),
          };
        } catch (error) {
          lastError = error;
          status({ phase: 'fallback', reason: String(error) });
          if (selected) await selected.session.release().catch(() => {});
          selected = undefined;
        }
      }
      candidates = undefined;
      throw new Error('The model could not run. Check your connection or try a current browser.', { cause: lastError });
    },
    async release() {
      await selected?.session.release();
      selected = undefined;
      candidates = undefined;
    },
  };
}
