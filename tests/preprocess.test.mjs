import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

import { decodeImage, preprocess } from '../src/preprocess.js';
import { rankLogits } from '../src/predictions.js';

const manifest = JSON.parse(await readFile(new URL('../public/models/manifest.json', import.meta.url)));

test('transparent and oriented PNG matches original fastai NCHW tensor', async () => {
  const png = await readFile(new URL('./fixtures/asymmetric.png', import.meta.url));
  const image = await decodeImage(new Blob([png]));
  assert.equal(image.orientation, 8);
  assert.deepEqual([image.width, image.height, image.stride], [213, 97, 3]);
  const actual = preprocess(image, manifest.input);
  const raw = await readFile(new URL('./fixtures/asymmetric.nchw.f32', import.meta.url));
  assert.equal(raw.length, actual.byteLength);
  const expected = new Float32Array(raw.buffer, raw.byteOffset, actual.length);
  let maxDelta = 0;
  for (const [index, value] of actual.entries()) {
    maxDelta = Math.max(maxDelta, Math.abs(value - expected[index]));
  }
  assert.ok(maxDelta <= 4e-5, `maximum normalized pixel delta ${maxDelta}`);
});

test('output probabilities use original vocabulary order, stable softmax and top five', () => {
  assert.equal(manifest.labels.length, 150);
  assert.equal(manifest.labels[13], 'Beagle');
  assert.equal(manifest.labels[68], 'Golden Retriever');
  assert.equal(manifest.labels[149], 'Yorkshire Terrier');
  assert.equal(manifest.output.name, 'logits');
  const logits = new Float32Array(150).fill(-1000);
  logits[13] = 1000;
  logits[149] = 1000;
  logits[68] = 999;
  const ranked = rankLogits(logits, manifest.labels, 5);
  assert.equal(ranked.length, 5);
  assert.deepEqual(ranked.slice(0, 3).map(item => item.label), ['Beagle', 'Yorkshire Terrier', 'Golden Retriever']);
  assert.ok(Math.abs(ranked[0].confidence - 1 / (2 + Math.exp(-1))) < 1e-12);
  assert.throws(() => rankLogits([NaN], ['Beagle'], 1), /invalid predictions/);
});
