import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { chromium, devices, firefox, webkit } from 'playwright-core';
import { build } from 'vite';
import { createStaticServer } from './static-server.mjs';

const serverOptions = { failPortable: process.env.DOG_TEST_FAIL_PORTABLE };
const { root, base, server, requests } = createStaticServer(serverOptions);
const profile = await mkdtemp(path.join(tmpdir(), 'dog-browser-'));
let context;
try {
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const url = `http://127.0.0.1:${server.address().port}${base}`;
  const engine = process.env.DOG_TEST_BROWSER ?? 'chromium';
  const browser = { chromium, devices, firefox, webkit }[engine];
  const args = process.env.DOG_TEST_BROWSER_ARGS?.split(' ').filter(Boolean) ?? [];
  context = await browser.launchPersistentContext(profile, {
    executablePath: process.env.DOG_TEST_BROWSER_BIN,
    args,
    ...(process.env.DOG_TEST_DEVICE ? devices[process.env.DOG_TEST_DEVICE] : { viewport: { width: 1150, height: 840 } }),
  });
  await context.addInitScript(() => {
    const BrowserWorker = window.Worker;
    window.classifierEvents = [];
    window.Worker = class extends BrowserWorker {
      constructor(...args) {
        super(...args);
        this.addEventListener('message', ({ data }) => {
          window.classifierEvents.push(data);
        });
      }
    };
  });
  const page = context.pages()[0] ?? await context.newPage();
  page.on('console', message => {
    if (message.type() === 'error' || process.env.DOG_TEST_VERBOSE) console.error(message.text());
  });
  page.on('pageerror', error => console.error(error));
  page.setDefaultTimeout(60_000);
  const manifest = JSON.parse(await readFile(path.join(root, 'models/manifest.json')));
  const expected = JSON.parse(await readFile(new URL('./reference.json', import.meta.url)));
  const getModelRequests = () => requests.filter(request => request.endsWith('.onnx'));
  const examplePicker = page.getByRole('button', { name: 'Try another example' });
  const selectedPhoto = page.getByRole('button', { name: 'Enlarge selected photo' });

  async function classify({ label, upload, reference = label }) {
    await page.evaluate(() => { window.classifierEvents.length = 0; });
    const started = performance.now();
    if (upload) await page.locator('#file').setInputFiles(upload);
    else {
      if (await examplePicker.isVisible()) await examplePicker.click();
      await page.getByRole('button', { name: label, exact: true }).click();
    }
    const handle = await page.waitForFunction(() => window.classifierEvents.find(event => event.result || event.error));
    const event = await handle.jsonValue();
    assert.ok(event.result, JSON.stringify(await page.evaluate(() => window.classifierEvents.slice(-8))));
    await page.locator('#predictions').waitFor({ state: 'visible' });
    const { predictions, metrics } = event.result;
    const names = await page.locator('#predictions li strong').allTextContents();
    assert.deepEqual(names, predictions.map(item => item.label));
    assert.equal(names.length, 5);
    const original = expected[reference];
    assert.equal(names[0], original[0].label);
    if (!upload) assert.equal(names[0], label);
    for (const { label: breed, confidence } of predictions) {
      const matching = original.find(item => item.label === breed);
      if (matching) assert.ok(Math.abs(matching.confidence - confidence) < 0.02, `${breed}: ${confidence} vs ${matching.confidence}`);
    }
    return { ...metrics, totalMs: performance.now() - started };
  }

  async function assertFitsOnScreen(state) {
    const original = page.viewportSize();
    const viewports = [
      { width: 1280, height: 720 },
      { width: 390, height: 664 },
      { width: 320, height: 568 },
      { width: 750, height: 342 },
      { width: 568, height: 320 },
    ];
    for (const viewport of viewports) {
      await page.setViewportSize(viewport);
      const { width, height } = await page.evaluate(() => ({
        width: document.documentElement.scrollWidth,
        height: document.documentElement.scrollHeight,
      }));
      assert.ok(width <= viewport.width && height <= viewport.height,
        `${state} must fit ${viewport.width}×${viewport.height}, got ${width}×${height}`);
    }
    await page.setViewportSize(original);
  }

  await page.goto(url);
  assert.equal(getModelRequests().length, 0);
  const examplePhotos = await page.locator('#examples img').evaluateAll(async images => {
    await Promise.all(images.map(image => image.decode()));
    return images.map(image => {
      const { width, height } = image.getBoundingClientRect();
      return { width, height, fit: getComputedStyle(image).objectFit };
    });
  });
  assert.equal(examplePhotos.length, 3);
  for (const { width, height, fit } of examplePhotos) {
    assert.ok(width > 0 && Math.abs(width - height) <= 1, 'example photo must fit a square');
    assert.equal(fit, 'contain', 'show the whole example photo');
  }
  await assertFitsOnScreen('Initial view');
  await page.getByRole('button', { name: 'About the model' }).click();
  const aboutDialog = page.getByRole('dialog', { name: 'About the model' });
  await aboutDialog.getByRole('link', { name: 'Browse all supported breeds' }).waitFor();
  await aboutDialog.getByRole('button', { name: 'Close about the model' }).click();
  await aboutDialog.waitFor({ state: 'hidden' });
  const cold = await classify({ label: 'Beagle' });
  await selectedPhoto.waitFor();
  assert.equal(await page.getByRole('button', { name: 'Beagle', exact: true }).count(), 0);
  await examplePicker.click();
  const examplesDialog = page.getByRole('dialog', { name: 'Try another example' });
  await examplesDialog.getByRole('button', { name: 'Beagle', pressed: true, exact: true }).waitFor();
  await examplesDialog.getByRole('button', { name: 'Close examples' }).click();
  await examplesDialog.waitFor({ state: 'hidden' });
  await assertFitsOnScreen('Results');
  const startingViewport = page.viewportSize();
  for (const viewport of [{ width: 390, height: 664 }, { width: 750, height: 342 }]) {
    await page.setViewportSize(viewport);
    const photo = await selectedPhoto.boundingBox();
    const panel = await page.getByRole('region', { name: 'Breed predictions' }).boundingBox();
    if (viewport.width < viewport.height) {
      assert.ok(photo.height >= viewport.height * .4);
      assert.ok(photo.y + photo.height <= panel.y);
    } else {
      assert.ok(photo.width >= (photo.width + panel.width) * .4);
      assert.ok(photo.x + photo.width <= panel.x);
    }
  }
  if (process.env.DOG_TEST_DEVICE) await selectedPhoto.tap();
  else await selectedPhoto.click();
  const selectedDialog = page.getByRole('dialog', { name: 'Selected photo' });
  await selectedDialog.waitFor();
  assert.equal(await selectedDialog.locator('img').getAttribute('src'), await page.locator('#preview').getAttribute('src'));
  assert.equal((await selectedDialog.boundingBox()).width, 750);
  await selectedDialog.getByRole('button', { name: 'Close photo' }).click();
  await selectedDialog.waitFor({ state: 'hidden' });
  await page.setViewportSize(startingViewport);
  const downloadCount = getModelRequests().length;
  assert.ok(downloadCount >= 1);
  assert.equal(cold.source, 'fetch');
  assert.ok(manifest.artifacts[cold.variant]);
  if (process.env.DOG_TEST_FAIL_PORTABLE) assert.equal(cold.variant, 'fp32');
  if (process.env.DOG_TEST_EXPECT_PROVIDER) assert.equal(cold.backend, process.env.DOG_TEST_EXPECT_PROVIDER);
  const photoButton = page.getByRole('button', { name: 'Enlarge Beagle photo' });
  const [photoBounds, thumbnailBounds] = await Promise.all([
    photoButton.boundingBox(), photoButton.locator('.prediction-thumbnail').boundingBox(),
  ]);
  assert.ok(photoBounds.width >= 44 && photoBounds.height >= 44, 'photo button must have a 44 px target');
  assert.ok(thumbnailBounds.width <= photoBounds.width && thumbnailBounds.height <= photoBounds.height,
    'thumbnail must fit in the photo button');
  const photoPopover = photoButton.locator('.photo-popover');
  const canHover = await page.evaluate(() => matchMedia('(hover: hover) and (pointer: fine)').matches);
  if (canHover) {
    await photoButton.hover();
    await photoPopover.waitFor({ state: 'visible' });
    const [thumbnail, enlarged] = await Promise.all([photoButton.boundingBox(), photoPopover.boundingBox()]);
    assert.ok(enlarged.width > thumbnail.width * 2, 'hover preview must be larger than the thumbnail');
    await photoPopover.hover();
    await page.keyboard.press('Escape');
    await photoPopover.waitFor({ state: 'hidden' });
  } else {
    assert.equal(await photoPopover.isVisible(), false);
  }
  if (process.env.DOG_TEST_DEVICE) await photoButton.tap();
  else await photoButton.click();
  const photoDialog = page.getByRole('dialog', { name: 'Beagle' });
  await photoDialog.waitFor({ state: 'visible' });
  assert.match(await photoDialog.locator('img').getAttribute('src'), /\/example_dogs\/beagle\.jpg$/);
  assert.equal(await photoDialog.locator('img').evaluate(async image => {
    await image.decode();
    return image.naturalWidth > 0;
  }), true);
  if (process.env.DOG_TEST_DEVICE) await photoDialog.getByRole('button', { name: 'Close photo' }).tap();
  else await page.keyboard.press('Escape');
  await photoDialog.waitFor({ state: 'hidden' });
  const repeated = await classify({ label: 'Dalmatian' });
  await examplesDialog.waitFor({ state: 'hidden' });
  assert.equal(await page.locator('#predictions li').first().locator('span').last().textContent(), '>99.99%');
  await classify({ label: 'Shiba Inu' });
  assert.equal(await page.locator('#examples button[aria-pressed="true"]').textContent(), 'Shiba Inu');
  assert.equal(getModelRequests().length, downloadCount);
  assert.equal(repeated.sessionReused, true);
  assert.equal(repeated.loadMs, 0);
  assert.equal(repeated.initMs, 0);
  // Wait for the best-effort transaction to finish before reloading the page.
  await page.waitForFunction(async sha => {
    const db = await new Promise((resolve, reject) => {
      const request = indexedDB.open('dog-breed-classifier', 1);
      request.onerror = () => reject(request.error);
      request.onsuccess = () => resolve(request.result);
    });
    const key = await new Promise((resolve, reject) => {
      const request = db.transaction('models').objectStore('models').getKey(sha);
      request.onerror = () => reject(request.error);
      request.onsuccess = () => resolve(request.result);
    });
    db.close();
    return key === sha;
  }, manifest.artifacts[cold.variant].sha256);
  await page.reload();
  const warm = await classify({ label: 'Beagle' });
  assert.equal(warm.source, 'IndexedDB');
  assert.equal(warm.sessionReused, false);
  const warmCount = getModelRequests().length;
  const selectedFilename = manifest.artifacts[cold.variant].file;
  assert.equal(getModelRequests().filter(file => file.endsWith(selectedFilename)).length, 1);
  if (!process.env.DOG_TEST_FAIL_PORTABLE) assert.equal(warmCount, downloadCount);
  const rotated = await classify({ upload: fileURLToPath(new URL('./fixtures/rotated.jpg', import.meta.url)),
    reference: 'rotated.jpg' });
  assert.equal(getModelRequests().length, warmCount);
  assert.equal(await page.locator('#examples button[aria-pressed="true"]').count(), 0);
  await page.locator('#file').setInputFiles(fileURLToPath(new URL('../example_dogs/germanshort-hairedpointer.jpg', import.meta.url)));
  await page.getByText('Chesapeake Bay Retriever', { exact: true }).waitFor();
  await assertFitsOnScreen('Long breed names');

  await page.setViewportSize({ width: 390, height: 664 });
  await page.evaluate(() => { document.documentElement.style.fontSize = '200%'; });
  const zoomed = await page.evaluate(() => ({
    pageWidth: document.documentElement.scrollWidth,
    viewportWidth: innerWidth,
    namesFit: Array.from(document.querySelectorAll('#predictions strong')).every(name => name.scrollWidth <= name.clientWidth),
  }));
  assert.ok(zoomed.pageWidth <= zoomed.viewportWidth && zoomed.namesFit, 'large text should reflow without clipping');
  await page.evaluate(() => document.documentElement.style.removeProperty('font-size'));

  await page.locator('#file').setInputFiles({
    name: 'damaged.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('not an image'),
  });
  await page.getByText('Choose a valid JPEG or PNG image.', { exact: true }).waitFor();
  assert.equal(await page.getByRole('button', { name: 'Try again', exact: true }).isVisible(), false);
  assert.equal(getModelRequests().length, warmCount);
  await page.reload();
  await page.locator('#file').setInputFiles({
    name: 'damaged.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('not an image'),
  });
  await page.getByText('Choose a valid JPEG or PNG image.', { exact: true }).waitFor();
  assert.equal(await examplePicker.isVisible(), false);
  await classify({ upload: fileURLToPath(new URL('./fixtures/rotated.jpg', import.meta.url)), reference: 'rotated.jpg' });
  await selectedPhoto.waitFor();
  assert.equal(await examplePicker.isVisible(), true);
  assert.equal(await page.getByText('Change photo', { exact: true }).isVisible(), true);
  const evaluations = [];
  if (process.env.DOG_TEST_EVALUATE) {
    const bundle = await build({
      publicDir: false,
      logLevel: 'error',
      build: {
        write: false,
        lib: { entry: 'tests/browser-evaluation.js', formats: ['es'] },
        rollupOptions: { output: { inlineDynamicImports: true } },
      },
    });
    serverOptions.evaluationModule = bundle[0].output.find(output => output.type === 'chunk').code;
    const raw = await readFile(new URL('./fixtures/example-probabilities.f32', import.meta.url));
    const referenceList = JSON.parse(await readFile(new URL('./fixtures/example-labels.json', import.meta.url)));
    const limit = Number(process.env.DOG_TEST_EVALUATE_LIMIT ?? referenceList.length);
    assert.ok(Number.isInteger(limit) && limit > 0 && limit <= referenceList.length);
    const references = referenceList.slice(0, limit);
    const expectedProbabilities = Array.from({ length: raw.length / 4 }, (_, index) => raw.readFloatLE(index * 4));
    // Release the app worker before measuring each graph in the benchmark harness.
    await page.goto(url);
    for (const candidate of process.env.DOG_TEST_EVALUATE.split(',')) {
      const [variant, backend = variant === 'fp16' ? 'webgpu' : 'wasm'] = candidate.split(':');
      const report = await page.evaluate(async ({ url, ...options }) => {
        const { evaluateBrowser } = await import(url + 'browser-evaluation.js');
        return evaluateBrowser(url, options);
      }, { url, variant, backend, references, expectedProbabilities });
      evaluations.push(report);
    }
  }
  console.log(JSON.stringify({
    devicePreset: process.env.DOG_TEST_DEVICE ?? null,
    browser: (await page.evaluate(() => navigator.userAgent)),
    adapter: await page.evaluate(async () => {
      const adapter = await navigator.gpu?.requestAdapter();
      return adapter ? { architecture: adapter.info.architecture, shaderF16: adapter.features.has('shader-f16') } : null;
    }),
    crossOriginIsolated: await page.evaluate(() => crossOriginIsolated),
    modelRequests: getModelRequests(), runtimeRequests: requests.filter(url => url.endsWith(".wasm")),
    cold, warm, repeated, rotated, evaluations,
  }, null, 2));
} finally {
  await context?.close();
  await new Promise(resolve => server.close(resolve));
  await rm(profile, { recursive: true, force: true });
}
