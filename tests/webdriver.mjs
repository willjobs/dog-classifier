import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { setTimeout } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';

import { createStaticServer } from './static-server.mjs';

const { base, server, requests } = createStaticServer();
const endpoint = process.env.DOG_TEST_WEBDRIVER;
if (!endpoint) throw new Error('Set DOG_TEST_WEBDRIVER to the local WebDriver server URL.');
const capabilities = JSON.parse(process.env.DOG_TEST_CAPABILITIES ?? '{"browserName":"firefox"}');
const reference = JSON.parse(await readFile(new URL('./reference.json', import.meta.url)));
let session;

async function command(resource, { method = 'GET', body } = {}) {
  if (process.env.DOG_TEST_VERBOSE) console.error(method, resource);
  const response = await fetch(endpoint + resource, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(120_000),
  });
  const { value } = await response.json();
  if (!response.ok) throw new Error(value?.message ?? `WebDriver HTTP ${response.status}`);
  return value;
}

async function call(resource, body) {
  return command(`/session/${session}${resource}`, { method: 'POST', body: body ?? {} });
}

async function run(script, ...args) {
  return call('/execute/sync', { script, args });
}

async function attach() {
  await run(`
    window.dogResults = [];
    const BrowserWorker = window.Worker;
    window.Worker = class extends BrowserWorker {
      constructor(...args) {
        super(...args);
        this.addEventListener('message', ({data}) => {
          if (data.result || data.error || data.phase === 'fallback') window.dogResults.push(data);
        });
      }
    };
  `);
}

function modelRequests() {
  return requests.filter(request => request.endsWith('.onnx'));
}

async function classify(label, upload) {
  await run('window.dogResults = [];');
  if (upload) {
    const element = await call('/element', { using: 'css selector', value: '#file' });
    const key = element['element-6066-11e4-a52e-4f735466cecf'];
    await call(`/element/${key}/value`, { text: upload, value: [upload] });
  } else {
    await run(`
      const picker = document.querySelector('#choose-example');
      if (!picker.hidden) picker.click();
      Array.from(document.querySelectorAll('#examples button')).find(b => b.textContent === arguments[0]).click();
    `, label);
  }

  const deadline = Date.now() + 45_000;
  let result;
  while (!result && Date.now() < deadline) {
    result = await run('return window.dogResults.find(entry => entry.result || entry.error);');
    if (!result) await setTimeout(200);
  }
  assert.ok(result?.result, JSON.stringify(await run('return {status: document.querySelector("#status").textContent, events: window.dogResults};')));
  const { predictions, metrics } = result.result;
  const displayed = await run('return Array.from(document.querySelectorAll("#predictions strong"), item => item.textContent);');
  assert.deepEqual(displayed, predictions.map(item => item.label));
  assert.equal(displayed.length, 5);
  assert.equal(displayed[0], reference[label][0].label);
  for (const prediction of predictions) {
    const expected = reference[label].find(item => item.label === prediction.label);
    if (expected) assert.ok(Math.abs(expected.confidence - prediction.confidence) < 0.02);
  }
  return metrics;
}

try {
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const url = `http://127.0.0.1:${server.address().port}${base}`;
  const created = await command('/session', { method: 'POST', body: { capabilities: { alwaysMatch: capabilities } } });
  session = created.sessionId;
  await call('/url', { url });
  await attach();
  assert.equal(modelRequests().length, 0);
  const cold = await classify('Beagle');
  assert.equal(cold.source, 'fetch');
  if (process.env.DOG_TEST_EXPECT_PROVIDER) assert.equal(cold.backend, process.env.DOG_TEST_EXPECT_PROVIDER);
  const count = modelRequests().length;
  assert.ok(count > 0);
  const repeated = await classify('Dalmatian');
  assert.equal(repeated.sessionReused, true);
  assert.equal(modelRequests().length, count);
  const cacheDeadline = Date.now() + 8000;
  let cached = false;
  while (!cached && Date.now() < cacheDeadline) {
    cached = await call('/execute/async', { script: `
      const done = arguments[arguments.length - 1];
      const open = indexedDB.open('dog-breed-classifier', 1);
      open.onerror = () => done(false);
      open.onsuccess = () => {
        const db = open.result;
        const get = db.transaction('models').objectStore('models').count();
        get.onsuccess = () => { db.close(); done(get.result > 0); };
        get.onerror = () => { db.close(); done(false); };
      };
    `, args: [] });
    if (!cached) await setTimeout(100);
  }
  assert.ok(cached);
  await call('/refresh');
  await attach();
  const warm = await classify('Beagle');
  assert.equal(warm.source, 'IndexedDB');
  assert.equal(warm.sessionReused, false);
  assert.equal(modelRequests().length, count);
  const rotated = await classify('rotated.jpg', fileURLToPath(new URL('./fixtures/rotated.jpg', import.meta.url)));
  assert.equal(modelRequests().length, count);
  const browser = await run('return navigator.userAgent;');
  const crossOriginIsolated = await run('return crossOriginIsolated;');
  console.log(JSON.stringify({
    browser, browserName: created.capabilities.browserName, browserVersion: created.capabilities.browserVersion,
    platform: created.capabilities.platformName, crossOriginIsolated, modelRequests: modelRequests(),
    runtimeRequests: requests.filter(url => url.endsWith(".wasm")), cold, repeated, warm, rotated,
  }, null, 2));
} finally {
  if (session) await command(`/session/${session}`, { method: 'DELETE' }).catch(() => {});
  await new Promise(resolve => server.close(resolve));
}
