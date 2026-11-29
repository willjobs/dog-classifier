import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { setTimeout } from 'node:timers/promises';
import test from 'node:test';

import { IDBFactory } from 'fake-indexeddb';
import { loadModelBytes } from '../src/model-cache.js';

const bytesOf = text => new TextEncoder().encode(text);
const artifactFor = bytes => ({
  bytes: bytes.length,
  sha256: createHash('sha256').update(bytes).digest('hex'),
});
const progress = () => {};

function storage() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open('dog-breed-classifier', 1);
    request.onerror = () => reject(request.error);
    request.onsuccess = () => resolve(request.result);
  });
}

async function transact(method, ...args) {
  const db = await storage();
  try {
    return await new Promise((resolve, reject) => {
      const transaction = db.transaction('models', 'readwrite');
      const request = transaction.objectStore('models')[method](...args);
      transaction.oncomplete = () => resolve(request.result);
      transaction.onabort = () => reject(transaction.error);
    });
  } finally {
    db.close();
  }
}

async function waitForEntry(key) {
  for (let attempt = 0; attempt < 50; attempt++) {
    if (await transact('getKey', key)) return;
    await setTimeout(5);
  }
  assert.fail(`Cache write did not finish for ${key}`);
}

test('downloads once, replaces corrupted cache entries and prunes obsolete versions', async t => {
  const first = bytesOf('first verified model');
  const second = bytesOf('second verified model');
  const v1 = artifactFor(first);
  const v2 = artifactFor(second);
  let downloads = 0;
  const fetch = async url => {
    downloads++;
    return new Response(url === 'v1' ? first : second);
  };
  t.mock.method(globalThis, 'fetch', fetch);
  globalThis.indexedDB = new IDBFactory();

  assert.equal((await loadModelBytes('v1', v1, [v1.sha256], progress)).source, 'fetch');
  await waitForEntry(v1.sha256);
  assert.equal((await loadModelBytes('v1', v1, [v1.sha256], progress)).source, 'IndexedDB');
  assert.equal(downloads, 1);

  await transact('put', new ArrayBuffer(v1.bytes), v1.sha256);
  assert.equal((await loadModelBytes('v1', v1, [v1.sha256], progress)).source, 'fetch');
  await waitForEntry(v1.sha256);
  assert.equal(downloads, 2);

  await loadModelBytes('v2', v2, [v2.sha256], progress);
  await waitForEntry(v2.sha256);
  assert.deepEqual(await transact('getAllKeys'), [v2.sha256]);
});

test('storage can be unavailable, and partial or corrupt downloads fail validation', async t => {
  globalThis.indexedDB = undefined;
  const bytes = bytesOf('correct');
  const artifact = artifactFor(bytes);
  let payload = bytesOf('partial');
  t.mock.method(globalThis, 'fetch', async () => new Response(payload));
  await assert.rejects(loadModelBytes('model', artifact, [artifact.sha256], progress), /integrity check/);
  payload = bytes.subarray(0, 5);
  await assert.rejects(loadModelBytes('model', artifact, [artifact.sha256], progress), /integrity check/);
  payload = bytes;
  assert.deepEqual(new Uint8Array((await loadModelBytes('model', artifact, [], progress)).bytes), bytes);
});
