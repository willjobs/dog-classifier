const STORE = 'models';

async function validBytes(buffer, artifact) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength !== artifact.bytes) return false;
  const hash = await globalThis.crypto.subtle.digest('SHA-256', buffer);
  return Array.from(new Uint8Array(hash), value => value.toString(16).padStart(2, '0')).join('') === artifact.sha256;
}

function openCache() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open('dog-breed-classifier', 1);
    let timedOut = false;
    const timeout = setTimeout(() => {
      timedOut = true;
      reject(new Error('Model cache timed out'));
    }, 1500);
    request.onupgradeneeded = () => request.result.createObjectStore(STORE);
    request.onsuccess = () => {
      clearTimeout(timeout);
      const db = request.result;
      db.onversionchange = () => db.close();
      if (timedOut) db.close();
      else resolve(db);
    };
    request.onerror = () => {
      clearTimeout(timeout);
      reject(request.error);
    };
  });
}

function read(db, key) {
  return new Promise((resolve, reject) => {
    const request = db.transaction(STORE).objectStore(STORE).get(key);
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

function update(db, active, key, bytes) {
  return new Promise((resolve, reject) => {
    const transaction = db.transaction(STORE, 'readwrite');
    const store = transaction.objectStore(STORE);
    transaction.oncomplete = resolve;
    transaction.onabort = () => reject(transaction.error);
    const keys = store.getAllKeys();
    keys.onsuccess = () => {
      for (const old of keys.result) {
        if (!active.includes(old) || (old === key && !bytes)) store.delete(old);
      }
      if (bytes) store.put(bytes, key);
    };
  });
}

async function download(url, artifact, onProgress) {
  onProgress(0, artifact.bytes);
  const response = await fetch(url, { cache: 'force-cache' });
  if (!response.ok || !response.body) throw new Error(`Model download failed (HTTP ${response.status}).`);
  const data = new Uint8Array(artifact.bytes);
  const reader = response.body.getReader();
  let offset = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (offset + value.length > data.length) throw new Error('Model download is larger than expected.');
      data.set(value, offset);
      offset += value.length;
      onProgress(offset, data.length);
    }
  } finally {
    await reader.cancel().catch(() => {});
  }
  if (offset !== data.length || !await validBytes(data.buffer, artifact)) {
    throw new Error('Model download did not pass its integrity check. Reload the page to try again.');
  }
  return data.buffer;
}

export async function loadModelBytes(url, artifact, active, onProgress) {
  let db;
  let save = Promise.resolve();
  try {
    try {
      db = await openCache();
      const cached = await read(db, artifact.sha256);
      if (await validBytes(cached, artifact)) {
        save = update(db, active);
        return { bytes: cached, source: 'IndexedDB' };
      }
      if (cached !== undefined) save = update(db, active, artifact.sha256).catch(() => {});
    } catch {
      // IndexedDB is best-effort in private browsing and under storage pressure.
    }
    const bytes = await download(url, artifact, onProgress);
    if (db) save = save.then(() => update(db, active, artifact.sha256, bytes));
    return { bytes, source: 'fetch' };
  } finally {
    save.catch(() => {}).finally(() => db?.close());
  }
}
