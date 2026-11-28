import { createReadStream } from 'node:fs';
import { stat } from 'node:fs/promises';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export function createStaticServer(options = {}) {
  const root = fileURLToPath(new URL('../dist/', import.meta.url));
  const base = '/streamlit-dogs/';
  const requests = [];

  const types = {
    '.css': 'text/css', '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript',
    '.wasm': 'application/wasm', '.json': 'application/json', '.jpg': 'image/jpeg',
  };
  const server = http.createServer(async (request, response) => {
    const pathname = new URL(request.url, 'http://localhost').pathname;
    requests.push(pathname);
    if (options.failPortable && pathname.includes("/models/fp16-weights-")) {
      return response.writeHead(503, { 'Cache-Control': 'no-store' }).end();
    }
    if (pathname === base + 'browser-evaluation.js' && options.evaluationModule) {
      return response.writeHead(200, { 'Content-Type': 'text/javascript' }).end(options.evaluationModule);
    }
    if (!pathname.startsWith(base)) return response.writeHead(404).end();
    const file = path.resolve(root, decodeURIComponent(pathname.slice(base.length)) || 'index.html');
    if (!file.startsWith(root)) return response.writeHead(404).end();
    try {
      const info = await stat(file);
      if (!info.isFile()) return response.writeHead(404).end();
      response.writeHead(200, {
        'Content-Type': types[path.extname(file)] ?? 'application/octet-stream',
        'Content-Length': info.size,
        'Cache-Control': 'no-store', // Prove persistent caching independent of the HTTP cache.
      });
      createReadStream(file).pipe(response);
    } catch {
      response.writeHead(404).end();
    }
  });

  return { root, base, server, requests };
}
