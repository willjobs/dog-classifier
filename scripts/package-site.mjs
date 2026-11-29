import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { cp, readFile, readdir, rm, stat, writeFile } from 'node:fs/promises';

const models = 'dist/models';
const manifest = JSON.parse(await readFile(`${models}/manifest.json`, 'utf8'));
const artifacts = Object.values(manifest.artifacts);
const active = new Set(artifacts.map(artifact => artifact.file));

for (const file of await readdir(models)) {
  if (file.endsWith('.onnx') && !active.has(file)) await rm(`${models}/${file}`);
}
for (const artifact of artifacts) {
  const file = `${models}/${artifact.file}`;
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(file)) hash.update(chunk);
  if ((await stat(file)).size !== artifact.bytes || hash.digest('hex') !== artifact.sha256) {
    throw new Error(`Model does not match the manifest: ${file}`);
  }
}

await Promise.all([
  cp('example_dogs', 'dist/example_dogs', {
    recursive: true,
    filter: source => source === 'example_dogs' || source.endsWith('.jpg'),
  }),
  cp('dog_breeds.html', 'dist/dog_breeds.html'),
  writeFile('dist/.nojekyll', ''),
]);
