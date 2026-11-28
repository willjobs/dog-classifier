import { createClassifier, getManifest } from './engine.js';
import { decodeImage, preprocess } from './preprocess.js';

let classifier;
let queue = Promise.resolve();
let manifestPromise;
let activeId;

self.onmessage = ({ data: { id, file, root } }) => {
  queue = queue.then(async () => {
    try {
      const manifest = await (manifestPromise ??= getManifest(root).catch(error => {
        manifestPromise = undefined;
        throw error;
      }));
      self.postMessage({ id, phase: 'preprocessing' });
      const image = await decodeImage(file);
      const tensor = preprocess(image, manifest.input);
      classifier ??= createClassifier(root, manifest, status => self.postMessage({ id: activeId, ...status }));
      activeId = id;
      const result = await classifier.classify(tensor);
      self.postMessage({ id, result });
    } catch (error) {
      self.postMessage({ id, error: error instanceof Error ? error.message : String(error) });
    }
  });
};
