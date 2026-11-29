// Built only by the browser tests. Runs the identical decoder and inference engine.
import { createClassifier, getManifest } from '../src/engine.js';
import { rankLogits } from '../src/predictions.js';
import { decodeImage, preprocess } from '../src/preprocess.js';

export async function evaluateBrowser(root, { variant, backend, references, expectedProbabilities }) {
  const manifest = await getManifest(root);
  const classifier = createClassifier(root, manifest, () => {}, { variant, backend });
  const { labels } = manifest;
  const report = {
    top1: 0, top5: 0, top1Agreement: 0, disagreements: [],
    maxAbsProbabilityDelta: 0, meanAbsProbabilityDelta: 0, meanInferenceMs: 0,
  };
  try {
    for (let i = 0; i < references.length; i++) {
      const { file, label } = references[i];
      const response = await fetch(new URL(`example_dogs/${file}`, root));
      if (!response.ok) throw new Error(`Can't read ${file}`);
      const data = preprocess(await decodeImage(await response.blob()), manifest.input);
      const { logits, metrics } = await classifier.classify(data, { raw: true });
      const ranked = rankLogits(logits, labels, labels.length);
      const scores = new Map(ranked.map(entry => [entry.label, entry.confidence]));
      const expected = expectedProbabilities.slice(i * labels.length, (i + 1) * labels.length);
      const referenceIndex = expected.indexOf(Math.max(...expected));
      const prediction = ranked[0].label;
      if (prediction === label) report.top1++;
      if (ranked.slice(0, 5).some(entry => entry.label === label)) report.top5++;
      if (prediction === labels[referenceIndex]) report.top1Agreement++;
      else report.disagreements.push({ file, label, prediction, reference: labels[referenceIndex] });
      for (const [index, name] of labels.entries()) {
        const delta = Math.abs(scores.get(name) - expected[index]);
        report.maxAbsProbabilityDelta = Math.max(report.maxAbsProbabilityDelta, delta);
        report.meanAbsProbabilityDelta += delta;
      }
      report.meanInferenceMs += metrics.inferenceMs;
      report.backend = metrics.backend;
      report.variant = metrics.variant;
    }
  } catch (error) {
    throw new Error(String(error.cause ?? error));
  } finally {
    await classifier.release();
  }
  report.images = references.length;
  report.meanAbsProbabilityDelta /= references.length * labels.length;
  report.meanInferenceMs /= references.length;
  return report;
}
