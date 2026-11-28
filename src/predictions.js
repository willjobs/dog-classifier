export function rankLogits(logits, labels, count) {
  if (logits.length !== labels.length || !logits.every(Number.isFinite)) {
    throw new Error('The model returned invalid predictions.');
  }
  const maximum = Math.max(...logits);
  const scores = Array.from(logits, logit => Math.exp(logit - maximum));
  const total = scores.reduce((sum, score) => sum + score, 0);
  return scores.map((score, index) => ({ label: labels[index], confidence: score / total }))
    .sort((a, b) => b.confidence - a.confidence)
    .slice(0, count);
}
