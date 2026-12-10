// Softmax over one score per label -> [best label, its probability].
export function best(labels, scores) {
  const top = Math.max(...scores);
  const exp = Array.from(scores, (s) => Math.exp(s - top));
  const i = exp.indexOf(1);
  return [labels[i], 1 / exp.reduce((a, b) => a + b)];
}

// Same scoring as the scikit-learn pipeline in classifiers/baseline.py: word and word-pair counts times IDF,
// L2-normalised, then logistic regression. tests/test_web.py checks both agree.
export function predict(model, text) {
  const words = text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) ?? [];
  const terms = words.concat(words.slice(1).map((w, i) => `${words[i]} ${w}`));
  const counts = new Map();
  for (const t of terms) if (Object.hasOwn(model.terms, t)) counts.set(t, (counts.get(t) ?? 0) + 1);

  const norm = Math.hypot(...[...counts].map(([t, n]) => n * model.terms[t][0])) || 1;
  const score = [...model.intercept];
  for (const [t, n] of counts) {
    const [idf, ...weights] = model.terms[t];
    weights.forEach((w, k) => (score[k] += (n * idf * w) / norm));
  }
  return best(model.classes, score);
}
