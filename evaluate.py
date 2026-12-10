"""Scores every classifier on the same test emails and on the out-of-style (OOD) set.

uv run python evaluate.py            predict, then write results/results.md
uv run python evaluate.py --report   rebuild the report from results/predictions.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from tqdm import tqdm

from common import load_split

PREDICTIONS = "results/predictions.csv"
REPORT = "results/results.md"


def run():
    from classifiers.registry import CLASSIFIERS

    data = pd.concat([load_split()[1].assign(split="test"), pd.read_csv("data/ood.csv").assign(split="ood")])
    rows = []
    for model, predict in CLASSIFIERS.items():
        predict("warm up")  # keep model loading out of the timing
        for r in tqdm(data.itertuples(), total=len(data), desc=model):
            start = time.perf_counter()
            pred, conf = predict(r.text)
            rows.append((model, r.split, r.id, r.label, pred, float(conf), time.perf_counter() - start))
    out = pd.DataFrame(rows, columns=["model", "split", "id", "label", "pred", "conf", "seconds"])
    out.to_csv(PREDICTIONS, index=False)


def table(df):
    """Markdown table from a DataFrame (index in the first column)."""
    rows = [[df.index.name or ""] + list(df.columns), ["---"] * (len(df.columns) + 1)]
    rows += [[i] + list(v) for i, v in zip(df.index, df.values)]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)


def interval(correct, n=2000):
    """95% bootstrap interval of a mean: how much a score depends on which emails were drawn."""
    means = np.random.default_rng(0).choice(correct, (n, len(correct))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return f"{low:.3f} to {high:.3f}"


def leakage(train, test, limit=0.8):
    """Share of test emails with a near-copy in the training set (character 4-gram cosine)."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 4)).fit(train.text)
    return ((vec.transform(test.text) @ vec.transform(train.text).T).max(axis=1).toarray() > limit).mean()


def report():
    train, test = load_split()
    p = pd.read_csv(PREDICTIONS, dtype={"id": str})
    p["correct"] = p.label == p.pred
    models = list(p.model.unique())
    t = p[p.split == "test"].merge(test[["id", "source", "lang", "hard"]], on="id")

    summary, routing = {}, []
    for m in models:
        a, o = t[t.model == m], p[(p.model == m) & (p.split == "ood")]
        summary[m] = {
            "accuracy": f"{a.correct.mean():.3f}", "95% interval": interval(a.correct.to_numpy()),
            "macro-F1": f"{f1_score(a.label, a.pred, average='macro'):.3f}",
            "OOD accuracy": f"{o.correct.mean():.3f}",
            "OOD macro-F1": f"{f1_score(o.label, o.pred, average='macro'):.3f}",
            "sec/email": f"{a.seconds.mean():.3f}",
        }
        for threshold in (0.4, 0.6, 0.8):
            auto = a[a.conf >= threshold]
            routing.append((m, threshold, f"{len(auto) / len(a):.0%}", f"{auto.correct.mean():.3f}" if len(auto) else "-"))

    recall = t.pivot_table(index="label", columns="model", values="correct", aggfunc="mean")[models].round(2)
    t["subset"] = np.where(t.source == "v1", "first batch (v1)", "guide batch")
    t["language"] = t.lang.where(t.lang.isin(["de", "en"]), "other")
    t["case"] = np.where(t.hard == 1, "two topics / boundary", "single topic")
    subsets = pd.concat([t.pivot_table(index=c, columns="model", values="correct", aggfunc="mean")[models]
                         for c in ("subset", "language", "case")]).round(3).rename_axis("subset")
    # the two trained models side by side, one row per email
    pred, conf, ok = (t.pivot(index="id", columns="model", values=v) for v in ("pred", "conf", "correct"))
    first, second = models[:2]
    for threshold in (0.0, 0.6):
        auto = (pred[first] == pred[second]) & (conf[second] >= threshold)
        routing.append(("TF-IDF and DistilBERT agree", threshold, f"{auto.mean():.0%}", f"{ok[second][auto].mean():.3f}"))
    routing = pd.DataFrame(routing, columns=["model", "threshold", "auto-routed", "accuracy of auto-routed"])
    diff = ok[second].astype(float) - ok[first].astype(float)

    parts = [
        "# Results",
        f"{len(train)} training, {len(test)} test, {p[p.split == 'ood'].id.nunique()} out-of-style emails. "
        f"Test emails with a near-copy in training: {leakage(train, test):.1%}.",
        "## Summary", table(pd.DataFrame(summary).T.rename_axis("model")),
        f"{second} minus {first} on the same emails: {diff.mean():+.3f} accuracy, "
        f"95% interval {interval(diff.to_numpy())}.",
        "## Recall per category (test)", table(recall),
        "## Accuracy on subsets (test)", table(subsets),
        "## Routing: what a confidence threshold buys", table(routing.set_index("model")),
        "## Confusion matrices (test; rows = truth, columns = prediction, first three letters)",
    ]
    for m in models:
        a = t[t.model == m]
        matrix = pd.crosstab(a.label, a.pred.str[:3].rename("pred"))
        parts += [f"### {m}", f"```\n{matrix.to_string()}\n```"]
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n\n".join(parts) + "\n")
    print("\n\n".join(parts[:5]))


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    if "--report" not in sys.argv:
        run()
    report()
