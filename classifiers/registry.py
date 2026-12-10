"""All classifiers share one signature, predict(text) -> (label, confidence). Models load on first use."""
from classifiers import baseline, bert, qwen

CLASSIFIERS = {
    "TF-IDF + LogReg": baseline.predict,
    "DistilBERT (fine-tuned)": bert.predict,
    "Qwen2.5-0.5B (prompted)": qwen.predict,
}
