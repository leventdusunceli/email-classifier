"""Writes the models for the browser demo into docs/.

uv run --with "onnx<1.18" --with "onnxruntime<1.20" python export_web.py   (after classifiers.baseline and classifiers.bert)

docs/model.json holds the TF-IDF weights and the Qwen prompt. DistilBERT is converted to ONNX, compressed to
8-bit and split, because GitHub rejects files over 100 MB. Qwen is not exported: the page loads a ready-made
ONNX version from Hugging Face.
"""
import json
import os
import shutil
import tempfile

import joblib
import numpy as np
import onnx
import onnxruntime
import torch
from onnx.external_data_helper import set_external_data
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification

from classifiers import baseline, bert, qwen
from common import CATEGORIES, load_split

OUT = "docs/models/distilbert"
GRAPH = f"{OUT}/onnx/model_quantized.onnx"


def export_json():
    pipeline = joblib.load(baseline.PATH)
    vec, clf = pipeline[0], pipeline[1]
    weights = clf.coef_.T
    model = {
        "categories": CATEGORIES,
        "classes": list(clf.classes_),
        "intercept": clf.intercept_.round(4).tolist(),
        # term -> [idf, one weight per class]
        "terms": {t: [round(float(x), 4) for x in (vec.idf_[i], *weights[i])] for t, i in vec.vocabulary_.items()},
        "qwen": {"system": qwen.SYSTEM, "answers": qwen.STYLES[qwen.BEST][0], "shots": qwen.SHOTS},
    }
    with open("docs/model.json", "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False, separators=(",", ":"))


def save_split(graph):
    """Largest weight (the word embeddings) goes into one data file, the rest into a second."""
    names = [os.path.basename(GRAPH) + "_data", os.path.basename(GRAPH) + "_data_1"]
    weights = [t for t in graph.graph.initializer if len(t.raw_data) > 1024]
    largest = max(weights, key=lambda t: len(t.raw_data))
    data = [bytearray(), bytearray()]
    for t in weights:
        part = 0 if t is largest else 1
        set_external_data(t, location=names[part], offset=len(data[part]), length=len(t.raw_data))
        data[part] += t.raw_data
        t.ClearField("raw_data")
        t.data_location = onnx.TensorProto.EXTERNAL
    for name, blob in zip(names, data):
        with open(f"{OUT}/onnx/{name}", "wb") as f:
            f.write(blob)
    with open(GRAPH, "wb") as f:
        f.write(graph.SerializeToString())


def export_distilbert():
    os.makedirs(f"{OUT}/onnx", exist_ok=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copy(f"{bert.PATH}/{name}", OUT)
    model = AutoModelForSequenceClassification.from_pretrained(
        bert.PATH, attn_implementation="eager", return_dict=False).eval()
    ids = torch.ones(1, 8, dtype=torch.long)
    any_length = {0: "batch", 1: "tokens"}
    with tempfile.TemporaryDirectory() as tmp:
        torch.onnx.export(model, (ids, ids), f"{tmp}/full.onnx", opset_version=17,
                          input_names=["input_ids", "attention_mask"], output_names=["logits"],
                          dynamic_axes={"input_ids": any_length, "attention_mask": any_length, "logits": {0: "batch"}})
        # per_channel keeps accuracy; without reduce_range, int8 sums overflow on x86 and accuracy collapses
        quantize_dynamic(f"{tmp}/full.onnx", f"{tmp}/small.onnx", weight_type=QuantType.QInt8,
                         per_channel=True, reduce_range=True)
        save_split(onnx.load(f"{tmp}/small.onnx"))


def check_distilbert():
    """Compression changes predictions a little; fail if it changes them a lot."""
    tok, model = bert._load()
    session = onnxruntime.InferenceSession(GRAPH, providers=["CPUExecutionProvider"])
    test = load_split()[1]
    small, full = [], []
    for text in test.text:
        x = tok(text, truncation=True, max_length=128, return_tensors="np")
        logits = session.run(None, {"input_ids": x["input_ids"], "attention_mask": x["attention_mask"]})[0]
        small.append(model.config.id2label[int(logits.argmax())])
        full.append(bert.predict(text)[0])
    agreement = np.mean(np.array(small) == np.array(full))
    print(f"compressed DistilBERT: accuracy {np.mean(test.label.to_numpy() == np.array(small)):.3f} "
          f"(original {np.mean(test.label.to_numpy() == np.array(full)):.3f}), same answer on {agreement:.1%}")
    assert agreement > 0.9, "compressed model differs too much from the original"


if __name__ == "__main__":
    export_json()
    export_distilbert()
    check_distilbert()
