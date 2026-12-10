import functools
import os

import torch
from tqdm import tqdm  # training progress bar
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import load_split

NAME = "distilbert/distilbert-base-multilingual-cased"
PATH = os.environ.get("BERTH_PATH" , "models/bert")


def fit(epochs=4, batch=16, lr=5e-5):
    "Fitting bert model, then save"
    torch.manual_seed(0)
    train, _ = load_split()
    labels = sorted(train.label.unique())
    tok = AutoTokenizer.from_pretrained(NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        NAME,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={lab: i for i, lab in enumerate(labels)},
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    texts = train.text.tolist()
    y = torch.tensor(train.label.map(model.config.label2id).to_numpy())
    model.train()

    for epoch in range(epochs):
        order = torch.randperm(len(texts))
        bar = tqdm(range(0, len(texts), batch), desc=f"epoch {epoch + 1}/{epochs}")
        for i in bar:
            idx = order[i : i + batch]
            x = tok(
                [texts[j] for j in idx],
                truncation=True,
                max_length=128,
                padding=True,
                return_tensors="pt",
            )
            loss = model(**x, labels=y[idx]).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            bar.set_postfix(loss=f"{loss.item():.3f}")
    os.makedirs(PATH, exist_ok=True)
    model.save_pretrained(PATH)
    tok.save_pretrained(PATH)


@functools.cache
def _load():
    tok = AutoTokenizer.from_pretrained(PATH)
    return tok, AutoModelForSequenceClassification.from_pretrained(PATH).eval()


def predict(text):
    """Shared classifier signature: text -> (label, confidence)."""
    tok, model = _load()
    with torch.no_grad():
        logits = model(
            **tok(text, truncation=True, max_length=128, return_tensors="pt")
        ).logits
    p = logits.softmax(-1)[0]
    i = p.argmax().item()
    return model.config.id2label[i], p[i].item()


if __name__ == "__main__":
    fit()
