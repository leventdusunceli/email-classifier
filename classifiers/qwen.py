"""Prompted LLM classifier (Qwen2.5-0.5B-Instruct, no training).

The model never writes free text: it reads the prompt once and we compare the scores of one
answer token per category, so every reply is a valid category and comes with a confidence.
Run `uv run python -m classifiers.qwen` to compare the prompt styles on a sample of the training set.
"""
import functools

import torch
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import CATEGORIES, load_split

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
LABELS = list(CATEGORIES)
SYSTEM = "You sort incoming emails of an insurer for people living or travelling abroad. Reply with the category only."
LETTERS = list("ABCDEFGHI")
WORDS = ["advice", "change", "cancel", "payment", "claim", "login", "partner", "other", "spam"]  # order of LABELS
SHOTS = [  # one hand-written example per category, none taken from the dataset
    "Which plan would suit my aunt who visits for two months?",
    "Please send me proof that I am insured.",
    "I am moving home, end my contract and return the unused premium.",
    "I received a reminder although I already paid.",
    "Attached is the bill from my doctor, please reimburse it.",
    "The app does not accept my password.",
    "Our agency is still waiting for last month's commission.",
    "I am out of the office until Monday.",
    "Congratulations, you won a phone! Click here.",
]
STYLES = {  # name -> (answer tokens, show worked examples)
    "letters": (LETTERS, False),
    "letters+examples": (LETTERS, True),
    "words": (WORDS, False),
    "words+examples": (WORDS, True),
}
BEST = "words+examples"


@functools.cache
def _load():
    tok = AutoTokenizer.from_pretrained(NAME)
    return tok, AutoModelForCausalLM.from_pretrained(NAME).eval()


def predict(text, style=BEST):
    """Shared classifier signature: text -> (label, confidence)."""
    tok, model = _load()
    answers, with_examples = STYLES[style]
    menu = "\n".join(f"{answer}: {CATEGORIES[label]}" for answer, label in zip(answers, LABELS))
    chat = [{"role": "system", "content": f"{SYSTEM}\nCategories:\n{menu}"}]
    if with_examples:
        for example, answer in zip(SHOTS, answers):
            chat += [{"role": "user", "content": example}, {"role": "assistant", "content": answer}]
    chat.append({"role": "user", "content": text[:1500]})
    ids = [tok.encode(answer, add_special_tokens=False)[0] for answer in answers]
    assert len(set(ids)) == len(ids), "answers must start with different tokens"
    x = tok.apply_chat_template(chat, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    with torch.no_grad():
        p = model(**x, logits_to_keep=1).logits[0, -1, ids].softmax(-1)
    i = p.argmax().item()
    return LABELS[i], p[i].item()


if __name__ == "__main__":
    train, _ = load_split()  # never pick a prompt on the test set
    sample = train.groupby("label").sample(10, random_state=0)
    for style in STYLES:
        pred = [predict(t, style)[0] for t in tqdm(sample.text, desc=style)]
        f1 = f1_score(sample.label, pred, average="macro")
        print(f"{style}: accuracy {accuracy_score(sample.label, pred):.3f}, macro-F1 {f1:.3f}", flush=True)
