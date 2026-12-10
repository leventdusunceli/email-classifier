import html

import gradio as gr

from classifiers.registry import CLASSIFIERS
from common import CATEGORIES

EXAMPLES = [
    "Hallo, gestern hat ein Sturm unser Garagendach beschädigt. Wie melde ich den Schaden an?",
    "Hi, my premium went up this month. Can you explain why?",
    "Ich beschwere mich: Meine Erstattung wartet seit drei Monaten und niemand antwortet!",
]

DESCRIPTION = (
    "Demo trained on synthetic emails. Do not paste real personal or health data; nothing is stored.\n\n"
    "**Categories:** " + "; ".join(f"**{k}** = {v}" for k, v in CATEGORIES.items())
)

STYLE = """<style>
.cards{display:flex;gap:16px;flex-wrap:wrap}
.card{flex:1;min-width:260px;border:1px solid #ccc;border-radius:8px;padding:12px}
.pred{font-size:1.4em;font-weight:600;margin:8px 0}
.chip{display:inline-block;margin:2px;padding:2px 8px;border:1px solid #ccc;border-radius:12px;color:#888}
.chip.on{background:#2563eb;border-color:#2563eb;color:#fff}
</style>"""


def card(name, label, conf):
    chips = "".join(
        f'<span class="chip{" on" if c == label else ""}">{html.escape(c)}</span>'
        for c in CATEGORIES
    )
    return (
        f'<div class="card"><b>{html.escape(name)}</b>'
        f'<div class="pred">{html.escape(label)} <small>{conf:.0%}</small></div>{chips}</div>'
    )


def classify(text):
    text = text.strip()[:5000]  # cap input length to bound compute
    if not text:
        return "Paste an email first."
    cards = "".join(card(name, *predict(text)) for name, predict in CLASSIFIERS.items())
    return f'{STYLE}<div class="cards">{cards}</div>'


demo = gr.Interface(
    classify,
    gr.Textbox(lines=8, label="Email text"),
    gr.HTML(label="Result"),
    title="Email categorizer",
    description=DESCRIPTION,
    examples=EXAMPLES,
    cache_examples=False,
    flagging_mode="never",
    submit_btn="Classify",
)

if __name__ == "__main__":
    for predict in CLASSIFIERS.values():
        predict("warm up")  # load models now so the first click is fast
    demo.launch()
