# Email categorizer

Sorts incoming insurance emails (German, English, a few other languages) into nine categories. It compares three ways to do that, all on a laptop CPU.

**[Try it in your browser](https://leventdusunceli.github.io/email-classifier/)** (all three classifiers; your text never leaves your machine).

**[Project presentation](https://leventdusunceli.github.io/email-classifier/slides.html)** (slides in German; use the arrow keys or swipe).

| classifier | what it is | accuracy | macro-F1 | sec/email |
| --- | --- | --- | --- | --- |
| `classifiers/baseline.py` | TF-IDF + logistic regression, tuned with cross-validation (scikit-learn) | 0.655 | 0.624 | 0.001 |
| `classifiers/bert.py` | DistilBERT multilingual, fine-tuned for 4 epochs (PyTorch, Transformers) | **0.705** | **0.699** | 0.059 |
| `classifiers/qwen.py` | Qwen2.5-0.5B-Instruct, prompted, not trained | 0.410 | 0.357 | 2.1 |

420 test emails, same split for all three. Full numbers: [results/results.md](results/results.md).

All emails are synthetic and AI-written. No real customer data.

## What the evaluation says

- **DistilBERT is ahead, but not clearly.** +0.05 accuracy over TF-IDF, 95% bootstrap interval -0.002 to 0.100.
  It fits its training data at 0.99, so more varied data should help more than more epochs.
- **They fail on different emails.** DistilBERT is much better on spam, portal problems and languages other
  than German and English; TF-IDF is better on advice requests.
- **A 0.5B model is too small for prompting here.** Eight prompt variants were compared on training emails
  (`uv run python -m classifiers.qwen` reruns the last four). The best still calls most spam an advice request.
- **Agreement is a useful safety net.** When TF-IDF and DistilBERT agree (61% of emails) they are right 88.7%
  of the time.


## Run it

Needs [uv](https://docs.astral.sh/uv/). The first run downloads the two base models (about 1.5 GB).

```bash
uv sync
uv run python -m classifiers.baseline   # train and save the baseline
uv run python -m classifiers.bert       # fine-tune DistilBERT, about 25 min on a 2017 Intel laptop
uv run python evaluate.py               # score all three, about 20 min (mostly Qwen)
uv run python app.py                    # web demo on http://127.0.0.1:7860
uv run pytest
```

`torch==2.2.2` and `numpy<2` are pinned because that is the last PyTorch built for Intel Macs.

## Files

```
common.py        categories, teams, the fixed train/test split
classifiers/     one file per model, each with predict(text) -> (label, confidence)
  baseline.py    TF-IDF + logistic regression
  bert.py        DistilBERT fine-tuning and prediction
  qwen.py        prompted LLM, compares answer-token scores, never generates text
  registry.py    lists the three for the app and the evaluation
evaluate.py      metrics, subsets, threshold table, confusion matrices
app.py           Gradio demo of all three
export_web.py    writes the browser demo's model files to docs/
docs/            the GitHub Pages demo
data/            dataset and the script that builds it (email_labeling_guide.md defines the labels)
```

## Limitations

- Synthetic, single-author data: scores on real mail are unknown and likely lower.
- 500 emails come from a first, more template-like batch and score higher (TF-IDF 0.86) than the 900 written
  to the labeling guide (0.54).
- The 38 out-of-style emails resemble the first batch, so they are not evidence of robustness
  (TF-IDF scores higher on them than on the test set).
- No blind second labeling, no email over 100 words, and urgent or complaint cases are mostly claims.
- DistilBERT reads the first 128 tokens, Qwen the first 1,500 characters.
