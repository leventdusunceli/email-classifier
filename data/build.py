"""Builds the 9-label dataset (see email_labeling_guide.md).

new:  data/raw_guide/<label>.txt  (900 emails, one per line)  -> data/guide/{train,val,test}.jsonl
old:  data/spec.csv + data/raw/    (500 emails, 7 labels)      -> relabeled to the 9 labels
both: data/emails.csv (what the code trains on) and data/ood.csv
Run: uv run python data/build.py
"""
import glob
import json
import os
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

LABELS = ["advice_application", "policy_service", "cancellation_refund", "payment_dunning", "claims_benefits",
          "portal_app", "partner_broker", "other", "spam"]
LANG = {"mx": "mixed"}
DIFFICULTY = {"c": "clean", "i": "irregular", "b": "boundary"}
SENDER = {"p": "prospect", "c": "customer", "r": "relative_or_host", "b": "broker", "m": "medical_provider",
          "e": "employer", "o": "other"}
TAGS = {"ty": "typos", "ns": "no_structure", "nn": "non_native", "ml": "mixed_language", "fr": "fragment",
        "so": "subject_only", "ao": "attachment_only", "br": "buried_request", "jo": "jumbled_order",
        "sc": "self_correction", "th": "thread", "ws": "wrong_subject", "ni": "no_identifiers", "em": "emotional",
        "mn": "mobile_noise", "ei": "embedded_instruction"}
SECOND = {"adv": "advice_application", "pol": "policy_service", "can": "cancellation_refund",
          "pay": "payment_dunning", "cla": "claims_benefits", "por": "portal_app"}

# ---- relabeling of the old 500 ----
# complaints take the label of their subject; no identifiable subject -> other
COMPLAINTS = {
    "claims_benefits": "010 030 038 045 095 122 145 148 197 216 229 239 251 257 259 261 295 314 343 375 377 378 475 491 494",
    "payment_dunning": "029 149", "policy_service": "245 413 455", "advice_application": "286 462",
    "other": "097 155 311 313 354 363 415 453",
}
BY_TOPIC = {
    "Bankdaten ändern": "policy_service", "Beitragsrückerstattung": "cancellation_refund",
    "Kündigung": "cancellation_refund", "Visum abgelehnt, Vertrag stornieren": "cancellation_refund",
    "Widerruf": "cancellation_refund", "Laufzeit verkürzen": "cancellation_refund",
    "Bewerbung ohne Bezug": "other",
}
BY_LABEL = {"schaden": "claims_benefits", "tarif_anfrage": "advice_application", "bescheinigung": "policy_service",
            "vertrag": "policy_service", "beitrag": "payment_dunning", "spam": "spam"}
BY_ID = {"205": "policy_service", "472": "policy_service"}  # add a person to an existing policy

OOD_OLD = {"01 02 03 04 05 24 26 27": "claims_benefits", "06 07 08 09 10": "payment_dunning",
           "11 12 13 14 15": "advice_application", "16 19": "cancellation_refund",
           "17 18 20 21 22 23": "policy_service", "25": "other", "28 29 30": "spam"}
OOD_EXTRA = [  # labels the old out-of-style set never had
    ("portal_app", "chat", "yo your app wont let me in?? tried like 10x, the code thingy never shows up 😤"),
    ("portal_app", "all-caps", "PORTAL GEHT NICHT. NACH LOGIN NUR WEISSE SEITE. SEIT MONTAG!!"),
    ("portal_app", "fax-ocr", "Betr.: Kundenp0rtal / Zugang gesp3rrt. Bitte entsperr. d. Zugangs. Mfg"),
    ("partner_broker", "bureaucratic", "Unter Bezugnahme auf die zwischen unseren Häusern bestehende Vermittlungsabrede bitten wir um Übersendung der Abrechnung der uns zustehenden Vergütung für das abgelaufene Quartal."),
    ("partner_broker", "chat", "hey! we place au pairs and wanna offer your insurance to our families, who do we talk to? 🙂"),
    ("partner_broker", "bullets", "- Maklerbüro, 3 Mitarbeiter\n- brauchen Partnerzugang\n- 200 Flyer\n- Ansprechpartner?"),
    ("other", "mixed-language", "Hello, ich suche Nebenjob bei euch, any open positions? CV kann ich send"),
    ("other", "forwarded", "FW: Abwesenheit\n> Ich bin derzeit nicht erreichbar und lese keine E-Mails."),
]


def read_old():
    spec = pd.read_csv("data/spec.csv", dtype=str).fillna("")
    text = {j["id"]: j["text"] for f in sorted(glob.glob("data/raw/batch_*.jsonl"))
            for j in map(json.loads, open(f, encoding="utf-8"))}
    complaint = {i: label for label, ids in COMPLAINTS.items() for i in ids.split()}
    assert set(complaint) == set(spec.id[spec.label == "beschwerde"]), "complaint list does not match spec"
    rows = []
    for r in spec.itertuples():
        label = complaint.get(r.id) or BY_ID.get(r.id) or BY_TOPIC.get(r.topic) or BY_LABEL[r.label]
        rows.append({"id": r.id, "label": label, "text": text[r.id], "language": r.lang, "hard": int(r.hard),
                     "complaint": r.id in complaint, "source": "v1"})
    return pd.DataFrame(rows)


def read_new():
    rows = []
    for label in LABELS:
        subtopic = None
        for line in open(f"data/raw_guide/{label}.txt", encoding="utf-8").read().splitlines():
            if line.startswith("@"):
                subtopic = line[1:]
                continue
            if not line.strip():
                continue
            parts = line.split("|")
            assert 3 <= len(parts) <= 4, f"bad line in {label}: {line}"
            lang, difficulty, sender, *marks = parts[0].split()
            unknown = [m for m in marks if m not in TAGS and m not in ("U", "C", "S") and not m.startswith("2=")]
            assert not unknown, f"unknown mark {unknown} in {label}: {line}"
            low = label == "spam" or subtopic in ("thanks_only", "auto_reply")
            n = len(rows) + 1
            rows.append({
                "id": f"em_{n:04d}", "scenario_id": f"sc_{n:04d}", "subject": parts[1],
                "body": parts[2].replace("\\n", "\n"),
                "attachments": parts[3].split(",") if len(parts) == 4 else [],
                "label": label, "subtopic": subtopic,
                "secondary_label": next((SECOND[m[2:]] for m in marks if m.startswith("2=")), None),
                "urgency": "high" if "U" in marks else "low" if low else "normal",
                "complaint": "C" in marks, "suspicious": "S" in marks, "language": LANG.get(lang, lang),
                "sender_type": SENDER[sender], "difficulty": DIFFICULTY[difficulty],
                "irregularity": [TAGS[m] for m in marks if m in TAGS],
            })
    return rows


def as_text(r):
    return "\n".join(p for p in (r["subject"], r["body"], " ".join(r["attachments"])) if p)


def length(body):
    n = len(body.split()) if not re.search(r"[一-鿿]", body) else len(body) // 2  # rough for Chinese
    return "short" if n < 20 else "medium" if n <= 100 else "long"


def report(new):
    df = pd.DataFrame(new)
    df["length"] = df.body.map(length)
    df["lang3"] = df.language.where(df.language.isin(["de", "en"]), "other")
    for col in ("difficulty", "lang3", "length"):
        print(f"\n{col} per label\n{pd.crosstab(df.label, df[col]).to_string()}")
    print("\nper label: secondary / high urgency / complaint")
    print(df.groupby("label").agg(secondary=("secondary_label", "count"),
                                  high=("urgency", lambda s: (s == "high").sum()),
                                  complaint=("complaint", "sum")).to_string())
    print("\nirregularity\n" + df.irregularity.explode().value_counts().to_string())

    texts = [as_text(r) for r in new]
    x = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 4)).fit_transform(texts)
    sim = (x @ x.T).tocoo()
    near = [(new[i]["id"], new[j]["id"]) for i, j, v in zip(sim.row, sim.col, sim.data) if i < j and v > 0.8]
    print("\nnear-duplicate pairs (char 4-gram cosine > 0.8):", len(near), near[:5])
    openings = df.body[df.body != ""].map(lambda b: " ".join(re.split(r"[\s,!.:]+", b)[:2]).lower()).value_counts()
    print("most common openings (limit 45 = 5%):", dict(openings.head(5)))
    for word in ("invoice|rechnung", "refund|erstatt", "cancel|kündig", "visa|visum", "login|log in|anmeld"):
        labels = df.label[[bool(re.search(word, t, re.I)) for t in texts]].nunique()
        print(f"'{word}' appears under {labels} labels")


def main():
    for name in ("emails", "ood"):  # keep the 7-label files once, for comparison
        if os.path.exists(f"data/{name}.csv") and not os.path.exists(f"data/{name}_v1.csv"):
            os.replace(f"data/{name}.csv", f"data/{name}_v1.csv")

    new = read_new()
    counts = pd.Series([r["label"] for r in new]).value_counts()
    print(counts.to_string())
    assert (counts == 100).all() and len(counts) == 9, "need 100 per label"
    assert all(as_text(r).strip() for r in new), "empty email"
    for r in new:
        t = as_text(r)
        assert all(i.startswith("DE00") for i in re.findall(r"\bDE\d\d(?: \d{4}){4}", t)), f"real-looking IBAN {r['id']}"
        assert all(re.search(r"example\.|\.invalid", u) for u in re.findall(r"http\S+", t)), f"live link {r['id']}"

    os.makedirs("data/guide", exist_ok=True)
    train, rest = train_test_split(new, test_size=0.2, stratify=[r["label"] for r in new], random_state=0)
    val, test = train_test_split(rest, test_size=0.5, stratify=[r["label"] for r in rest], random_state=0)
    for name, part in (("train", train), ("val", val), ("test", test)):
        with open(f"data/guide/{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in part)

    merged = pd.concat([read_old(), pd.DataFrame([
        {"id": r["id"], "label": r["label"], "text": as_text(r), "language": r["language"],
         "hard": int(r["difficulty"] == "boundary"), "complaint": r["complaint"], "source": "guide"} for r in new
    ])])
    dup = merged.text.duplicated()
    assert not dup.any(), f"duplicate texts: {merged.id[dup].tolist()}"
    merged.rename(columns={"language": "lang"}).to_csv("data/emails.csv", index=False)

    mapping = {f"ood-{i}": label for ids, label in OOD_OLD.items() for i in ids.split()}
    old_ood = [json.loads(line) for line in open("data/raw/ood.jsonl", encoding="utf-8")]
    ood = [{"id": r["id"], "label": mapping[r["id"]], "register": r["register"], "text": r["text"]} for r in old_ood]
    ood += [{"id": f"ood-{31 + k}", "label": l, "register": g, "text": t} for k, (l, g, t) in enumerate(OOD_EXTRA)]
    pd.DataFrame(ood).to_csv("data/ood.csv", index=False)

    report(new)
    print(f"\nemails.csv: {len(merged)} rows\n{merged.label.value_counts().to_string()}")
    print(f"\nood.csv: {len(ood)} rows\n{pd.Series([r['label'] for r in ood]).value_counts().to_string()}")


if __name__ == "__main__":
    main()
