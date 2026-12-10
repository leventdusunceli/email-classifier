"""Writes data/spec.csv: one row per email to write, sampled with a fixed seed.

The spec (not free improvisation) is what makes the dataset varied: every email
gets its own combination of topic, language, length, tone, noise and sender.
Run: uv run python data/make_spec.py
"""
import random
import pandas as pd

COUNTS = {  # realistic inbox mix, every class >= 35 so the test split has >= 10 per class
    "schaden": 110, "beitrag": 95, "tarif_anfrage": 90, "vertrag": 80,
    "bescheinigung": 50, "beschwerde": 40, "spam": 35,
}
TOPICS = {
    "schaden": ["Arztrechnung einreichen", "Krankenhausaufenthalt", "Zahnbehandlung", "Medikamente/Apotheke",
                "Notfall oder Rücktransport", "Unfall im Ausland", "Krankenwagen", "fehlende Unterlagen nachreichen"],
    "beitrag": ["Rechnung/Beitrag unklar", "Zahlung nicht angekommen", "Lastschrift zurückgebucht", "Ratenzahlung",
                "Beitragsrückerstattung", "doppelt bezahlt", "Zahlungserinnerung erhalten", "Bankdaten ändern"],
    "tarif_anfrage": ["Tarifvergleich Student", "Au-pair-Tarif", "Reise ins Ausland", "Familie mitversichern", "Vorerkrankungen",
                      "Leistungen im Tarif (z. B. Zahnarzt)", "Beginn und Dauer", "Angebot für Gruppe/Organisation"],
    "vertrag": ["Kündigung", "Vertragsverlängerung", "Adresse/Name ändern", "Laufzeit verkürzen", "Tarifwechsel",
                "Visum abgelehnt, Vertrag stornieren", "Widerruf", "Einreisedatum verschoben"],
    "bescheinigung": ["Versicherungsnachweis fürs Visum", "Bescheinigung für die Uni", "Nachweis auf Englisch", "Bescheinigung verloren",
                      "Nachweis für Ausländerbehörde", "Versicherungskarte/Police erneut senden"],
    "beschwerde": ["Erstattung dauert zu lange", "Ablehnung unverständlich", "unfreundlicher Kundenservice", "niemand erreichbar",
                   "falsche Auskunft erhalten", "Bearbeitung mehrfach verzögert"],
    "spam": ["Werbung/SEO-Angebot", "Phishing (Konto bestätigen)", "Gewinnspiel", "Krypto/Investment", "Newsletter fremder Firma",
             "Fake-Rechnung/Mahnung", "Bewerbung ohne Bezug", "Lieferdienst/Marketing"],
}
CH = {  # attribute -> (values, weights)
    "lang": (["de", "en"], [0.7, 0.3]),
    "length": (["one_liner", "short", "medium", "long"], [0.2, 0.4, 0.3, 0.1]),
    "tone": (["neutral", "polite", "terse", "frustrated"], [0.35, 0.3, 0.15, 0.2]),
    "noise": (["clean", "typos", "no_umlauts", "no_greeting"], [0.6, 0.2, 0.1, 0.1]),
    "sender": (["Student/in", "Au-pair", "Expat", "Reisende/r", "Eltern", "Arztpraxis/Klinik", "Uni/Akademisches Auslandsamt", "Gastfamilie"],
               [0.25, 0.15, 0.15, 0.15, 0.1, 0.08, 0.07, 0.05]),
    "country": (["Spanien", "Türkei", "USA", "Thailand", "Italien", "Indien", "Brasilien", "Kanada", "Frankreich", "Südafrika", "Japan", "Griechenland"], None),
}
HARD_P = 0.15  # share of emails that also touch a second topic

def make(seed=0):
    rng = random.Random(seed)
    rows = []
    for cat, n in COUNTS.items():
        for i in range(n):
            r = {"label": cat, "topic": TOPICS[cat][i % len(TOPICS[cat])]}  # round-robin: every subtopic is covered evenly
            for k, (vals, w) in CH.items():
                r[k] = rng.choices(vals, w)[0]
            hard = rng.random() < HARD_P
            others = [c for c in COUNTS if c not in (cat, "spam")]
            r["hard"] = int(hard)
            r["secondary"] = rng.choice(others) if hard else ""
            rows.append(r)
    rng.shuffle(rows)
    df = pd.DataFrame(rows)
    df.insert(0, "id", [f"{i:03d}" for i in range(1, len(df) + 1)])
    return df

if __name__ == "__main__":
    df = make()
    df.to_csv("data/spec.csv", index=False)
    print(df.label.value_counts().to_string(), "\nhard:", df.hard.sum(), "| de:", (df.lang == "de").sum())
