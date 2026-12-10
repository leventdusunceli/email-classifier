"""Classify an email, pick the responsible team and log the decision. Unsure emails go to a human.

uv run python route.py "Ich habe eine Mahnung bekommen, obwohl ich gezahlt habe."
"""
import sqlite3
import sys
from contextlib import closing
from datetime import datetime

from common import TEAM_FOR


def route_to_team(text, predict, threshold=0.6, db="routing.db"):
    label, confidence = predict(text)
    team = TEAM_FOR[label] if confidence >= threshold else "manual_review"
    # shortcut: stores the full email, fine for synthetic data; log an id or hash for real mail
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS routing_log (ts, text, label, confidence, team)")
        conn.execute("INSERT INTO routing_log VALUES (?, ?, ?, ?, ?)",
                     (datetime.now().isoformat(), text, label, float(confidence), team))
    return team


def two_models_agree(text):
    """Default router input: if TF-IDF and DistilBERT disagree, confidence 0 sends the email to a person."""
    import baseline  # imported here so the routing logic loads without any model
    import bert

    label, confidence = bert.predict(text)
    return label, confidence if baseline.predict(text)[0] == label else 0.0


if __name__ == "__main__":
    label, confidence = two_models_agree(sys.argv[1])
    team = route_to_team(sys.argv[1], lambda _: (label, confidence))
    print(f"{label} ({f'{confidence:.0%}' if confidence else 'models disagree'}) -> {team}")
