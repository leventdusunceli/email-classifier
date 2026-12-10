import sqlite3

import pytest

from route import route_to_team, two_models_agree

# Independent copy of the agreed label -> team table.
TEAMS = {
    "advice_application": "sales",
    "policy_service": "service",
    "cancellation_refund": "contracts",
    "payment_dunning": "accounting",
    "claims_benefits": "claims",
    "portal_app": "it_support",
    "partner_broker": "partner_management",
    "other": "manual_review",
    "spam": "discard",
}


@pytest.mark.parametrize("label,team", TEAMS.items())
def test_confident_email_goes_to_its_team(label, team, tmp_path):
    assert route_to_team("x", lambda text: (label, 0.9), db=tmp_path / "r.db") == team


def test_threshold_boundary(tmp_path):
    db = tmp_path / "r.db"
    assert route_to_team("x", lambda text: ("claims_benefits", 0.6), db=db) == "claims"
    assert route_to_team("x", lambda text: ("claims_benefits", 0.59), db=db) == "manual_review"


def test_every_decision_is_logged(tmp_path):
    db = tmp_path / "r.db"
    route_to_team("Wasserschaden im Keller", lambda text: ("claims_benefits", 0.3), db=db)
    rows = sqlite3.connect(db).execute("select text, label, confidence, team from routing_log").fetchall()
    assert rows == [("Wasserschaden im Keller", "claims_benefits", 0.3, "manual_review")]


def test_disagreeing_models_send_the_email_to_a_person(monkeypatch):
    import baseline
    import bert

    monkeypatch.setattr(bert, "predict", lambda text: ("spam", 0.9))
    monkeypatch.setattr(baseline, "predict", lambda text: ("spam", 0.7))
    assert two_models_agree("x") == ("spam", 0.9)
    monkeypatch.setattr(baseline, "predict", lambda text: ("other", 0.7))
    assert two_models_agree("x") == ("spam", 0.0)
