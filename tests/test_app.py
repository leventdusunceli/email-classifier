from app import card
from common import CATEGORIES


def test_card_shows_model_label_and_confidence():
    html = card("DistilBERT", "claims_benefits", 0.873)
    assert "DistilBERT" in html and "claims_benefits" in html and "87%" in html


def test_card_lists_all_categories_and_marks_only_the_prediction():
    html = card("m", "policy_service", 0.5)
    assert all(c in html for c in CATEGORIES)
    assert html.count('class="chip on"') == 1
    assert html.count('class="chip"') == len(CATEGORIES) - 1


def test_card_escapes_html():
    html = card("<b>x</b>", "spam", 0.5)
    assert "<b>x</b>" not in html and "&lt;b&gt;" in html
