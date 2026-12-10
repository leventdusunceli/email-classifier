import os

import pytest

from classifiers import CLASSIFIERS
from common import CATEGORIES


@pytest.mark.skipif(not os.path.exists("models/bert"), reason="train first: baseline.py and bert.py")
@pytest.mark.parametrize("name", CLASSIFIERS)
def test_every_classifier_returns_a_category_and_a_confidence(name):
    label, confidence = CLASSIFIERS[name]("Ich möchte meinen Vertrag zum Jahresende kündigen.")
    assert label in CATEGORIES and 0 < confidence <= 1
