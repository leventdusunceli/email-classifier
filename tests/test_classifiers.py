import os

import pytest

from classifiers.registry import CLASSIFIERS
from common import CATEGORIES


@pytest.mark.skipif(not os.path.exists("models/bert"), reason="train first: classifiers.baseline and classifiers.bert")
@pytest.mark.parametrize("name", CLASSIFIERS)
def test_every_classifier_returns_a_category_and_a_confidence(name):
    label, confidence = CLASSIFIERS[name]("Ich möchte meinen Vertrag zum Jahresende kündigen.")
    assert label in CATEGORIES and 0 < confidence <= 1
