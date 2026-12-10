import functools
import os

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline

from common import load_split

PATH = "models/logisticregression.joblib"


def fit():
    """Model tuning on training set only with 5 CV, save best performing model"""
    train, _ = load_split()
    pipeline = make_pipeline(
        TfidfVectorizer(
            ngram_range=(1, 2)
        ),  # this line turns mails into single words or word-pairs
        LogisticRegression(max_iter=1000),
    )  # logistic regression classifier
    grid = {
        "logisticregression__C": [0.1, 1, 10, 100, 1000],
        "logisticregression__class_weight": [None, "balanced"],
    }  # grid defines Log-reg settings to test for
    search = GridSearchCV(pipeline, grid, cv=5, scoring="f1_macro").fit(
        train.text, train.label
    )
    os.makedirs("models", exist_ok=True)
    joblib.dump(search.best_estimator_, PATH)
    return search


@functools.cache
def _model():
    return joblib.load(PATH)


def predict(text):
    """Shared classifier signature: text -> (label, confidence)."""
    p = _model().predict_proba([text])[0]
    return _model().classes_[p.argmax()], p.max()


if __name__ == "__main__":
    search = fit()
    print(search.best_params_, round(search.best_score_, 3))
