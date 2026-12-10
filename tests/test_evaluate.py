import pandas as pd

from evaluate import interval, leakage, table


def test_report_helpers():
    assert table(pd.DataFrame({"a": [1]}, index=["x"])) == "|  | a |\n| --- | --- |\n| x | 1 |"
    assert interval([True] * 5) == "1.000 to 1.000"
    train = pd.DataFrame({"text": ["please cancel my policy", "the app does not open"]})
    test = pd.DataFrame({"text": ["please cancel my policy", "wo ist meine Erstattung"]})
    assert leakage(train, test) == 0.5
