from common import load_split


def test_split_is_stratified_and_disjoint():
    train, test = load_split()
    assert len(train) == 980 and len(test) == 420
    assert set(train.id).isdisjoint(test.id)
    assert train.label.nunique() == test.label.nunique() == 9
