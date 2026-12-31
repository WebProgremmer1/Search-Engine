import math

import pytest

from classify import (
    KNNClassifier, NaiveBayes, RocchioClassifier, leave_one_out, load_labeled,
    mutual_information, mutual_information_counts, select_features,
)

# IIR Table 13.1
TRAIN = [
    ("chinese beijing chinese", "china"),
    ("chinese chinese shanghai", "china"),
    ("chinese macao", "china"),
    ("tokyo japan chinese", "not"),
]
TEST = "chinese chinese chinese tokyo japan".split()


@pytest.fixture
def china():
    docs = [text.split() for text, _ in TRAIN]
    labels = [label for _, label in TRAIN]
    return docs, labels


### Multinomial Naive Bayes (IIR 13.2, Example 13.1)
def test_naive_bayes_book_example(china):
    nb = NaiveBayes().fit(*china)
    assert nb.predict(TEST) == "china"
    scores = nb.log_scores(TEST)
    assert math.exp(scores["china"]) == pytest.approx(3 / 4 * (3 / 7) ** 3 * (1 / 14) ** 2)
    assert math.exp(scores["not"]) == pytest.approx(1 / 4 * (2 / 9) ** 3 * (2 / 9) ** 2)


def test_naive_bayes_unknown_words_ignored(china):
    nb = NaiveBayes().fit(*china)
    assert nb.predict(["zebra", "chinese"]) == "china"


### Feature selection with mutual information (IIR 13.5.1)
def test_mutual_information_book_example():
    # export / poultry, IIR Example 13.3
    assert mutual_information_counts(49, 27652, 141, 774106) == pytest.approx(0.0001105, abs=1e-6)


def test_select_features_picks_class_terms(china):
    docs, labels = china
    assert mutual_information(docs, labels, "japan", "china") > mutual_information(docs, labels, "chinese", "china")
    assert set(select_features(docs, labels, "china", 2)) == {"japan", "tokyo"}


### Vector space classifiers (IIR 14.2, 14.3)
def test_rocchio_and_knn_on_book_example(china):
    for clf in (RocchioClassifier(), KNNClassifier(k=1)):
        clf.fit(*china)
        assert clf.predict("tokyo japan".split()) == "not"
        assert clf.predict("beijing chinese".split()) == "china"


@pytest.mark.parametrize("make", [NaiveBayes, RocchioClassifier, lambda: KNNClassifier(k=3)])
def test_classifiers_accurate_on_labeled_corpus(make):
    docs, labels = load_labeled()
    assert len(set(labels)) == 3
    assert leave_one_out(make, docs, labels) >= 0.8


def test_rocchio_uses_nearest_centroid_by_distance():
    # IIR Figure 14.4 picks the centroid at the smallest Euclidean distance.
    # q = (.5,.5,.5,.5): dot product prefers A (.5 vs .4), distance prefers B (.52 vs 1.0)
    clf = RocchioClassifier()
    clf.idf = {"e1": 1.0, "e2": 1.0, "e3": 1.0, "e4": 1.0}
    clf.classes = ["A", "B"]
    clf.centroids = {"A": {"e1": 1.0}, "B": {"e2": 0.4, "e3": 0.4}}
    assert clf.predict(["e1", "e2", "e3", "e4"]) == "B"
