import math

import pytest

from feedback import doc_vector, expand_query, pseudo_feedback, rocchio, vector_search


def test_doc_vector_is_unit_length(idx):
    v = doc_vector(idx, 1)
    assert math.sqrt(sum(w * w for w in v.values())) == pytest.approx(1)
    assert set(v) == {"cat", "fish"}


### Rocchio (IIR eq. 9.3): q' = a q + b mean(rel) - c mean(nonrel), negatives -> 0
def test_rocchio_moves_toward_relevant_and_drops_negatives():
    q = rocchio({"a": 1.0}, [{"a": 0.0, "b": 1.0}], [{"c": 1.0}], alpha=1, beta=0.75, gamma=0.15)
    assert q == pytest.approx({"a": 1.0, "b": 0.75})


def test_rocchio_averages_relevant_docs():
    q = rocchio({}, [{"x": 1.0}, {"x": 0.0, "y": 1.0}], [], beta=1)
    assert q == pytest.approx({"x": 0.5, "y": 0.5})


def test_expand_query_keeps_original_terms(idx):
    q = expand_query(idx, ["dog"], relevant=[0], n_terms=1)
    assert "dog" in q


def test_vector_search_ranks_by_dot_product(idx):
    assert vector_search(idx, {"fish": 1.0})[0][0] == 1


### Pseudo relevance feedback (IIR 9.1.6): assume the top k are relevant
def test_pseudo_feedback_finds_related_doc(idx):
    # "dog" is only in doc 0; doc 0 also has "cat", so feedback pulls in doc 1
    ranking = pseudo_feedback(idx, ["dog"], k=1)
    assert ranking[0] == 0
    assert 1 in ranking


def test_pseudo_feedback_no_hits(idx):
    assert pseudo_feedback(idx, ["unicorn"]) == []
