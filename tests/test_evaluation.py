import pytest

import cranfield
from evaluation import (
    average_precision, evaluate, f_measure, interpolated_11pt, kappa, mean_ap,
    ndcg_at_k, precision, precision_at_k, r_precision, recall,
)
from indexer import build_index_from_texts


### Set-based measures (IIR 8.3)
def test_precision_recall_f():
    assert precision([1, 2, 3, 4], {2, 4, 9}) == 0.5
    assert recall([1, 2, 3, 4], {2, 4, 9}) == pytest.approx(2 / 3)
    assert f_measure(0.5, 2 / 3) == pytest.approx(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))
    assert f_measure(0, 0) == 0
    assert precision([], {1}) == 0 and recall([1], set()) == 0


### Ranked measures (IIR 8.4)
def test_precision_at_k():
    assert precision_at_k([1, 9, 2, 8], {1, 2}, 2) == 0.5
    assert precision_at_k([1], {1}, 10) == 0.1    # P@10 divides by 10


def test_r_precision():
    assert r_precision([1, 9, 2, 8], {1, 2}) == 0.5


def test_average_precision():
    # ranking R N R with 2 relevant docs: (1/1 + 2/3) / 2
    assert average_precision([1, 5, 2], {1, 2}) == pytest.approx((1 + 2 / 3) / 2)
    # a relevant doc never retrieved counts as precision 0
    assert average_precision([1], {1, 2}) == pytest.approx(0.5)
    assert average_precision([3], set()) == 0


def test_mean_ap():
    assert mean_ap([([1], {1}), ([2], {1})]) == pytest.approx(0.5)


def test_ndcg_ideal_is_one_and_worse_is_lower():
    grades = {1: 3, 2: 2, 3: 1}
    assert ndcg_at_k([1, 2, 3], grades, 3) == pytest.approx(1)
    assert ndcg_at_k([3, 2, 1], grades, 3) < 1
    assert ndcg_at_k([7, 8], grades, 2) == 0


def test_interpolated_11pt():
    points = interpolated_11pt([1, 9, 2], {1, 2})
    assert len(points) == 11
    assert points[0] == 1.0          # at recall 0 the best precision is 1/1
    assert points[10] == pytest.approx(2 / 3)
    assert points == sorted(points, reverse=True)


### Judge agreement (IIR Table 8.2)
def test_kappa_book_example():
    # rows: judge 1 yes/no, columns: judge 2 yes/no
    assert kappa([[300, 20], [10, 70]]) == pytest.approx(0.776, abs=1e-3)


### Cranfield file format (Glasgow distribution)
CRAN_DOCS = """.I 1
.T
experimental investigation of the aerodynamics of a wing
.A
brenckman,m.
.B
j. ae. scs. 25, 1958, 324.
.W
experimental investigation of the aerodynamics of a
wing in a slipstream .
.I 2
.T
simple shear flow past a flat plate
.A
ting-yili
.B
department of aeronautical engineering
.W
simple shear flow past a flat plate in an incompressible fluid .
"""
CRAN_QUERIES = """.I 001
.W
what is the aerodynamics of a wing in a slipstream .
.I 004
.W
shear flow over a plate .
"""
CRAN_QRELS = "1 1 2\n1 2 -1\n2 2 1\n"


@pytest.fixture
def cran_dir(tmp_path):
    (tmp_path / "cran.all.1400").write_text(CRAN_DOCS)
    (tmp_path / "cran.qry").write_text(CRAN_QUERIES)
    (tmp_path / "cranqrel").write_text(CRAN_QRELS)
    return tmp_path


def test_cranfield_load(cran_dir):
    docs, queries, qrels = cranfield.load(cran_dir)
    assert set(docs) == {1, 2}
    assert docs[1].startswith("experimental investigation")   # title + text
    assert "slipstream" in docs[1]
    assert queries == {1: "what is the aerodynamics of a wing in a slipstream .",
                       2: "shear flow over a plate ."}      # renumbered 1..n like the qrels
    assert qrels == {1: {1: 3}, 2: {2: 4}}                 # grade = 5 - code, -1 dropped


def test_evaluate_runs_on_cranfield_format(cran_dir):
    docs, queries, qrels = cranfield.load(cran_dir)
    idx = build_index_from_texts({str(d): t for d, t in docs.items()}, stem=True, stop=True)
    result = evaluate(idx, queries, qrels, "bm25", doc_key=int)
    assert result["MAP"] == pytest.approx(1.0)
    assert set(result) == {"P@10", "R-prec", "MAP", "nDCG@10", "queries"}


def test_cranfield_title_not_duplicated(cran_dir):
    # the .W text of doc 1 already starts with its title
    docs, _, _ = cranfield.load(cran_dir)
    assert docs[1].count("slipstream") == 1
    assert docs[2].count("simple shear flow") == 1
