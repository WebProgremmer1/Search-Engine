import math

import pytest

from ranking import bm25_score, tfidf_score, count_score, rank

# Tiny corpus (see conftest.py):
#   0 a.txt  "cat dog"        length 2
#   1 b.txt  "cat cat fish"   length 3
#   2 c.txt  "bird"           length 1
#   N = 3, average length = 2
#
# Scores are decimals, so we compare with pytest.approx
# (floats are rarely exactly equal, e.g. 0.1 + 0.2 != 0.3).


def test_corpus_stats(idx):
    assert idx.total_docs == 3
    assert idx.doc_lengths == {0: 2, 1: 3, 2: 1}
    assert idx.avg_doc_length == 2


### COUNT
def test_count_score_is_raw_count(idx):
    assert count_score(idx, "cat", 1, 2) == 2


### TF-IDF   tf = 1 + ln(count),  idf = ln(N / df)
def test_tfidf_rare_word(idx):
    # "fish": count 1 in doc 1, in 1 of 3 docs
    # tf = 1 + ln(1) = 1,  idf = ln(3/1) = 1.0986
    assert tfidf_score(idx, "fish", 1, 1) == pytest.approx(1.0986, abs=1e-4)


def test_tfidf_repeated_word(idx):
    # "cat": count 2 in doc 1, in 2 of 3 docs
    # tf = 1 + ln(2) = 1.6931,  idf = ln(3/2) = 0.4055
    # 1.6931 * 0.4055 = 0.6865
    assert tfidf_score(idx, "cat", 1, 2) == pytest.approx(0.6865, abs=1e-4)


### BM25   k1 = 1.5, b = 0.75
#   idf     = ln(1 + (N - df + 0.5) / (df + 0.5))
#   tf_part = count * (k1 + 1) / (count + k1 * (1 - b + b * length / avg_length))

def test_bm25_average_length_single_occurrence(idx):
    # "cat" in doc 0: count 1, length 2 = exactly average
    # idf     = ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = ln(1.6) = 0.4700
    # tf_part = 1 * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 1)) = 2.5 / 2.5 = 1
    # -> for an average-length doc with the word once, BM25 equals the idf
    assert bm25_score(idx, "cat", 0, 1) == pytest.approx(math.log(1.6))
    assert bm25_score(idx, "cat", 0, 1) == pytest.approx(0.4700, abs=1e-4)


def test_bm25_longer_doc_repeated_word(idx):
    # "cat" in doc 1: count 2, length 3 (1.5x average)
    # idf     = ln(1.6) = 0.4700
    # tf_part = 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 1.5))
    #         = 5 / (2 + 1.5 * 1.375) = 5 / 4.0625 = 1.2308
    # score   = 0.4700 * 1.2308 = 0.5785
    assert bm25_score(idx, "cat", 1, 2) == pytest.approx(0.5785, abs=1e-4)


def test_bm25_rare_word_beats_common_word(idx):
    # "fish" (in 1 doc) should matter more than "cat" (in 2 docs)
    assert bm25_score(idx, "fish", 1, 1) > bm25_score(idx, "cat", 1, 1)


### rank(): sums word scores per doc and sorts best first
def test_rank_bm25_order_and_scores(idx):
    # doc 1 gets cat (0.5785) + fish; doc 0 gets only cat (0.4700)
    results = rank(idx, ["cat", "fish"], "bm25")
    assert [docID for docID, score in results] == [1, 0]
    assert results[1][1] == pytest.approx(0.4700, abs=1e-4)


def test_rank_count_ties_broken_by_doc_id(idx):
    # "dog" once in doc 0, "bird" once in doc 2: same score, lower docID first
    assert rank(idx, ["bird", "dog"], "count") == [(0, 1), (2, 1)]


def test_rank_repeated_query_word_counted_once(idx):
    assert rank(idx, ["cat", "cat"], "count") == rank(idx, ["cat"], "count")


def test_rank_unknown_word_gives_no_results(idx):
    assert rank(idx, ["unicorn"], "bm25") == []
