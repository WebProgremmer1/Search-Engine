import math

import pytest

from indexer import build_index_from_texts
from ranking import SCORERS, bm25_score, champion_lists, count_score, rank, tfidf_score, top_k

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


### Vector space model, cosine with lnc.ltc (IIR 6.3, 6.4.3)
def test_cosine_scores_between_0_and_1(idx):
    for docID, score in rank(idx, ["cat", "fish"], "cosine"):
        assert 0 < score <= 1 + 1e-9


def test_cosine_doc_equal_to_query_wins():
    idx = build_index_from_texts({"a": "red apple", "b": "red red car", "c": "green apple tree"})
    assert rank(idx, ["green", "apple", "tree"], "cosine")[0][0] == 2


def test_cosine_hand_computed(idx):
    # query "fish" -> only doc 1. Doc 1 lnc: cat 1+ln2, fish 1 -> norm sqrt((1+ln2)^2 + 1)
    # query ltc: fish -> normalised to 1. score = 1 / norm
    expected = 1 / math.sqrt((1 + math.log(2)) ** 2 + 1)
    assert rank(idx, ["fish"], "cosine") == [(1, pytest.approx(expected))]


### Binary independence model (IIR 11.3): RSV = sum of log((N - df + .5) / (df + .5))
def test_bim_rsv(idx):
    assert rank(idx, ["fish"], "bim") == [(1, pytest.approx(math.log(2.5 / 1.5)))]


### Query likelihood language models (IIR 12.2)
def test_lm_scores_are_log_probabilities(idx):
    for method in ("lm_jm", "lm_dir"):
        for _, score in rank(idx, ["cat", "fish"], method):
            assert score < 0


def test_lm_jm_hand_computed(idx):
    # P(fish|d1) = .5 * 1/3 + .5 * 1/6 = 0.25 ; collection has 6 tokens
    assert rank(idx, ["fish"], "lm_jm") == [(1, pytest.approx(math.log(0.25)))]


def test_lm_doc_with_more_query_terms_wins(idx):
    for method in ("lm_jm", "lm_dir"):
        assert rank(idx, ["cat", "fish"], method)[0][0] == 1


### Top-K with a heap (IIR 7.1)
def test_top_k_equals_sorted_slice(idx):
    for method in SCORERS:
        full = rank(idx, ["cat", "dog", "fish", "bird"], method)
        assert rank(idx, ["cat", "dog", "fish", "bird"], method, k=2) == full[:2]


def test_top_k_function():
    assert top_k({1: 0.5, 2: 0.9, 3: 0.5}, 2) == [(2, 0.9), (1, 0.5)]


### Champion lists (IIR 7.1.3): only the r best docs per term are candidates
def test_champion_lists_keep_highest_tf(idx):
    assert champion_lists(idx, 1)["cat"] == [1]


def test_champion_ranking_is_subset(idx):
    full = {d for d, _ in rank(idx, ["cat"], "bm25")}
    fast = {d for d, _ in rank(idx, ["cat"], "bm25", champions=1)}
    assert fast == {1} and fast <= full


### Edge cases
@pytest.mark.parametrize("method", list(SCORERS))
def test_empty_query_gives_nothing(idx, method):
    assert rank(idx, [], method) == []


@pytest.mark.parametrize("method", list(SCORERS))
def test_scores_finite_with_empty_doc(method):
    idx = build_index_from_texts({"a": "", "b": "cat", "c": "cat dog"})
    for _, score in rank(idx, ["cat", "unknown"], method):
        assert math.isfinite(score)
