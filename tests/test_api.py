import pytest

import api


def hits(result):
    return [s["text"] for r in result["results"] for s in r["segments"] if s["hit"]]


### search
def test_search_returns_ranked_results_with_highlights():
    r = api.search("python")
    assert [x["doc"] for x in r["results"]] == ["doc0.txt", "doc1.txt"]
    assert "Python" in hits(r)
    assert r["error"] is None and r["count"] == 2


def test_pipeline_shows_each_step():
    steps = api.search("The Libraries")["pipeline"]
    assert steps[0] == {"raw": "the", "stop": True, "stem": None, "df": None}
    assert steps[1]["stem"] == "librari" and steps[1]["df"] == 3


def test_html_in_query_is_plain_text():
    r = api.search("<script>alert(1)</script> python")
    assert all("<" not in s["text"] or not s["hit"] for x in r["results"] for s in x["segments"])
    assert r["pipeline"][0]["raw"] == "script"


def test_boolean_query_has_tree_and_filters():
    r = api.search("python -machine")
    assert [x["doc"] for x in r["results"]] == ["doc0.txt"]
    assert r["tree"][0] == "and"


def test_bad_boolean_query_reports_error():
    r = api.search("python AND")
    assert r["error"] and r["results"] == []


def test_did_you_mean():
    assert api.search("pythn")["did_you_mean"] == "python"


def test_feedback_returns_expanded_terms():
    r = api.search("learning", feedback=True)
    assert r["expanded"] and r["expanded"][0]["term"] == "learn"


def test_empty_query():
    r = api.search("")
    assert r["results"] == [] and r["error"] is None


@pytest.mark.parametrize("rank", ["count", "tfidf", "bim", "bm25", "cosine", "lm_jm", "lm_dir"])
def test_every_ranking(rank):
    assert api.search("python", rank=rank)["results"]


def test_bad_rank_raises_value_error():
    with pytest.raises(ValueError):
        api.search("python", rank="magic")


def test_compare_lists_every_method():
    c = api.compare("python data")
    assert set(c) == {"count", "tfidf", "bim", "bm25", "cosine", "lm_jm", "lm_dir"}
    assert c["bm25"][0]["doc"] == "doc1.txt"


### index explorer
def test_term_postings_and_codes():
    t = api.term("Python")
    assert t["stem"] == "python" and t["df"] == 2
    assert t["postings"][0] == {"doc": "doc0.txt", "positions": [0, 7]}
    assert t["vb_bytes"] < t["raw_bytes"]
    assert set(t["gamma"][0]) <= {"0", "1"}


def test_term_unknown():
    assert api.term("zebra")["df"] == 0


def test_wildcard_and_spell():
    assert any(m["term"] == "learn" for m in api.wildcard("lea*")["matches"])
    s = api.spell("pyton")
    assert s["suggestions"][0] == "python" and s["soundex"] == "P350"


### classify, cluster, web
def test_classify():
    c = api.classify("the goalkeeper saved a penalty")
    assert {p["model"]: p["label"] for p in c["predictions"]}["Naive Bayes"] == "sport"
    assert set(c["nb_scores"]) == {"food", "sport", "tech"}
    assert set(c["features"]) == {"food", "sport", "tech"}


def test_cluster():
    c = api.cluster(3)
    assert {row["method"] for row in c["rows"]} >= {"k-means", "HAC average link"}
    assert len(c["assignments"]) == 30


def test_cluster_bad_k():
    with pytest.raises(ValueError):
        api.cluster(99)


def test_web_graph():
    w = api.web()
    assert len(w["nodes"]) == 5
    assert "private.html" in w["blocked"]
    assert abs(sum(n["pagerank"] for n in w["nodes"]) - 1) < 1e-6
    assert w["duplicates"][0]["a"] == "ir-copy.html"


### evaluation (skipped if Cranfield is not downloaded)
needs_cranfield = pytest.mark.skipif(not api.cranfield_available(), reason="Cranfield not downloaded")


def test_evaluation_unavailable_is_reported(monkeypatch):
    monkeypatch.setattr(api, "cranfield_available", lambda: False)
    assert api.evaluation() == {"available": False, "path": str(api.cranfield.DEFAULT_DIR)}


@needs_cranfield
def test_query_detail():
    d = api.query_detail(1, "bm25")
    assert d["query"].startswith("what similarity laws")
    assert len(d["curve"]) == 11 and len(d["top"]) == 10
    assert d["relevant_total"] > 0


def test_pipeline_marks_excluded_words():
    steps = api.search("python -machine")["pipeline"]
    assert [s.get("excluded", False) for s in steps] == [False, True]
