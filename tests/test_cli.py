import pytest

import cli


@pytest.fixture
def corpus(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("Python is a programming language.\nCats like fish.")
    (docs / "b.txt").write_text("The cat sat on the mat.")
    (docs / "c.txt").write_text("Running programs in Python.")
    return ["--docs-dir", str(docs), "--cache", str(tmp_path / "index.json")]


def run(capsys, *args):
    cli.main(list(args))
    return capsys.readouterr().out


def test_search_ranks_and_previews(capsys, corpus):
    out = run(capsys, "search", "python", *corpus)
    assert "a.txt" in out and "c.txt" in out and "b.txt" not in out
    assert "Python is a programming language." in out


def test_search_uses_stemming(capsys, corpus):
    assert "c.txt" in run(capsys, "search", "run", *corpus)


@pytest.mark.parametrize("method", ["count", "tfidf", "bim", "bm25", "cosine", "lm_jm", "lm_dir"])
def test_every_ranking_method(capsys, corpus, method):
    assert "a.txt" in run(capsys, "search", "python", "--rank", method, *corpus)


def test_boolean_query(capsys, corpus):
    out = run(capsys, "search", "python -language", *corpus)
    assert "c.txt" in out and "a.txt" not in out


def test_bad_boolean_query_message(capsys, corpus):
    assert "Query error" in run(capsys, "search", "python AND", *corpus)


def test_did_you_mean(capsys, corpus):
    out = run(capsys, "search", "pythn", *corpus)
    assert "No matches" in out and "Did you mean" in out and "python" in out


def test_only_stop_words(capsys, corpus):
    assert "No matches" in run(capsys, "search", "the", *corpus)


def test_feedback_flag(capsys, corpus):
    assert "a.txt" in run(capsys, "search", "fish", "--feedback", *corpus)


def test_wildcard(capsys, corpus):
    out = run(capsys, "wildcard", "prog*", *corpus)
    assert "program" in out


def test_stats(capsys, corpus):
    out = run(capsys, "stats", *corpus)
    assert "Heaps" in out and "Zipf" in out


def test_compressed_index_is_used(capsys, corpus, tmp_path):
    run(capsys, "index", "--compressed", *corpus)
    assert (tmp_path / "index.bin").exists()
    assert "a.txt" in run(capsys, "search", "python", *corpus)


def test_classify_and_cluster(capsys):
    assert "Naive Bayes" in run(capsys, "classify", "the goalkeeper saved a penalty")
    assert "purity" in run(capsys, "cluster").lower()


def test_web(capsys):
    out = run(capsys, "web")
    assert "PageRank" in out and "ir-copy.html" in out


def test_spell(capsys, corpus):
    assert "python" in run(capsys, "spell", "pyton", *corpus)


def test_lsi_word_in_every_document(capsys, corpus):
    # "python" is in 2 of 3 docs; LSI must still return results (tf weighting)
    assert "a.txt" in run(capsys, "lsi", "python", *corpus)


def test_lsi_no_match_message(capsys, corpus):
    assert "No matches" in run(capsys, "lsi", "unicorn", *corpus)


def test_cluster_bad_k_message(capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["cluster", "--k", "40"])
    assert "between 1 and" in str(error.value)
