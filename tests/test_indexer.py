from indexer import save_index, load_index


def test_build_index_maps_words_to_docs(idx):
    assert idx.documents == {0: "a.txt", 1: "b.txt", 2: "c.txt"}
    assert idx.index["cat"] == [0, 1]
    assert idx.term_counts["cat"] == {0: 1, 1: 2}


def test_save_then_load_gives_same_index(idx, docs_folder, tmp_path):
    # JSON turns int keys (docIDs) into strings. If load_index forgot to
    # convert them back, term_counts["cat"][1] would raise KeyError.
    cache = tmp_path / "index.json"
    save_index(idx, cache)
    loaded = load_index(cache, docs_folder)

    assert loaded.index == idx.index
    assert loaded.documents == idx.documents
    assert loaded.term_counts == idx.term_counts
    assert loaded.doc_lengths == idx.doc_lengths
    assert loaded.avg_doc_length == idx.avg_doc_length


def test_load_missing_cache_returns_none(tmp_path):
    assert load_index(tmp_path / "missing.json", tmp_path) is None


def test_load_old_format_returns_none(tmp_path):
    # an index.json saved before term counts existed
    cache = tmp_path / "index.json"
    cache.write_text('{"index": {}, "documents": {}}', encoding="utf-8")
    assert load_index(cache, tmp_path) is None
