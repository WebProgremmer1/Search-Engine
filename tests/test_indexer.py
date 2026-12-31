from indexer import build_index_from_texts, save_index, load_index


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
    assert loaded.positions == idx.positions
    assert loaded.doc_lengths == idx.doc_lengths
    assert loaded.avg_doc_length == idx.avg_doc_length


def test_load_missing_cache_returns_none(tmp_path):
    assert load_index(tmp_path / "missing.json", tmp_path) is None


def test_load_old_format_returns_none(tmp_path):
    # an index.json saved before positions existed
    cache = tmp_path / "index.json"
    cache.write_text('{"index": {}, "documents": {}, "term_counts": {}}', encoding="utf-8")
    assert load_index(cache, tmp_path) is None


### Positional index (IIR 2.4.2): word -> {docID: [positions]}
def test_positions_recorded(idx):
    assert idx.positions["cat"] == {0: [0], 1: [0, 1]}
    assert idx.positions["fish"] == {1: [2]}


def test_counts_are_number_of_positions(idx):
    for word, postings in idx.positions.items():
        for docID, positions in postings.items():
            assert idx.term_counts[word][docID] == len(positions)


def test_build_from_texts_with_stemming_and_stop_words():
    idx = build_index_from_texts({"x.txt": "The cats are running"}, stem=True, stop=True)
    assert set(idx.positions) == {"cat", "run"}
    # the query goes through the same pipeline as the documents
    assert idx.analyze("Running CATS") == ["run", "cat"]


def test_save_load_keeps_analyzer_settings(tmp_path):
    idx = build_index_from_texts({"x.txt": "cats running"}, stem=True, stop=True)
    save_index(idx, tmp_path / "i.json")
    loaded = load_index(tmp_path / "i.json", tmp_path)
    assert loaded.stem and loaded.stop
    assert loaded.positions == idx.positions
