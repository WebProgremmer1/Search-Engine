from indexer import build_index_from_texts
from spimi import merge_blocks, spimi_index

TEXTS = {
    "a.txt": "new home sales top forecasts",
    "b.txt": "home sales rise in july",
    "c.txt": "increase in home sales in july",
    "d.txt": "july new home sales rise",
}


def test_spimi_writes_several_blocks(tmp_path):
    docs = {i: text.split() for i, text in enumerate(TEXTS.values())}
    blocks = spimi_index(docs, tmp_path, max_postings=5)
    assert len(blocks) >= 2
    assert all(p.exists() for p in blocks)


def test_merged_blocks_equal_in_memory_index(tmp_path):
    docs = {i: text.split() for i, text in enumerate(TEXTS.values())}
    merged = merge_blocks(spimi_index(docs, tmp_path, max_postings=3))
    assert merged == build_index_from_texts(TEXTS).positions


def test_single_block_when_memory_is_large(tmp_path):
    docs = {0: ["a", "b"]}
    assert len(spimi_index(docs, tmp_path, max_postings=1000)) == 1
