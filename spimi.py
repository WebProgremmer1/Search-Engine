"""Single-pass in-memory indexing, SPIMI (IIR 4.3, Figure 4.4).

The token stream is indexed into an in-memory dictionary until "memory is
full" (here: max_postings positions). The block is then written to disk with
its terms sorted, and a fresh dictionary is started. At the end, all blocks
are merged in one pass, like a multiway merge sort (IIR Figure 4.3).
"""
import heapq
import json
from pathlib import Path


def _write_block(dictionary, path):
    with open(path, "w", encoding="utf-8") as file:
        for term in sorted(dictionary):  # sorted terms make the merge a simple scan
            file.write(json.dumps([term, dictionary[term]]) + "\n")


def spimi_index(docs, block_dir, max_postings=100_000):
    """docs: {docID: [tokens]}. Returns the list of block files written."""
    block_dir = Path(block_dir)
    block_dir.mkdir(parents=True, exist_ok=True)
    blocks, dictionary, used = [], {}, 0

    def flush():
        nonlocal dictionary, used
        path = block_dir / f"block{len(blocks):04d}.jsonl"
        _write_block(dictionary, path)
        blocks.append(path)
        dictionary, used = {}, 0

    for docID in sorted(docs):
        for position, term in enumerate(docs[docID]):
            # SPIMI-INVERT: add directly to the term's postings list, no termID sort
            dictionary.setdefault(term, {}).setdefault(docID, []).append(position)
            used += 1
            if used >= max_postings:
                flush()
    if dictionary or not blocks:
        flush()
    return blocks


def _read_block(path):
    with open(path, encoding="utf-8") as file:
        for line in file:
            term, postings = json.loads(line)
            yield term, {int(d): ps for d, ps in postings.items()}


def merge_blocks(paths):
    """Multiway merge of sorted blocks into word -> {docID: [positions]}."""
    merged = {}
    streams = [_read_block(p) for p in paths]
    for term, postings in heapq.merge(*streams, key=lambda item: item[0]):
        target = merged.setdefault(term, {})
        for docID, positions in postings.items():
            target.setdefault(docID, []).extend(positions)
    # a document split across two blocks: keep its postings and positions sorted
    return {t: {d: sorted(p[d]) for d in sorted(p)} for t, p in merged.items()}
