"""Positional inverted index (IIR chapters 1 and 2.4).

The core structure is   positions: word -> {docID: [p1, p2, ...]}
Everything else is derived from it:
    index[word]        sorted docIDs (the classic postings list, chapter 1)
    term_counts[word]  {docID: tf}  where tf = len(positions)
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

from tokenizer import analyze


@dataclass
class SearchIndex:
    docs_folder: Path
    positions: dict = field(default_factory=dict)    # word -> {docID: [positions]}
    documents: dict = field(default_factory=dict)    # docID -> filename / title
    stem: bool = False                               # analyzer settings, saved with the
    stop: bool = False                               # index so queries match documents

    # derived by compute_stats()
    index: dict = field(default_factory=dict)        # word -> [docIDs]
    term_counts: dict = field(default_factory=dict)  # word -> {docID: count}
    doc_lengths: dict = field(default_factory=dict)  # docID -> number of tokens
    total_docs: int = 0                              # N
    avg_doc_length: float = 0.0

    def analyze(self, text):
        return analyze(text, stem=self.stem, stop=self.stop)

    def df(self, word):
        return len(self.positions.get(word, {}))


def add_document(idx, words, docID):
    for position, word in enumerate(words):
        idx.positions.setdefault(word, {}).setdefault(docID, []).append(position)


def compute_stats(idx):
    idx.index = {w: sorted(p) for w, p in idx.positions.items()}
    idx.term_counts = {w: {d: len(ps) for d, ps in p.items()}
                       for w, p in idx.positions.items()}

    idx.doc_lengths = {docID: 0 for docID in idx.documents}
    for counts in idx.term_counts.values():
        for docID, count in counts.items():
            idx.doc_lengths[docID] += count

    idx.total_docs = len(idx.documents)
    idx.avg_doc_length = (
        sum(idx.doc_lengths.values()) / idx.total_docs if idx.total_docs else 0
    )
    # cached ranking data (e.g. document vector norms) depends on the stats
    idx.__dict__.pop("_cache", None)


def build_index_from_texts(texts, stem=False, stop=False, docs_folder="."):
    """texts: {name: text}. docIDs follow the order of the dict."""
    idx = SearchIndex(docs_folder=Path(docs_folder), stem=stem, stop=stop)
    for docID, (name, text) in enumerate(texts.items()):
        idx.documents[docID] = name
        add_document(idx, idx.analyze(text), docID)
    compute_stats(idx)
    return idx


def build_index(docs_folder, stem=False, stop=False):
    docs_folder = Path(docs_folder)
    texts = {p.name: p.read_text(encoding="utf-8")
             for p in sorted(docs_folder.glob("*.txt"))}
    return build_index_from_texts(texts, stem, stop, docs_folder)


def save_index(idx, cache_path):
    with open(cache_path, "w", encoding="utf-8") as file:
        json.dump({"positions": idx.positions,
                   "documents": idx.documents,
                   "stem": idx.stem,
                   "stop": idx.stop}, file)


def load_index(cache_path, docs_folder):
    """Returns None if there is no usable cache, so the caller can rebuild."""
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return None

    with open(cache_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if "positions" not in data:  # older format without positions
        return None

    # JSON turns int keys into strings, so convert them back
    idx = SearchIndex(
        docs_folder=Path(docs_folder),
        positions={w: {int(d): ps for d, ps in p.items()}
                   for w, p in data["positions"].items()},
        documents={int(d): name for d, name in data["documents"].items()},
        stem=data.get("stem", False),
        stop=data.get("stop", False),
    )
    compute_stats(idx)
    return idx
