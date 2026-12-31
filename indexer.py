import json
from dataclasses import dataclass, field
from pathlib import Path

from tokenizer import tokenize


# Everything the search and ranking code needs, kept together in one object
# instead of global variables. Every other module receives it as `idx`.
@dataclass
class SearchIndex:
    docs_folder: Path
    index: dict = field(default_factory=dict)        # word -> [docIDs]
    documents: dict = field(default_factory=dict)    # docID -> filename
    term_counts: dict = field(default_factory=dict)  # word -> {docID: count}

    # Corpus statistics for TF-IDF and BM25, filled in by compute_stats()
    doc_lengths: dict = field(default_factory=dict)  # docID -> number of words
    total_docs: int = 0                              # N
    avg_doc_length: float = 0.0


# form as how many words and which indexes mentioned
def add_document(idx, words, docID):
    for word in words:
        if word not in idx.index:
            idx.index[word] = []

        if docID not in idx.index[word]:
            idx.index[word].append(docID)

        # how many times it appears in document
        count_for_word = idx.term_counts.setdefault(word, {})
        count_for_word[docID] = count_for_word.get(docID, 0) + 1


# doc_lengths: how many words each document has (sum of all its term counts).
# We compute it from term_counts, so index.json does not need a new field.
def compute_stats(idx):
    idx.doc_lengths = {docID: 0 for docID in idx.documents}
    for counts in idx.term_counts.values():
        for docID, count in counts.items():
            idx.doc_lengths[docID] += count

    idx.total_docs = len(idx.documents)
    idx.avg_doc_length = (
        sum(idx.doc_lengths.values()) / idx.total_docs if idx.total_docs else 0
    )


def build_index(docs_folder):
    idx = SearchIndex(docs_folder=Path(docs_folder))

    for docID, file_path in enumerate(sorted(idx.docs_folder.glob("*.txt"))):
        idx.documents[docID] = file_path.name  # match every id with name
        add_document(idx, tokenize(file_path.read_text(encoding="utf-8")), docID)

    compute_stats(idx)
    return idx


def save_index(idx, cache_path):
    with open(cache_path, "w", encoding="utf-8") as file:
        json.dump(
            {"index": idx.index,
             "documents": idx.documents,
             "term_counts": idx.term_counts},
            file,
            indent=4)


# Returns None if there is no usable cache, so the caller can rebuild.
def load_index(cache_path, docs_folder):
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return None

    with open(cache_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if "term_counts" not in data:  # old format without counts
        return None

    # JSON turns int keys into strings, so convert them back
    idx = SearchIndex(
        docs_folder=Path(docs_folder),
        index=data["index"],
        documents={int(docID): name for docID, name in data["documents"].items()},
        term_counts={
            word: {int(docID): count for docID, count in counts.items()}
            for word, counts in data["term_counts"].items()
        },
    )
    compute_stats(idx)
    return idx
