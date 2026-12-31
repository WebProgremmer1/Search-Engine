"""Loader for the Cranfield collection (1400 aeronautics abstracts, 225 queries).

Files (Glasgow distribution, cran.tar.gz): cran.all.1400, cran.qry, cranqrel.
Records start with ".I <id>" and fields with ".T" (title), ".A" (authors),
".B" (bibliography) and ".W" (text).
"""
from pathlib import Path

DEFAULT_DIR = Path(__file__).parent / "data" / "cranfield"


def _records(path):
    """Yield (id, {field: text}) for each .I record."""
    record_id, fields, current = None, {}, None
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(".I"):
            if record_id is not None:
                yield record_id, fields
            record_id, fields, current = int(line.split()[1]), {}, None
        elif line[:2] in (".T", ".A", ".B", ".W") and line.strip() == line[:2]:
            current = line[1]
            fields[current] = []
        elif current:
            fields[current].append(line.strip())
    if record_id is not None:
        yield record_id, fields


def _text(fields, *names):
    return " ".join(" ".join(fields.get(n, [])) for n in names if fields.get(n)).strip()


def _doc_text(fields):
    """Title + text; most .W fields already begin with the title, so don't repeat it."""
    title, text = _text(fields, "T"), _text(fields, "W")
    return text if text.startswith(title) else f"{title} {text}".strip()


def load(directory=DEFAULT_DIR):
    """Returns (docs {id: text}, queries {1..n: text}, qrels {query: {doc: grade}}).

    Query ids in cran.qry are not consecutive, but cranqrel numbers them 1..225
    in file order, so queries are renumbered. Relevance codes 1 (best) to 4 become
    grades 4..1 (grade = 5 - code); code -1 ("no relevance") is dropped.
    """
    directory = Path(directory)
    docs = {i: _doc_text(f) for i, f in _records(directory / "cran.all.1400")}
    queries = {n: _text(f, "W")
               for n, (_, f) in enumerate(_records(directory / "cran.qry"), start=1)}

    qrels = {}
    for line in (directory / "cranqrel").read_text().splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        q, d, code = int(parts[0]), int(parts[1]), int(parts[2])
        if 1 <= code <= 4:
            qrels.setdefault(q, {})[d] = 5 - code
    return docs, queries, qrels


def build(directory=DEFAULT_DIR, stem=True, stop=True):
    """Index Cranfield; document names are the Cranfield docids as strings."""
    from indexer import build_index_from_texts

    docs, queries, qrels = load(directory)
    idx = build_index_from_texts({str(d): t for d, t in docs.items()}, stem, stop)
    return idx, queries, qrels
