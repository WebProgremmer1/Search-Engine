"""JSON-ready functions behind the web page (server.py).

Every function returns plain dicts/lists so it can be tested without a server.
Indexes are built once per (corpus, stem) and kept in memory.
"""
import math
import re
import time
from functools import lru_cache

import boolean
import cranfield
from compression import gaps, gamma_encode, vb_encode
from feedback import expand_query, vector_search
from indexer import build_index, build_index_from_texts
from porter import stem as porter_stem
from ranking import SCORERS, rank as rank_docs, score_all, top_k
from tokenizer import STOP_WORDS, analyze, tokenize
from tolerant import KGramIndex, soundex, suggest
from cli import DOCS_FOLDER

CORPORA = ("docs", "cranfield")


def cranfield_available():
    return (cranfield.DEFAULT_DIR / "cran.all.1400").exists()


### Corpora and indexes (cached)
@lru_cache(maxsize=None)
def _texts(corpus):
    if corpus == "docs":
        return {p.name: p.read_text(encoding="utf-8") for p in sorted(DOCS_FOLDER.glob("*.txt"))}
    if corpus == "cranfield":
        if not cranfield_available():
            raise ValueError("Cranfield is not downloaded")
        return {str(d): t for d, t in cranfield.load()[0].items()}
    raise ValueError(f"unknown corpus {corpus!r}")


@lru_cache(maxsize=None)
def get_index(corpus="docs", stem=True):
    if corpus == "docs":
        return build_index(DOCS_FOLDER, stem=stem, stop=stem)
    return build_index_from_texts(_texts(corpus), stem=stem, stop=stem)


@lru_cache(maxsize=None)
def _kgram(corpus, stem):
    idx = get_index(corpus, stem)
    return KGramIndex(idx.positions, frequencies={w: idx.df(w) for w in idx.positions})


def _check_rank(rank):
    if rank not in SCORERS:
        raise ValueError(f"unknown ranking {rank!r}")


### Snippets as segments [{text, hit}] (never HTML)
def _segments(text, query_words, idx, width=28):
    query_words = set(query_words)
    pieces = re.split(r"([^\W_]+)", text)          # words at odd indexes
    words = [(i, pieces[i]) for i in range(1, len(pieces), 2)]
    hit_at = [i for i, w in words if set(idx.analyze(w)) & query_words]

    if len(words) > width:                           # window around the first hit
        first = next((n for n, (i, _) in enumerate(words) if hit_at and i == hit_at[0]), 0)
        start = max(0, first - width // 3)
        lo, hi = words[start][0], words[min(len(words) - 1, start + width)][0]
        pieces = pieces[lo:hi + 1]
        offset = lo
        prefix, suffix = ("… " if lo > 1 else ""), " …"
    else:
        offset, prefix, suffix = 0, "", ""

    hits = set(hit_at)
    segments = [{"text": prefix, "hit": False}] if prefix else []
    for n, piece in enumerate(pieces):
        if piece:
            segments.append({"text": piece.replace("\n", " "), "hit": (n + offset) in hits})
    if suffix:
        segments.append({"text": suffix, "hit": False})
    return segments


def _snippet(corpus, idx, name, query_words):
    text = _texts(corpus)[name]
    if corpus == "docs":   # the best line of a small document
        lines = [line for line in text.splitlines() if line.strip()] or [""]
        best = max(lines, key=lambda line: len(set(idx.analyze(line)) & set(query_words)))
        return _segments(best, query_words, idx)
    return _segments(text, query_words, idx)


def _title(corpus, name):
    if corpus == "cranfield":
        text = _texts(corpus)[name]
        return text[:70] + ("…" if len(text) > 70 else "")
    return name


### Search
def _negated(node, inside=False):
    """Raw words that appear under a NOT in a parsed Boolean query."""
    kind = node[0]
    if kind in ("term", "phrase"):
        return set(tokenize(node[1])) if inside else set()
    if kind == "near":
        return set(tokenize(f"{node[1]} {node[2]}")) if inside else set()
    if kind == "not":
        return _negated(node[1], True)
    return _negated(node[1], inside) | _negated(node[2], inside)


def _pipeline(idx, query):
    plain = re.sub(r"\b(AND|OR|NOT)\b|/\d+", " ", query)
    excluded = set()
    if boolean.is_boolean_query(query):
        try:
            excluded = _negated(boolean.parse(query))
        except boolean.QueryError:
            pass
    steps = []
    for raw in tokenize(plain):
        if idx.stop and raw in STOP_WORDS:
            steps.append({"raw": raw, "stop": True, "stem": None, "df": None})
            continue
        term = porter_stem(raw) if idx.stem else raw
        step = {"raw": raw, "stop": False, "stem": term, "df": idx.df(term)}
        if raw in excluded:
            step["excluded"] = True
        steps.append(step)
    return steps


def search(q, corpus="docs", rank="bm25", stem=True, feedback=False, k=10):
    _check_rank(rank)
    started = time.perf_counter()
    idx = get_index(corpus, stem)
    out = {"results": [], "pipeline": _pipeline(idx, q), "tree": None, "expanded": None,
           "did_you_mean": None, "error": None, "count": 0, "boolean": False}

    if not q.strip():
        out["ms"] = 0.0
        return out

    if boolean.is_boolean_query(q):
        out["boolean"] = True
        try:
            out["tree"] = boolean.parse(q)
            matches = boolean.run(idx, q)
        except boolean.QueryError as error:
            out["error"] = str(error)
            out["ms"] = (time.perf_counter() - started) * 1000
            return out
        words = [w for t in boolean.query_terms(out["tree"]) for w in idx.analyze(t)]
        scores = score_all(idx, words, rank, candidates=set(matches))
        scores.update({d: 0.0 for d in matches if d not in scores})
        ranked = top_k(scores, None)
    elif feedback:
        words = idx.analyze(q)
        first = [d for d, _ in rank_docs(idx, words, rank, k=3)]
        expanded = expand_query(idx, words, first) if first else {}
        out["expanded"] = [{"term": t, "weight": round(w, 3)}
                           for t, w in sorted(expanded.items(), key=lambda x: -x[1])[:12]]
        ranked = vector_search(idx, expanded) if expanded else []
    else:
        words = idx.analyze(q)
        ranked = rank_docs(idx, words, rank)

    out["count"] = len(ranked)
    for docID, score in ranked[:k]:
        name = idx.documents[docID]
        out["results"].append({"doc": name, "title": _title(corpus, name),
                               "score": round(score, 4),
                               "segments": _snippet(corpus, idx, name, words)})
    if not ranked:
        fixes, changed = [], False
        for w in idx.analyze(q):
            if w in idx.positions:
                fixes.append(w)
            else:
                options = suggest(_kgram(corpus, stem), w)
                fixes.append(options[0] if options else w)
                changed = changed or bool(options)
        out["did_you_mean"] = " ".join(fixes) if changed else None
    out["ms"] = round((time.perf_counter() - started) * 1000, 2)
    return out


def compare(q, corpus="docs", stem=True, k=10):
    idx = get_index(corpus, stem)
    words = idx.analyze(q)
    return {m: [{"doc": idx.documents[d], "title": _title(corpus, idx.documents[d]),
                 "score": round(s, 4)} for d, s in rank_docs(idx, words, m, k=k)]
            for m in SCORERS}


### Index explorer
def term(word, corpus="docs", stem=True):
    idx = get_index(corpus, stem)
    analyzed = idx.analyze(word)
    t = analyzed[0] if analyzed else (word.lower().strip() or "")
    postings = idx.positions.get(t, {})
    ids = sorted(postings)
    encoded = vb_encode([len(ids)] + gaps(ids))
    for d in ids:
        encoded += vb_encode([len(postings[d])] + gaps(postings[d]))
    raw_numbers = 1 + len(ids) + sum(1 + len(postings[d]) for d in ids)
    shown = ids[:200]
    return {
        "input": word, "stem": t, "stop_word": bool(word.strip()) and not analyzed,
        "df": len(ids), "cf": sum(len(p) for p in postings.values()),
        "idf": round(math.log(idx.total_docs / len(ids)), 4) if ids else None,
        "N": idx.total_docs,
        "postings": [{"doc": idx.documents[d], "positions": postings[d]} for d in shown],
        "more": len(ids) - len(shown),
        "gaps": gaps(ids)[:40],
        "vb_bytes": len(encoded), "raw_bytes": 4 * raw_numbers,
        "vb_hex": [f"{b:08b}" for b in vb_encode(gaps(ids)[:6])],
        "gamma": [gamma_encode([g + 1]) for g in gaps(ids)[:6]],
    }


def wildcard(pattern, corpus="docs", stem=True):
    from tolerant import wildcard as match

    idx = get_index(corpus, stem)
    terms = match(KGramIndex(idx.positions, k=2), pattern.lower().strip()) if pattern.strip() else []
    return {"pattern": pattern, "matches": [{"term": t, "df": idx.df(t)} for t in terms[:100]],
            "total": len(terms)}


def spell(word, corpus="docs", stem=True):
    idx = get_index(corpus, stem)
    w = word.lower().strip()
    options = suggest(_kgram(corpus, stem), w) if w else []
    code = soundex(w)
    sounds = sorted(t for t in idx.positions if t.isalpha() and soundex(t) == code)[:20] if code else []
    return {"word": w, "suggestions": options, "soundex": code, "sounds_like": sounds}


### Evaluation on Cranfield
@lru_cache(maxsize=1)
def _evaluation_table():
    from evaluation import evaluate
    from feedback import pseudo_feedback

    _, queries, qrels = cranfield.load()
    rows = []
    for stem in (True, False):
        idx = get_index("cranfield", stem)
        for method in SCORERS:
            r = evaluate(idx, queries, qrels, method, doc_key=int)
            rows.append({"method": method, "stem": stem, **_round(r)})
        if stem:
            r = evaluate(idx, queries, qrels, doc_key=int,
                         search=lambda i, w: pseudo_feedback(i, w, k=10))
            rows.append({"method": "bm25+PRF", "stem": stem, **_round(r)})
    return rows, [{"id": q, "text": t} for q, t in queries.items()]


def _round(r):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}


def evaluation():
    if not cranfield_available():
        return {"available": False, "path": str(cranfield.DEFAULT_DIR)}
    rows, queries = _evaluation_table()
    return {"available": True, "rows": rows, "queries": queries}


def query_detail(qid, rank="bm25", stem=True):
    from evaluation import average_precision, interpolated_11pt, ndcg_at_k, precision_at_k

    _check_rank(rank)
    _, queries, qrels = cranfield.load()
    if qid not in queries:
        raise ValueError(f"no query {qid}")
    idx = get_index("cranfield", stem)
    words = idx.analyze(queries[qid])
    ranking = [int(idx.documents[d]) for d, _ in rank_docs(idx, words, rank, k=1000)]
    grades = qrels.get(qid, {})
    relevant = set(grades)
    return {
        "id": qid, "query": queries[qid], "words": words,
        "relevant_total": len(relevant),
        "curve": [round(p, 4) for p in interpolated_11pt(ranking, relevant)],
        "ap": round(average_precision(ranking, relevant), 4),
        "p10": round(precision_at_k(ranking, relevant, 10), 4),
        "ndcg10": round(ndcg_at_k(ranking, grades, 10), 4),
        "top": [{"doc": d, "title": _title("cranfield", str(d)), "grade": grades.get(d, 0)}
                for d in ranking[:10]],
    }


### Classification and clustering
@lru_cache(maxsize=1)
def _labeled():
    from classify import KNNClassifier, NaiveBayes, RocchioClassifier, leave_one_out, load_labeled

    docs, labels = load_labeled()
    makers = {"Naive Bayes": NaiveBayes, "Rocchio": RocchioClassifier,
              "kNN (k = 3)": lambda: KNNClassifier(3)}
    models = {name: make().fit(docs, labels) for name, make in makers.items()}
    accuracy = {name: round(leave_one_out(make, docs, labels), 4) for name, make in makers.items()}
    return docs, labels, models, accuracy


def classify(text):
    from classify import select_features

    docs, labels, models, accuracy = _labeled()
    tokens = analyze(text, stem=True, stop=True)
    nb = models["Naive Bayes"].log_scores(tokens)
    top = max(nb.values())
    total = sum(math.exp(v - top) for v in nb.values())
    return {
        "tokens": tokens,
        "predictions": [{"model": m, "label": clf.predict(tokens), "accuracy": accuracy[m]}
                        for m, clf in models.items()],
        "nb_scores": {c: round(v, 3) for c, v in nb.items()},
        "nb_probability": {c: round(math.exp(v - top) / total, 4) for c, v in nb.items()},
        "features": {c: select_features(docs, labels, c, 8) for c in sorted(set(labels))},
        "examples": len(docs),
    }


def cluster(k=3):
    from classify import DEFAULT_DIR
    from cluster import cut, hac, kmeans, purity, rand_index
    from feedback import doc_vectors

    texts, gold = {}, []
    for folder in sorted(p for p in DEFAULT_DIR.iterdir() if p.is_dir()):
        for f in sorted(folder.glob("*.txt")):
            texts[f"{folder.name}/{f.name}"] = f.read_text(encoding="utf-8")
            gold.append(folder.name)
    idx = build_index_from_texts(texts, stem=True, stop=True)
    vectors = [doc_vectors(idx)[d] for d in sorted(idx.documents)]
    if not 1 <= k <= len(vectors):
        raise ValueError(f"k must be between 1 and {len(vectors)}")

    results = {"k-means": kmeans(vectors, k, restarts=10)}
    for link in ("single", "complete", "average"):
        results[f"HAC {link} link"] = cut(hac(vectors, link), len(vectors), k)
    rows = [{"method": m, "purity": round(purity(lab, gold), 4),
             "rand": round(rand_index(lab, gold), 4)} for m, lab in results.items()]
    names = [idx.documents[d] for d in sorted(idx.documents)]
    return {"k": k, "rows": rows,
            "assignments": [{"doc": n, "gold": g, "kmeans": results["k-means"][i],
                             "average": results["HAC average link"][i],
                             "text": texts[n].strip()}
                            for i, (n, g) in enumerate(zip(names, gold))]}


### Web: crawl, link analysis, near duplicates
def web():
    from web import WEB_DIR, crawl, hits, link_graph, near_duplicates, pagerank

    pages = crawl(WEB_DIR)
    graph = link_graph(pages)
    pr = pagerank(graph)
    hub, auth = hits(graph)
    linked = {link for p in pages.values() for link in p.links}
    skipped = sorted(u for u in linked if u not in pages)
    titles = {u: (p.text.split("  ")[0][:40] if p.text else u) for u, p in pages.items()}
    return {
        "nodes": [{"url": u, "title": titles[u], "pagerank": round(pr[u], 4),
                   "hub": round(hub[u], 4), "authority": round(auth[u], 4)} for u in pages],
        "edges": [{"from": u, "to": v} for u, out in graph.items() for v in out],
        "blocked": [u for u in skipped if (WEB_DIR / u).is_file()],
        "missing": [u for u in skipped if not (WEB_DIR / u).is_file()],
        "duplicates": [{"a": a, "b": b, "jaccard": round(j, 3)}
                       for a, b, j in near_duplicates({u: p.tokens for u, p in pages.items()},
                                                      threshold=0.6)],
        "robots": (WEB_DIR / "robots.txt").read_text() if (WEB_DIR / "robots.txt").exists() else "",
    }


# the ranking names shown in the page, in a sensible order
RANKINGS = [
    {"id": "bm25", "name": "BM25", "chapter": 11},
    {"id": "cosine", "name": "Cosine (lnc.ltc)", "chapter": 6},
    {"id": "tfidf", "name": "tf-idf", "chapter": 6},
    {"id": "lm_jm", "name": "Language model, Jelinek-Mercer", "chapter": 12},
    {"id": "lm_dir", "name": "Language model, Dirichlet", "chapter": 12},
    {"id": "bim", "name": "Binary independence model", "chapter": 11},
    {"id": "count", "name": "Raw term count", "chapter": 6},
]


def info():
    return {"rankings": RANKINGS, "cranfield": cranfield_available(),
            "docs": len(_texts("docs"))}

