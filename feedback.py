"""Relevance feedback and query expansion (IIR chapter 9).

Documents and queries are sparse vectors {term: weight}. Documents use
(1 + log tf) * idf weights, normalised to unit length, so a dot product
is a cosine similarity.
"""
import math

from ranking import _cache, query_weights, rank, top_k


def doc_vectors(idx):
    """{docID: {term: weight}} for every document (cached)."""
    cache = _cache(idx)
    if "vectors" not in cache:
        vectors = {d: {} for d in idx.documents}
        for term, counts in idx.term_counts.items():
            idf = math.log(idx.total_docs / len(counts))
            for d, tf in counts.items():
                vectors[d][term] = (1 + math.log(tf)) * idf
        for d, v in vectors.items():
            norm = math.sqrt(sum(w * w for w in v.values()))
            vectors[d] = {t: w / norm for t, w in v.items()} if norm else {}
        cache["vectors"] = vectors
    return cache["vectors"]


def doc_vector(idx, docID):
    return doc_vectors(idx)[docID]


def centroid(vectors):
    total = {}
    for v in vectors:
        for t, w in v.items():
            total[t] = total.get(t, 0.0) + w
    return {t: w / len(vectors) for t, w in total.items()} if vectors else {}


def rocchio(query, relevant, nonrelevant, alpha=1.0, beta=0.75, gamma=0.15):
    """Rocchio (1971) as in IIR eq. 9.3. Negative weights are set to 0 (dropped)."""
    rel_c, non_c = centroid(relevant), centroid(nonrelevant)
    terms = set(query) | set(rel_c) | set(non_c)
    new = {}
    for t in terms:
        w = alpha * query.get(t, 0) + beta * rel_c.get(t, 0) - gamma * non_c.get(t, 0)
        if w > 0:
            new[t] = w
    return new


def vector_search(idx, query_vector, k=None):
    """Rank documents by dot product with a weighted query vector."""
    vectors = doc_vectors(idx)
    scores = {}
    for t, wq in query_vector.items():
        for d in idx.term_counts.get(t, {}):
            scores[d] = scores.get(d, 0.0) + wq * vectors[d].get(t, 0.0)
    return top_k(scores, k)


def expand_query(idx, words, relevant, nonrelevant=(), n_terms=10, **weights):
    """Rocchio-modified query, keeping the original terms plus the n_terms best new ones."""
    q = query_weights(idx, words)
    new = rocchio(q, [doc_vector(idx, d) for d in relevant],
                  [doc_vector(idx, d) for d in nonrelevant], **weights)
    extra = sorted((t for t in new if t not in q), key=lambda t: -new[t])[:n_terms]
    return {t: new[t] for t in list(q) + extra if t in new}


def pseudo_feedback(idx, words, k=10, method="bm25", n_terms=10, depth=1000):
    """Blind feedback: treat the top k of a first search as relevant, re-search."""
    first = [d for d, _ in rank(idx, words, method, k=k)]
    if not first:
        return []
    expanded = expand_query(idx, words, first, n_terms=n_terms)
    return [d for d, _ in vector_search(idx, expanded, depth)]
