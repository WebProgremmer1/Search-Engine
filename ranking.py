"""Ranked retrieval.

COUNT, TF-IDF        IIR 6.2   term weighting
COSINE (lnc.ltc)     IIR 6.3   vector space model
BIM                  IIR 11.3  binary independence model
BM25                 IIR 11.4  Okapi BM25
LM_JM, LM_DIR        IIR 12.2  query likelihood with smoothing
top_k, champions     IIR 7.1   efficient (and inexact) top-K retrieval
"""
import heapq
import math


### Per-word scorers: score ONE query word in ONE document.
# A document's score is the sum over the (distinct) query words.

# COUNT: raw number of times the word appears.
def count_score(idx, word, docID, count):
    return count


# TF-IDF: tf = 1 + log(count), idf = log(N / df). Ignores document length.
def tfidf_score(idx, word, docID, count):
    tf = 1 + math.log(count)
    idf = math.log(idx.total_docs / idx.df(word))
    return tf * idf


# BIM without relevance information (IIR eq. 11.22 with p_t = 0.5):
# c_t = log((N - df + 0.5) / (df + 0.5)); only presence matters, not tf.
def bim_score(idx, word, docID, count):
    df = idx.df(word)
    return math.log((idx.total_docs - df + 0.5) / (df + 0.5))


# BM25: k1 controls tf saturation, b controls length normalization.
K1 = 1.5
B = 0.75


def bm25_score(idx, word, docID, count):
    df = idx.df(word)
    idf = math.log(1 + (idx.total_docs - df + 0.5) / (df + 0.5))
    length_ratio = idx.doc_lengths[docID] / idx.avg_doc_length
    tf_part = (count * (K1 + 1)) / (count + K1 * (1 - B + B * length_ratio))
    return idf * tf_part


### Whole-query scorers: need the full query or full document.
def _cache(idx):
    return idx.__dict__.setdefault("_cache", {})


def doc_norms(idx):
    """Euclidean length of each document's lnc vector (1 + log tf, no idf)."""
    cache = _cache(idx)
    if "norms" not in cache:
        squares = dict.fromkeys(idx.documents, 0.0)
        for counts in idx.term_counts.values():
            for docID, tf in counts.items():
                squares[docID] += (1 + math.log(tf)) ** 2
        cache["norms"] = {d: math.sqrt(s) for d, s in squares.items()}
    return cache["norms"]


def query_weights(idx, query_words):
    """ltc query vector: (1 + log tf) * idf, cosine-normalised."""
    tf = {}
    for w in query_words:
        if w in idx.positions:
            tf[w] = tf.get(w, 0) + 1
    weights = {w: (1 + math.log(c)) * math.log(idx.total_docs / idx.df(w))
               for w, c in tf.items()}
    norm = math.sqrt(sum(v * v for v in weights.values()))
    return {w: v / norm for w, v in weights.items()} if norm else {}


def cosine_scores(idx, query_words, candidates):
    """IIR Figure 6.14 (COSINESCORE) with lnc.ltc weighting."""
    q = query_weights(idx, query_words)
    norms = doc_norms(idx)
    scores = dict.fromkeys(candidates, 0.0)
    for w, wq in q.items():
        for docID, tf in idx.term_counts[w].items():
            if docID in scores:
                scores[docID] += wq * (1 + math.log(tf))
    return {d: s / norms[d] for d, s in scores.items() if norms[d]}


def _collection_stats(idx):
    cache = _cache(idx)
    if "cf" not in cache:
        cache["cf"] = {w: sum(c.values()) for w, c in idx.term_counts.items()}
        cache["tokens"] = sum(idx.doc_lengths.values())
    return cache["cf"], cache["tokens"]


LAMBDA = 0.5   # Jelinek-Mercer weight of the document model
MU = 2000      # Dirichlet prior


def lm_scores(idx, query_words, candidates, smoothing):
    """log P(q | M_d) = sum over query tokens of log P(t | M_d), IIR eq. 12.10-12.12."""
    cf, tokens = _collection_stats(idx)
    known = [w for w in query_words if w in cf]   # unseen words: same for every doc, skip
    scores = {}
    for docID in candidates:
        length = idx.doc_lengths[docID]
        total = 0.0
        for w in known:
            tf = idx.term_counts[w].get(docID, 0)
            p_collection = cf[w] / tokens
            if smoothing == "jm":
                p = LAMBDA * (tf / length if length else 0) + (1 - LAMBDA) * p_collection
            else:
                p = (tf + MU * p_collection) / (length + MU)
            total += math.log(p)
        scores[docID] = total
    return scores


SCORERS = {
    "count": count_score,
    "tfidf": tfidf_score,
    "bim": bim_score,
    "bm25": bm25_score,
    "cosine": cosine_scores,
    "lm_jm": lambda idx, q, c: lm_scores(idx, q, c, "jm"),
    "lm_dir": lambda idx, q, c: lm_scores(idx, q, c, "dirichlet"),
}
PER_WORD = {"count", "tfidf", "bim", "bm25"}


### Top-K with a heap: O(N log K) instead of sorting all N scores (IIR 7.1)
def top_k(scores, k=None):
    key = lambda docID: (scores[docID], -docID)  # noqa: E731 - best score, then smaller docID
    ids = sorted(scores, key=key, reverse=True) if k is None else heapq.nlargest(k, scores, key=key)
    return [(docID, scores[docID]) for docID in ids]


### Champion lists (IIR 7.1.3): for each term, the r docs with the highest tf.
def champion_lists(idx, r):
    cache = _cache(idx)
    if cache.get("champions_r") != r:
        cache["champions"] = {
            w: sorted(heapq.nlargest(r, counts, key=lambda d: (counts[d], -d)))
            for w, counts in idx.term_counts.items()
        }
        cache["champions_r"] = r
    return cache["champions"]


def candidate_docs(idx, query_words, champions=None):
    """Index elimination: only docs that contain at least one query word."""
    lists = champion_lists(idx, champions) if champions else idx.index
    found = set()
    for w in set(query_words):
        found.update(lists.get(w, []))
    return found


def score_all(idx, query_words, method="bm25", champions=None, candidates=None):
    """{docID: score} for the candidate documents."""
    if candidates is None:
        candidates = candidate_docs(idx, query_words, champions)
    if method in PER_WORD:
        score_word = SCORERS[method]
        scores = {}
        for w in set(query_words):
            for docID, count in idx.term_counts.get(w, {}).items():
                if docID in candidates:
                    scores[docID] = scores.get(docID, 0) + score_word(idx, w, docID, count)
        return scores
    return SCORERS[method](idx, query_words, candidates)


def rank(idx, query_words, method="bm25", k=None, champions=None):
    """[(docID, score)] best first; k limits the result with a heap."""
    return top_k(score_all(idx, query_words, method, champions), k)
