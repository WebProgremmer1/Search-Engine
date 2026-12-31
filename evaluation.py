"""Evaluation of IR systems (IIR chapter 8).

ranking   = list of docIDs, best first
relevant  = set of relevant docIDs
grades    = {docID: graded relevance > 0} (for nDCG)
"""
import math

from ranking import rank


### Unranked (set) measures, IIR 8.3
def precision(retrieved, relevant):
    if not retrieved:
        return 0.0
    return len(set(retrieved) & set(relevant)) / len(retrieved)


def recall(retrieved, relevant):
    if not relevant:
        return 0.0
    return len(set(retrieved) & set(relevant)) / len(relevant)


def f_measure(p, r, beta=1.0):
    """Weighted harmonic mean of precision and recall (IIR eq. 8.5)."""
    if p == 0 and r == 0:
        return 0.0
    b2 = beta * beta
    return (b2 + 1) * p * r / (b2 * p + r)


### Ranked measures, IIR 8.4
def precision_at_k(ranking, relevant, k):
    return sum(1 for d in ranking[:k] if d in relevant) / k


def r_precision(ranking, relevant):
    """Precision at rank |Rel|."""
    return precision_at_k(ranking, relevant, len(relevant)) if relevant else 0.0


def average_precision(ranking, relevant):
    """Mean of the precision values at each relevant document (missing ones count 0)."""
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for i, d in enumerate(ranking, start=1):
        if d in relevant:
            hits += 1
            total += hits / i
    return total / len(relevant)


def mean_ap(runs):
    """runs: [(ranking, relevant)] for each query. MAP (IIR eq. 8.7)."""
    return sum(average_precision(r, rel) for r, rel in runs) / len(runs) if runs else 0.0


def interpolated_11pt(ranking, relevant):
    """Interpolated precision at recall 0.0, 0.1, ..., 1.0 (IIR 8.4)."""
    points, hits = [], 0
    for i, d in enumerate(ranking, start=1):
        if d in relevant:
            hits += 1
            points.append((hits / len(relevant), hits / i))
    out = []
    for level in range(11):
        r = level / 10
        out.append(max((p for rec, p in points if rec >= r - 1e-12), default=0.0))
    return out


def dcg_at_k(ranking, grades, k):
    return sum((2 ** grades.get(d, 0) - 1) / math.log2(i + 1)
               for i, d in enumerate(ranking[:k], start=1))


def ndcg_at_k(ranking, grades, k):
    """Normalized discounted cumulative gain (IIR eq. 8.9)."""
    ideal = sorted(grades, key=grades.get, reverse=True)
    best = dcg_at_k(ideal, grades, k)
    return dcg_at_k(ranking, grades, k) / best if best else 0.0


### Assessor agreement, IIR 8.5.1
def kappa(table):
    """table: [[yes_yes, yes_no], [no_yes, no_no]] for judge 1 (rows) vs judge 2."""
    (a, b), (c, d) = table
    n = a + b + c + d
    p_agree = (a + d) / n
    p_yes = ((a + b) + (a + c)) / (2 * n)    # pooled marginals, as in the book
    p_no = ((c + d) + (b + d)) / (2 * n)
    p_chance = p_yes ** 2 + p_no ** 2
    return (p_agree - p_chance) / (1 - p_chance)


### Run a whole benchmark
def evaluate(idx, queries, qrels, method="bm25", k=10, doc_key=None, search=None):
    """Average P@k, R-precision, MAP and nDCG@k over the queries that have judgments.

    doc_key maps an index document name to the docid used in qrels.
    search(idx, words) -> ranking of index docIDs; default is rank(..., method).
    """
    to_external = (lambda d: doc_key(idx.documents[d])) if doc_key else (lambda d: d)
    totals = {"P@10": 0.0, "R-prec": 0.0, "MAP": 0.0, "nDCG@10": 0.0}
    judged = [q for q in queries if qrels.get(q)]
    for q in judged:
        words = idx.analyze(queries[q])
        if search:
            ids = search(idx, words)
        else:
            ids = [d for d, _ in rank(idx, words, method, k=1000)]
        ranking = [to_external(d) for d in ids]
        grades = qrels[q]
        relevant = set(grades)
        totals["P@10"] += precision_at_k(ranking, relevant, k)
        totals["R-prec"] += r_precision(ranking, relevant)
        totals["MAP"] += average_precision(ranking, relevant)
        totals["nDCG@10"] += ndcg_at_k(ranking, grades, k)
    n = len(judged) or 1
    result = {name: value / n for name, value in totals.items()}
    result["queries"] = len(judged)
    return result
