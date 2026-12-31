"""Flat and hierarchical clustering (IIR chapters 16 and 17).

Points are sparse vectors {feature: value}, so the same code clusters
2-D toy points and tf-idf document vectors (feedback.doc_vectors).
"""
import math
import random
from collections import Counter


def _distance2(a, b):
    keys = set(a) | set(b)
    return sum((a.get(k, 0.0) - b.get(k, 0.0)) ** 2 for k in keys)


def _mean(points):
    total = Counter()
    for p in points:
        total.update(p)
    return {k: v / len(points) for k, v in total.items()}


### k-means (IIR Figure 16.5): assign to nearest centroid, recompute, repeat
def kmeans(points, k, seed=0, iterations=50, restarts=1):
    """Cluster labels 0..k-1. With restarts > 1, run from several random seeds and
    keep the clustering with the lowest RSS (IIR 16.4: k-means finds a local minimum)."""
    if not 1 <= k <= len(points):
        raise ValueError(f"k must be between 1 and {len(points)}")
    runs = [_kmeans_once(points, k, seed + r, iterations) for r in range(restarts)]
    return min(runs, key=lambda labels: rss(points, labels))


def _kmeans_once(points, k, seed, iterations):
    rng = random.Random(seed)
    centroids = [dict(points[i]) for i in rng.sample(range(len(points)), k)]
    labels = None
    for _ in range(iterations):
        new = [min(range(k), key=lambda c: _distance2(p, centroids[c])) for p in points]
        if new == labels:            # converged: assignments stopped changing
            break
        labels = new
        for c in range(k):
            members = [p for p, label in zip(points, labels) if label == c]
            if members:              # an empty cluster keeps its old centroid
                centroids[c] = _mean(members)
    return labels


def rss(points, labels):
    """Residual sum of squares, the objective k-means minimises (IIR eq. 16.7)."""
    groups = {}
    for p, label in zip(points, labels):
        groups.setdefault(label, []).append(p)
    return sum(_distance2(p, _mean(g)) for g in groups.values() for p in g)


### Hierarchical agglomerative clustering (IIR Figure 17.2, naive O(N^3))
# single / complete link: similarity = minus Euclidean distance; for unit-length
# document vectors this orders pairs exactly like cosine similarity.
# average link (GAAC) uses dot products, so it expects unit-length vectors.
def hac(points, link="single"):
    """Returns merges [(cluster_a, cluster_b, similarity)]; merged cluster i gets id n + i."""
    n = len(points)
    sim = [[-math.sqrt(_distance2(points[i], points[j])) for j in range(n)] for i in range(n)]
    clusters = {i: [i] for i in range(n)}
    merges = []

    def linkage(a, b):
        if link == "average":
            # GAAC (IIR eq. 17.3): mean dot product over ALL distinct pairs of the
            # merged cluster, = (|sum of vectors|^2 - sum of |v|^2) / (N (N - 1))
            members = clusters[a] + clusters[b]
            total = Counter()
            for i in members:
                total.update(points[i])
            square = sum(v * v for v in total.values())
            self_sim = sum(sum(v * v for v in points[i].values()) for i in members)
            return (square - self_sim) / (len(members) * (len(members) - 1))
        pairs = [sim[i][j] for i in clusters[a] for j in clusters[b]]
        if link == "single":
            return max(pairs)              # most similar members
        return min(pairs)                  # complete link: least similar members

    next_id = n
    while len(clusters) > 1:
        ids = sorted(clusters)
        best = max(((linkage(a, b), a, b) for i, a in enumerate(ids) for b in ids[i + 1:]))
        s, a, b = best
        clusters[next_id] = clusters.pop(a) + clusters.pop(b)
        merges.append((a, b, s))
        next_id += 1
    return merges


def cut(merges, n, k):
    """Flat clustering with k clusters: replay the first n - k merges."""
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    owner = {i: i for i in range(n)}     # cluster id -> a representative point
    for step, (a, b, _) in enumerate(merges[: n - k]):
        ra, rb = find(owner[a]), find(owner[b])
        parent[rb] = ra
        owner[n + step] = ra
    roots = sorted({find(i) for i in range(n)})
    number = {r: c for c, r in enumerate(roots)}
    return [number[find(i)] for i in range(n)]


### External criteria (IIR 16.3)
def purity(labels, gold):
    groups = {}
    for label, g in zip(labels, gold):
        groups.setdefault(label, Counter())[g] += 1
    return sum(c.most_common(1)[0][1] for c in groups.values()) / len(gold)


def rand_index(labels, gold):
    agree = total = 0
    for i in range(len(gold)):
        for j in range(i + 1, len(gold)):
            agree += (labels[i] == labels[j]) == (gold[i] == gold[j])
            total += 1
    return agree / total
