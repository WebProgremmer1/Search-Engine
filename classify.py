"""Text classification (IIR chapters 13 and 14).

Every classifier takes documents as token lists:  fit(docs, labels), predict(tokens).
"""
import math
from collections import Counter
from pathlib import Path

from tokenizer import analyze

DEFAULT_DIR = Path(__file__).parent / "data" / "classify"


### Multinomial Naive Bayes (IIR Figure 13.2), add-one smoothing, log space
class NaiveBayes:
    def fit(self, docs, labels):
        self.vocabulary = {t for d in docs for t in d}
        self.classes = sorted(set(labels))
        self.log_prior, self.log_cond = {}, {}
        for c in self.classes:
            class_docs = [d for d, label in zip(docs, labels) if label == c]
            self.log_prior[c] = math.log(len(class_docs) / len(docs))
            counts = Counter(t for d in class_docs for t in d)
            denominator = sum(counts.values()) + len(self.vocabulary)
            self.log_cond[c] = {t: math.log((counts[t] + 1) / denominator)
                                for t in self.vocabulary}
        return self

    def log_scores(self, tokens):
        known = [t for t in tokens if t in self.vocabulary]
        return {c: self.log_prior[c] + sum(self.log_cond[c][t] for t in known)
                for c in self.classes}

    def predict(self, tokens):
        scores = self.log_scores(tokens)
        return max(self.classes, key=lambda c: scores[c])


### Feature selection by mutual information (IIR eq. 13.17)
def mutual_information_counts(n11, n10, n01, n00):
    """n11 = docs with term in class, n10 = with term not in class,
    n01 = without term in class, n00 = without term not in class."""
    n = n11 + n10 + n01 + n00
    n1_, n0_ = n11 + n10, n01 + n00      # term present / absent
    n_1, n_0 = n11 + n01, n10 + n00      # in class / not in class
    total = 0.0
    for nij, row, col in ((n11, n1_, n_1), (n01, n0_, n_1), (n10, n1_, n_0), (n00, n0_, n_0)):
        if nij:
            total += nij / n * math.log2(n * nij / (row * col))
    return total


def mutual_information(docs, labels, term, cls):
    n11 = n10 = n01 = n00 = 0
    for d, label in zip(docs, labels):
        has, inside = term in d, label == cls
        if has and inside:
            n11 += 1
        elif has:
            n10 += 1
        elif inside:
            n01 += 1
        else:
            n00 += 1
    return mutual_information_counts(n11, n10, n01, n00)


def select_features(docs, labels, cls, k):
    vocabulary = sorted({t for d in docs for t in d})
    return sorted(vocabulary, key=lambda t: -mutual_information(docs, labels, t, cls))[:k]


### Vector space classification
def _tfidf(docs):
    df = Counter(t for d in docs for t in set(d))
    idf = {t: math.log(len(docs) / n) for t, n in df.items()}
    return idf, [_vector(d, idf) for d in docs]


def _vector(tokens, idf):
    v = {t: (1 + math.log(c)) * idf[t] for t, c in Counter(tokens).items() if t in idf}
    norm = math.sqrt(sum(w * w for w in v.values()))
    return {t: w / norm for t, w in v.items()} if norm else {}


def _cosine(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(w * b.get(t, 0.0) for t, w in a.items())


def _distance2(a, b):
    return sum((a.get(t, 0.0) - b.get(t, 0.0)) ** 2 for t in set(a) | set(b))


class RocchioClassifier:
    """Nearest centroid (IIR Figure 14.4)."""

    def fit(self, docs, labels):
        self.idf, vectors = _tfidf(docs)
        self.classes = sorted(set(labels))
        self.centroids = {}
        for c in self.classes:
            members = [v for v, label in zip(vectors, labels) if label == c]
            total = Counter()
            for v in members:
                total.update(v)
            self.centroids[c] = {t: w / len(members) for t, w in total.items()}
        return self

    def predict(self, tokens):
        q = _vector(tokens, self.idf)
        return min(self.classes, key=lambda c: _distance2(q, self.centroids[c]))


class KNNClassifier:
    """k nearest neighbours by cosine, majority vote (IIR 14.3)."""

    def __init__(self, k=3):
        self.k = k

    def fit(self, docs, labels):
        self.idf, self.vectors = _tfidf(docs)
        self.labels = list(labels)
        return self

    def predict(self, tokens):
        q = _vector(tokens, self.idf)
        sims = sorted(((_cosine(q, v), i) for i, v in enumerate(self.vectors)), reverse=True)
        votes = Counter()
        for sim, i in sims[: self.k]:
            votes[self.labels[i]] += 1 + sim   # similarity breaks ties
        return votes.most_common(1)[0][0]


### Data and evaluation
def load_labeled(directory=DEFAULT_DIR, stem=True, stop=True):
    docs, labels = [], []
    for folder in sorted(p for p in Path(directory).iterdir() if p.is_dir()):
        for f in sorted(folder.glob("*.txt")):
            docs.append(analyze(f.read_text(encoding="utf-8"), stem=stem, stop=stop))
            labels.append(folder.name)
    return docs, labels


def leave_one_out(make_classifier, docs, labels):
    """Accuracy when each document is classified by a model trained on all others."""
    correct = 0
    for i in range(len(docs)):
        clf = make_classifier().fit(docs[:i] + docs[i + 1:], labels[:i] + labels[i + 1:])
        correct += clf.predict(docs[i]) == labels[i]
    return correct / len(docs)
