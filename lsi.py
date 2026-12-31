"""Latent semantic indexing (IIR chapter 18).

C (terms x docs) = U S V^T. Keeping the k largest singular values gives the
best rank-k approximation C_k (Eckart-Young). Documents become the rows of
V_k, and a query is "folded in" as q_k = S_k^-1 U_k^T q (IIR eq. 18.21).
Terms that occur in similar documents (ship / boat) end up close together.
"""
import math

import numpy as np


class LSI:
    def __init__(self, idx, k=100, weighting="tfidf"):
        self.idx = idx
        self.terms = sorted(idx.positions)
        self.row = {t: i for i, t in enumerate(self.terms)}
        self.doc_ids = sorted(idx.documents)
        self.weighting = weighting
        column = {d: j for j, d in enumerate(self.doc_ids)}

        self.matrix = np.zeros((len(self.terms), len(self.doc_ids)))
        for t, counts in idx.term_counts.items():
            for d, tf in counts.items():
                self.matrix[self.row[t], column[d]] = self._weight(t, tf)

        u, s, vt = np.linalg.svd(self.matrix, full_matrices=False)
        nonzero = int(np.sum(s > 1e-10 * s[0])) if len(s) and s[0] > 0 else 0
        self.k = min(k, nonzero)       # zero singular values would divide by 0 in fold()
        self.u, self.sigma, self.vt = u[:, : self.k], s[: self.k], vt[: self.k]

    def _weight(self, term, tf):
        if self.weighting == "tf":
            return tf
        return (1 + math.log(tf)) * math.log(self.idx.total_docs / self.idx.df(term))

    def reconstruct(self):
        """C_k = U_k S_k V_k^T."""
        return self.u @ np.diag(self.sigma) @ self.vt

    def fold(self, words):
        q = np.zeros(len(self.terms))
        for w in words:
            if w in self.row:
                q[self.row[w]] += self._weight(w, 1)
        return (self.u.T @ q) / self.sigma if self.k else np.zeros(0)

    def search(self, words, k=None):
        """[(docID, cosine in the latent space)], best first."""
        q = self.fold(words)
        q_norm = np.linalg.norm(q)
        if q_norm == 0:
            return []
        docs = self.vt.T                      # one row per document
        norms = np.linalg.norm(docs, axis=1)
        sims = docs @ q / np.where(norms == 0, 1, norms) / q_norm
        order = sorted(range(len(self.doc_ids)), key=lambda j: (-sims[j], self.doc_ids[j]))
        results = [(self.doc_ids[j], float(sims[j])) for j in order]
        return results[:k] if k else results
