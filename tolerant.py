"""Tolerant retrieval (IIR chapter 3): wildcards, spelling correction, Soundex."""
from fnmatch import fnmatchcase


### k-gram index (IIR 3.2.2): k-gram -> set of terms containing it.
# "$" marks the start and end of a term, so "$re" means "starts with re".
class KGramIndex:
    def __init__(self, vocabulary, k=2, frequencies=None):
        self.k = k
        self.vocabulary = set(vocabulary)
        self.frequencies = frequencies or {}
        self.index = {}
        for term in self.vocabulary:
            for gram in self.kgrams(term):
                self.index.setdefault(gram, set()).add(term)

    def kgrams(self, term):
        padded = f"${term}$"
        return {padded[i:i + self.k] for i in range(len(padded) - self.k + 1)}

    def terms_for(self, gram):
        return self.index.get(gram, set())


### Wildcard queries (IIR 3.2.2)
# re*d -> pieces "$re" and "d$" -> bigrams $r re d$ -> intersect their term
# sets -> post-filter, because the k-grams alone also match "retrieval".
def wildcard(kgi, pattern):
    padded = f"${pattern}$"
    grams = set()
    for piece in padded.split("*"):
        grams |= {piece[i:i + kgi.k] for i in range(len(piece) - kgi.k + 1)}

    if grams:
        candidates = set.intersection(*(kgi.terms_for(g) for g in grams))
    else:  # pattern like "*" or "a*" with k=3: nothing to intersect on
        candidates = kgi.vocabulary
    return sorted(t for t in candidates if fnmatchcase(t, pattern))


### Levenshtein edit distance (IIR Figure 3.5), dynamic programming
def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(
                previous[j] + 1,               # delete
                current[j - 1] + 1,            # insert
                previous[j - 1] + (ca != cb),  # replace (or copy if equal)
            ))
        previous = current
    return previous[-1]


def jaccard(a, b, k=2):
    ga = KGramIndex([], k).kgrams(a)
    gb = KGramIndex([], k).kgrams(b)
    return len(ga & gb) / len(ga | gb)


### Isolated-term spelling correction (IIR 3.3.4)
# 1. candidates = terms sharing enough k-grams with the word (Jaccard)
# 2. keep those within max_dist edits
# 3. order by distance, then by how common the term is (the "more frequent" heuristic)
def suggest(kgi, word, max_dist=2, min_jaccard=0.25, limit=5):
    candidates = set()
    for gram in kgi.kgrams(word):
        candidates |= kgi.terms_for(gram)

    scored = []
    for term in candidates:
        if jaccard(word, term, kgi.k) < min_jaccard:
            continue
        distance = edit_distance(word, term)
        if distance <= max_dist:
            scored.append((distance, -kgi.frequencies.get(term, 0), term))
    return [term for _, _, term in sorted(scored)[:limit]]


### Soundex (IIR 3.4): phonetic hashing for names
SOUNDEX_CODES = {
    **dict.fromkeys("aeiouhwy", "0"),
    **dict.fromkeys("bfpv", "1"),
    **dict.fromkeys("cgjkqsxz", "2"),
    **dict.fromkeys("dt", "3"),
    "l": "4",
    **dict.fromkeys("mn", "5"),
    "r": "6",
}


def soundex(term):
    term = "".join(ch for ch in term.lower() if ch in SOUNDEX_CODES)
    if not term:
        return ""
    digits = [SOUNDEX_CODES[ch] for ch in term[1:]]
    collapsed = []
    for d in digits:                     # remove one of each pair of equal digits
        if not collapsed or collapsed[-1] != d:
            collapsed.append(d)
    code = "".join(d for d in collapsed if d != "0")
    return (term[0].upper() + code + "000")[:4]
