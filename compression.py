"""Index compression (IIR chapter 5).

- gaps: store docID differences instead of docIDs (small numbers)
- variable byte (VB) codes: byte-aligned, 7 payload bits per byte
- gamma codes: bit-level, unary(length) + offset
- dictionary as a string: all terms in one string plus term lengths
- Heaps' law (vocabulary growth) and Zipf's law (term frequency by rank)
"""
import math
from pathlib import Path

from indexer import SearchIndex, compute_stats

MAGIC = b"IIR1"


### Gaps
def gaps(numbers):
    return [n - prev for prev, n in zip([0] + numbers[:-1], numbers)]


def ungaps(differences):
    total, out = 0, []
    for d in differences:
        total += d
        out.append(total)
    return out


### Variable byte (IIR Figure 5.8)
def vb_encode_number(n):
    out = []
    while True:
        out.insert(0, n % 128)
        if n < 128:
            break
        n //= 128
    out[-1] += 128  # continuation bit = 1 on the last byte
    return bytes(out)


def vb_encode(numbers):
    return b"".join(vb_encode_number(n) for n in numbers)


def vb_decode(data):
    numbers, n = [], 0
    for byte in data:
        if byte < 128:
            n = 128 * n + byte
        else:
            numbers.append(128 * n + byte - 128)
            n = 0
    return numbers


class _VBReader:
    """Read VB numbers one at a time from a byte string."""

    def __init__(self, data, pos=0):
        self.data, self.pos = data, pos

    def number(self):
        n = 0
        while True:
            byte = self.data[self.pos]
            self.pos += 1
            if byte < 128:
                n = 128 * n + byte
            else:
                return 128 * n + byte - 128

    def numbers(self, count):
        return [self.number() for _ in range(count)]

    def raw(self, length):
        chunk = self.data[self.pos:self.pos + length]
        self.pos += length
        return chunk


### Gamma codes (IIR 5.3.2). Returned as a string of "0"/"1" for readability.
def gamma_encode(numbers):
    bits = []
    for n in numbers:
        if n < 1:
            raise ValueError("gamma codes need numbers >= 1")
        offset = bin(n)[3:]                 # binary without the leading 1
        bits.append("1" * len(offset) + "0" + offset)
    return "".join(bits)


def gamma_decode(bits):
    numbers, i = [], 0
    while i < len(bits):
        length = 0
        while bits[i] == "1":
            length += 1
            i += 1
        i += 1                              # the 0 that ends the unary part
        numbers.append(int("1" + bits[i:i + length], 2))
        i += length
    return numbers


### Compressed index file
# [magic][flags][#docs][docID gaps][name lengths][names]
# [#terms][dictionary-as-a-string length][term lengths][the string]
# for each term: [df][docID gaps] and for each doc [tf][position gaps]
def save_compressed(idx, path):
    out = bytearray(MAGIC)
    out.append(int(idx.stem) | (int(idx.stop) << 1))

    doc_ids = sorted(idx.documents)
    names = [idx.documents[d].encode("utf-8") for d in doc_ids]
    out += vb_encode([len(doc_ids)] + gaps(doc_ids) + [len(n) for n in names])
    out += b"".join(names)

    terms = sorted(idx.positions)
    encoded_terms = [t.encode("utf-8") for t in terms]
    blob = b"".join(encoded_terms)
    out += vb_encode([len(terms), len(blob)] + [len(t) for t in encoded_terms])
    out += blob

    for term in terms:
        postings = idx.positions[term]
        ids = sorted(postings)
        out += vb_encode([len(ids)] + gaps(ids))
        for d in ids:
            out += vb_encode([len(postings[d])] + gaps(postings[d]))

    Path(path).write_bytes(bytes(out))


def load_compressed(path, docs_folder="."):
    data = Path(path).read_bytes()
    if data[:4] != MAGIC:
        return None
    flags = data[4]
    r = _VBReader(data, 5)

    n_docs = r.number()
    doc_ids = ungaps(r.numbers(n_docs))
    lengths = r.numbers(n_docs)
    documents = {d: r.raw(n).decode("utf-8") for d, n in zip(doc_ids, lengths)}

    n_terms, blob_length = r.number(), r.number()
    term_lengths = r.numbers(n_terms)
    blob = r.raw(blob_length)
    terms, start = [], 0
    for n in term_lengths:
        terms.append(blob[start:start + n].decode("utf-8"))
        start += n

    positions = {}
    for term in terms:
        df = r.number()
        ids = ungaps(r.numbers(df))
        positions[term] = {}
        for d in ids:
            tf = r.number()
            positions[term][d] = ungaps(r.numbers(tf))

    idx = SearchIndex(docs_folder=Path(docs_folder), positions=positions,
                      documents=documents, stem=bool(flags & 1), stop=bool(flags & 2))
    compute_stats(idx)
    return idx


### Heaps' law: M = k * T^b  (vocabulary size M after T tokens)
def heaps_points(idx):
    terms_by_doc = {d: set() for d in idx.documents}
    for term, postings in idx.positions.items():
        for d in postings:
            terms_by_doc[d].add(term)
    seen, tokens, points = set(), 0, []
    for d in sorted(idx.documents):
        seen |= terms_by_doc[d]
        tokens += idx.doc_lengths[d]
        points.append((tokens, len(seen)))
    return points


def heaps_fit(points):
    """Least-squares fit of log M = log k + b log T. Returns (k, b)."""
    xs = [math.log(t) for t, m in points if t > 0 and m > 0]
    ys = [math.log(m) for t, m in points if t > 0 and m > 0]
    if len(xs) < 2:
        return float("nan"), float("nan")
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else float("nan")
    return math.exp(my - b * mx), b


### Zipf's law: collection frequency cf_i is proportional to 1 / i
def zipf_table(idx):
    cf = {t: sum(len(p) for p in postings.values()) for t, postings in idx.positions.items()}
    ordered = sorted(cf.items(), key=lambda item: (-item[1], item[0]))
    return [(rank, term, count) for rank, (term, count) in enumerate(ordered, start=1)]
