# Search-Engine

A search engine built from scratch while working through
*Introduction to Information Retrieval* (Manning, Raghavan, Schütze, 2008).
Every concept is implemented by hand in plain Python (numpy only for the SVD),
tested with pytest, and reachable from one command line tool.

## Book chapters → code

| Ch. | Concept | Code | Try it |
|----|---------|------|--------|
| 1 | Inverted index, Boolean retrieval, postings merges (AND / OR / AND NOT), query parser | [indexer.py](indexer.py), [boolean.py](boolean.py) | `cli.py search "python -snake"` |
| 2 | Unicode tokenizer, stop words, Porter stemmer, positional index, phrase and proximity queries, skip pointers | [tokenizer.py](tokenizer.py), [porter.py](porter.py), [search.py](search.py) | `cli.py search '"machine learning"'`, `cli.py search "python /5 data"` |
| 3 | k-gram index, wildcard queries, edit distance, spelling correction, Soundex | [tolerant.py](tolerant.py) | `cli.py wildcard "lea*"`, `cli.py spell pyton` |
| 4 | SPIMI block indexing with a multiway merge | [spimi.py](spimi.py) | tests |
| 5 | Gaps, variable-byte and γ codes, dictionary as a string, Heaps' and Zipf's laws | [compression.py](compression.py) | `cli.py index --compressed`, `cli.py stats` |
| 6 | tf-idf weighting, vector space model, cosine similarity (lnc.ltc) | [ranking.py](ranking.py) | `cli.py search data --rank cosine` |
| 7 | Heap-based top-K, index elimination, champion lists | [ranking.py](ranking.py) | `cli.py search data --champions 2` |
| 8 | Precision, recall, F, P@k, R-precision, MAP, 11-point interpolated precision, nDCG, kappa | [evaluation.py](evaluation.py), [cranfield.py](cranfield.py) | `cli.py evaluate` |
| 9 | Rocchio relevance feedback, pseudo-relevance feedback | [feedback.py](feedback.py) | `cli.py search learning --feedback` |
| 11 | Binary independence model, Okapi BM25 | [ranking.py](ranking.py) | `--rank bim`, `--rank bm25` |
| 12 | Query likelihood language models, Jelinek-Mercer and Dirichlet smoothing | [ranking.py](ranking.py) | `--rank lm_jm`, `--rank lm_dir` |
| 13 | Multinomial Naive Bayes, mutual information feature selection | [classify.py](classify.py) | `cli.py classify "a late goal won the match"` |
| 14 | Rocchio and kNN classification | [classify.py](classify.py) | `cli.py classify` |
| 16 | k-means with restarts, purity, Rand index | [cluster.py](cluster.py) | `cli.py cluster` |
| 17 | Hierarchical agglomerative clustering (single, complete, average link) | [cluster.py](cluster.py) | `cli.py cluster` |
| 18 | Latent semantic indexing (SVD, query folding) | [lsi.py](lsi.py) | `cli.py lsi library` |
| 19 | Shingling and MinHash near-duplicate detection | [web.py](web.py) | `cli.py web` |
| 20 | Crawler: URL frontier, robots.txt, duplicate URL elimination | [web.py](web.py) | `cli.py web` |
| 21 | PageRank, HITS | [web.py](web.py) | `cli.py web` |

Chapters 10 (XML retrieval) and 15 (support vector machines) are not covered.

## How it fits together

```
text ──analyze()──► tokens ──► positional index  word → {docID: [positions]}
      tokenizer.py              indexer.py (in memory) / spimi.py (blocks)
      porter.py                 compression.py (VB-coded file)
                                        │
          ┌─────────────────────────────┼──────────────────────────┐
          ▼                             ▼                          ▼
   boolean.py / search.py          ranking.py                 tolerant.py
   AND OR NOT "phrase" /k     count tfidf cosine bim          wildcards
                              bm25 lm_jm lm_dir, top-K        did you mean
                                        │
                     feedback.py (Rocchio, PRF) · lsi.py · evaluation.py
```

The same `analyze()` step (lowercase → stop words → Porter stemmer) runs on the
documents and on the queries, and the index file remembers which settings it was
built with.

## Usage

Python 3.10+; `numpy` is needed only for `lsi`.

```bash
python cli.py search python                       # BM25 over docs/*.txt
python cli.py search '"machine learning" -book'   # Boolean: phrase, NOT
python cli.py search "python /5 data"             # proximity
python cli.py search data --rank lm_dir -k 5      # any of 7 ranking models
python cli.py search pythn                        # "Did you mean: python?"
python cli.py repl                                # interactive
python cli.py --help                              # all commands
```

Add `--no-stem` / `--no-stop` to index without stemming or without removing stop
words. The index is cached in `index.json` (or `index.bin` after
`index --compressed`) and rebuilt automatically when a document changes.

### Cranfield benchmark

`evaluate` and `--corpus cranfield` need the Cranfield collection (1400 abstracts,
225 queries with relevance judgments). Download `cran.tar.gz` from the
[Glasgow IR test collections](http://ir.dcs.gla.ac.uk/resources/test_collections/cran/)
and unpack it into `data/cranfield/`, then:

```bash
python cli.py evaluate --feedback --compare-stemming
python cli.py search "boundary layer" --corpus cranfield
```

## Results on Cranfield

Not measured yet: the collection is not downloaded.

## Tests

```bash
python -m pytest
```

Most expected values in the tests come from the book's worked examples:
- the Porter stemmer examples
- VB and γ codes (Tables 5.4 and 5.5)
- kappa (Table 8.2)
- the Naive Bayes "China" example (Table 13.1)
- mutual information for export/poultry
- purity and Rand index (Figure 16.4)
- the ship/boat LSI matrix (Example 18.4)
- PageRank (Example 21.1)
