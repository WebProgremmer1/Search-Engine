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

## Web app

```bash
python server.py
```

Then open http://localhost:8000. It uses only the Python standard library, and every result is
computed live by the modules above. It has five tabs:
- **Search:**
  - Boolean, phrase and proximity queries, with any of the 7 rankings
  - a strip showing what stemming and stop words did to each query word
  - the parsed query tree, feedback expansion, "Did you mean…?"
  - a side-by-side comparison of all rankings
- **Inside the index:** the postings list and positions for any word, plus its gaps,
  variable-byte and γ codes, wildcard matches, spelling suggestions and Soundex.
- **Evaluation:** MAP for every ranking on Cranfield, and the precision-recall curve and judged
  top 10 for any of the 225 queries.
- **Classify and cluster:** type a sentence to see the three classifiers' predictions and the
  Naive Bayes probabilities. Also k-means and hierarchical clustering scores.
- **The web:** the crawled site as a link graph sized by PageRank, HITS scores, the pages
  robots.txt blocked, and the near-duplicate pair.

The code is in [api.py](api.py) (JSON functions), [server.py](server.py) and [web/](web/).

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

All 225 queries, `python cli.py evaluate --feedback --compare-stemming`
(whole run: about 8 seconds). "stem+stop" means the Porter stemmer is on and
stop words are removed.

| method | stem+stop | P@10 | R-prec | MAP | nDCG@10 |
|---|---|---|---|---|---|
| count | yes | 0.133 | 0.147 | 0.165 | 0.195 |
| tfidf | yes | 0.208 | 0.269 | 0.274 | 0.322 |
| cosine | yes | 0.235 | 0.296 | 0.304 | 0.349 |
| bim | yes | 0.179 | 0.241 | 0.242 | 0.282 |
| bm25 | yes | 0.238 | 0.312 | 0.309 | 0.359 |
| lm_jm | yes | 0.220 | 0.282 | 0.285 | 0.342 |
| lm_dir | yes | 0.201 | 0.251 | 0.262 | 0.308 |
| bm25+PRF | yes | 0.247 | 0.299 | 0.311 | 0.352 |
| count | no | 0.024 | 0.022 | 0.026 | 0.028 |
| tfidf | no | 0.189 | 0.229 | 0.232 | 0.279 |
| cosine | no | 0.216 | 0.275 | 0.275 | 0.326 |
| bim | no | 0.171 | 0.207 | 0.209 | 0.245 |
| bm25 | no | 0.218 | 0.272 | 0.267 | 0.320 |
| lm_jm | no | 0.199 | 0.255 | 0.247 | 0.302 |
| lm_dir | no | 0.186 | 0.230 | 0.233 | 0.276 |
| bm25+PRF | no | 0.235 | 0.280 | 0.290 | 0.334 |

What the numbers show:
- **Weighting matters most.** Raw counts are worst. Adding idf (tf-idf) is the biggest
  single jump, and BM25 with length normalisation is best (MAP 0.309, in line with
  published BM25 results on Cranfield).
- **Stemming + stop words help every model.** BM25's MAP goes from 0.267 to 0.309 with them.
  Without stop words, COUNT collapses to MAP 0.03, because words like "the" dominate.
- **BIM is weaker than BM25.** It ignores term frequency and document length, as the book
  predicts (IIR 11.4).
- **Dirichlet smoothing is behind Jelinek-Mercer here.** μ = 2000 is large for Cranfield's
  short abstracts (about 98 tokens after processing).
- **Pseudo-relevance feedback** (top 10 docs, Rocchio) raises P@10 (0.238 → 0.247) and
  leaves MAP about the same. Assuming the top 10 are relevant adds some wrong terms.

Index statistics (`python cli.py stats --corpus cranfield`):
- 1400 documents, 4773 distinct terms
- Heaps' law fit M = 20.1 · T^0.47, close to the book's b = 0.49
- variable-byte compression shrinks the positional index to about 26% of the JSON file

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
