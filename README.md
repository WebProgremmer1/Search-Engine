# Search-Engine

A search engine built from scratch while working through
*Introduction to Information Retrieval* (Manning, Raghavan, Schütze, 2008).
Each idea in the book is written by hand in plain Python and checked with tests. Everything can
be tried in a local web app or from the command line. The only library is `numpy`, used for the
SVD in latent semantic indexing.

![Search tab: the query pipeline and highlighted results](screenshots/search.png)

## Quick start

```bash
git clone https://github.com/WebProgremmer1/Search-Engine.git
cd Search-Engine
python server.py              # web app at http://localhost:8000
python cli.py search python   # or use the command line
python -m pytest              # run the tests
```

Python 3.10 or newer. The Cranfield test collection (needed for the Evaluation tab) is downloaded
separately; see [Cranfield](#the-cranfield-test-collection).

## What's inside

| Ch. | Concept | Code | Try it |
|----|---------|------|--------|
| 1 | Inverted index, Boolean retrieval, postings merges (AND / OR / AND NOT), query parser | [indexer.py](indexer.py), [boolean.py](boolean.py) | `cli.py search "python -book"` |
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
| 17 | Hierarchical agglomerative clustering (single, complete, group-average link) | [cluster.py](cluster.py) | `cli.py cluster` |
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
                                        │
                    api.py ──► server.py ──► web/ (the browser page)
                    cli.py (the command line)
```

The same `analyze()` step (lowercase → drop stop words → Porter stemmer) runs on the documents
and on the queries. The index file remembers which settings it was built with, so a stemmed
index is never searched with unstemmed queries.

## What was built, chapter by chapter

### Text processing and the index (chapters 1, 2, 4, 5)
- **Tokenizer:** keeps any Unicode letters and digits, so Cyrillic and accented words work.
  The first version kept only a–z.
- **Stop words and Porter stemmer:** the stemmer is written from Porter's 1980 paper, all five
  steps. *learning* → *learn*, *libraries* → *librari*, *generalization* → *gener*.
- **Positional index:** stores, for every word, the documents it is in and the positions inside
  each one. Counts and document lists are derived from it. Phrase search (`"machine learning"`)
  and proximity search (`learn /3 fun` = within 3 words) use positions, so they never re-read the
  files.
- **Skip pointers** speed up AND merges by jumping √L entries at a time.
- **Boolean queries:** a small parser understands `AND`, `OR`, `NOT`, `-word`, parentheses,
  quoted phrases and `/k`. Two words side by side mean AND. Lists are combined with the book's
  linear merges.
- **SPIMI** builds the index in blocks when memory "fills up", writes each block sorted, and
  merges them, like external sorting.
- **Compression:** document IDs are stored as gaps, then as variable-byte or γ codes, with the
  dictionary as one long string. On Cranfield the compressed index is 26% of the JSON size.

### Tolerant retrieval (chapter 3)
- **Wildcards** like `re*d` use a bigram index (`$r`, `re`, `d$`), then check the real pattern,
  so *retrieval* is filtered out.
- **"Did you mean…?"** takes words that share enough bigrams (Jaccard), keeps those within 2
  edits (Levenshtein distance), and prefers the more common one.
- **Soundex** codes names by sound: *Herman* and *Hermann* are both H655.

### Ranking (chapters 6, 7, 9, 11, 12)
Seven rankings, all selectable in the web app:

| Ranking | Idea |
|---|---|
| Raw count | how often the words appear (the original version) |
| tf-idf | rare words count more; repeats count less (1 + log tf) |
| Cosine (lnc.ltc) | angle between query and document vectors, so long documents don't win just by length |
| Binary independence model | probabilistic; only whether a word is present |
| BM25 | tf saturation plus length normalisation; the standard in Lucene and Elasticsearch |
| Language model, Jelinek-Mercer | probability that the document's "language" produces the query, mixed with the whole collection |
| Language model, Dirichlet | the same with a smoothing amount that depends on document length |

- **Top-K with a heap:** the best k results are picked in O(N log k) instead of sorting
  everything.
- **Champion lists:** each word keeps only its r best documents, for fast inexact search.
- **Feedback:** Rocchio moves the query toward relevant documents. Pseudo-relevance feedback
  assumes the top results are relevant and expands the query with their words.

### Evaluation (chapter 8)
All the book's measures are implemented: precision, recall, F, P@k, R-precision, average
precision / MAP, 11-point interpolated precision, nDCG and Cohen's kappa. They are run on the
Cranfield collection (results [below](#results-on-cranfield)).

### Classification and clustering (chapters 13, 14, 16, 17, 18)
- **Classifiers:** multinomial Naive Bayes, Rocchio (nearest centroid) and kNN. They are trained
  on 30 short texts about sport, tech and food in `data/classify`. Leave-one-out accuracy is
  97%, 97% and 93%.
- **Feature selection:** mutual information finds the most telling words per class.
- **Clustering:** k-means (with restarts, keeping the lowest RSS) and hierarchical clustering
  with single, complete and group-average link, scored by purity and Rand index. Group average
  does best (purity 0.93).
- **Latent semantic indexing:** an SVD of the term-document matrix. A query is folded into the
  smaller space, so "ship" also finds a document that only says "boat" (the book's Example 18.4).

### The web (chapters 19, 20, 21)
- **Crawler:** works on a small local site in `data/web`. It uses a breadth-first URL frontier,
  obeys `robots.txt`, removes `#fragments` and duplicate URLs, and doesn't follow links to other
  hosts.
- **Near duplicates:** 4-word shingles plus MinHash estimate how similar two pages are. It finds
  that `ir-copy.html` is about 70% the same as `ir.html`.
- **Link analysis:** PageRank by power iteration (15% teleport, dead ends handled) and HITS hub
  and authority scores.

## The web app

```bash
python server.py            # then open http://localhost:8000
```

It uses only the Python standard library. Every number on the page is computed live by the
modules above: [api.py](api.py) turns them into JSON, [server.py](server.py) serves it, and
[web/](web/) is one HTML page with plain JavaScript and inline SVG charts. Document text is always
inserted as text, never as HTML.

**Search** (screenshot at the top):
- pick the sample documents or Cranfield, and any of the 7 rankings
- the strip under the search box shows each query word after processing: stop words struck
  out, the stem highlighted, excluded words in red, and how many documents contain each one
- matched words are highlighted in the snippets
- for Boolean queries, the parsed query tree is shown; with feedback on, the added words and
  their weights
- typos get "Did you mean…?", and "Compare all rankings" puts the 7 top-10 lists side by side

**Inside the index:** what the index stores for any word: document frequency, idf, the
postings with positions, the gaps, their variable-byte and γ codes, and the size before and
after compression. Also wildcard matches and spelling suggestions with Soundex.

![Inside the index: postings, positions and compression for "python"](screenshots/index.png)

**Evaluation:** mean average precision of every ranking with and without stemming. Pick any of
the 225 Cranfield queries to see its precision-recall curve and the top 10 marked with the
judges' relevance.

![Evaluation: MAP per ranking and one query's precision-recall curve](screenshots/evaluation.png)

**Classify and cluster:** type a sentence to see what each classifier predicts, the Naive Bayes
probability per class and the most informative words. Below that, the clustering scores and
which text landed in which cluster.

**The web:** the crawled site as a link graph with circles sized by PageRank, the PageRank and
HITS table, what the crawler skipped and why, and the near-duplicate pair.

![The web: link graph sized by PageRank, HITS scores, robots.txt](screenshots/web.png)

## The command line

```bash
python cli.py search python                       # BM25 over docs/*.txt
python cli.py search '"machine learning" -book'   # Boolean: phrase, NOT
python cli.py search "python /5 data"             # proximity
python cli.py search data --rank lm_dir -k 5      # any of the 7 rankings
python cli.py search pythn                        # "Did you mean: python?"
python cli.py search learning --feedback          # pseudo-relevance feedback
python cli.py wildcard "lea*"
python cli.py spell pyton
python cli.py stats                               # Heaps, Zipf, index sizes
python cli.py classify "bake the bread with butter"
python cli.py cluster --k 3
python cli.py lsi library
python cli.py web
python cli.py repl                                # interactive search
python cli.py --help                              # everything
```

Add `--corpus cranfield` to search the Cranfield collection, and `--no-stem` / `--no-stop` to
index without stemming or stop-word removal. The index is cached in `index.json` (or
`index.bin` after `index --compressed`) and rebuilt automatically when a document changes.

## The Cranfield test collection

Cranfield has 1400 aeronautics abstracts and 225 queries, with relevance judged by hand.
It is not stored in this repository. Download `cran.tar.gz` (about 0.5 MB) from the
[Glasgow IR test collections](http://ir.dcs.gla.ac.uk/resources/test_collections/cran/) and
unpack it into `data/cranfield/`:

```bash
mkdir -p data/cranfield && cd data/cranfield
curl -O http://ir.dcs.gla.ac.uk/resources/test_collections/cran/cran.tar.gz
tar -xzf cran.tar.gz
```

Relevance codes 1–4 (1 = complete answer) are used as grades 4–1. The `-1` lines are left out.

## Results on Cranfield

All 225 queries, `python cli.py evaluate --feedback --compare-stemming` (about 8 seconds).
"stem+stop" means the Porter stemmer is on and stop words are removed.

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
- **Weighting matters most.** Raw counts are worst. Adding idf (tf-idf) is the biggest single
  jump, and BM25 with length normalisation is best (MAP 0.309, in line with published BM25
  results on Cranfield).
- **Stemming + stop words help every model.** BM25's MAP goes from 0.267 to 0.309 with them.
  Without stop words, COUNT collapses to MAP 0.03, because words like "the" dominate.
- **BIM is weaker than BM25.** It ignores term frequency and document length, as the book
  predicts (IIR 11.4).
- **Dirichlet smoothing is behind Jelinek-Mercer here.** μ = 2000 is large for Cranfield's
  short abstracts (about 98 tokens after processing).
- **Pseudo-relevance feedback** (top 10 docs, Rocchio) raises P@10 (0.238 → 0.247) and leaves
  MAP about the same. Assuming the top 10 are relevant adds some wrong words.

Index statistics (`python cli.py stats --corpus cranfield`):
- 1400 documents, 4773 distinct terms
- Heaps' law fit M = 20.1 · T^0.47, close to the book's b = 0.49
- variable-byte compression shrinks the positional index to about 26% of the JSON file

## Project layout

```
tokenizer.py porter.py           text processing (ch. 2)
indexer.py spimi.py              positional index, SPIMI (ch. 1, 2, 4)
compression.py                   gaps, VB and γ codes, Heaps/Zipf (ch. 5)
search.py boolean.py             merges, phrase, proximity, Boolean parser (ch. 1, 2)
tolerant.py                      wildcards, spelling, Soundex (ch. 3)
ranking.py                       7 rankings, top-K, champion lists (ch. 6, 7, 11, 12)
feedback.py                      Rocchio, pseudo-relevance feedback (ch. 9)
evaluation.py cranfield.py       measures and the Cranfield loader (ch. 8)
classify.py cluster.py lsi.py    classification, clustering, LSI (ch. 13–18)
web.py                           crawler, MinHash, PageRank, HITS (ch. 19–21)
cli.py                           command line
api.py server.py web/            web app
docs/  data/classify/  data/web/ sample data
tests/                           281 tests
design/                          design notes and plans
```

## Tests

```bash
python -m pytest
```

There are 281 tests. Most expected values come from the book's own worked examples:
- the Porter stemmer examples
- VB and γ codes (Tables 5.4 and 5.5)
- kappa (Table 8.2)
- the Naive Bayes "China" example (Table 13.1)
- mutual information for export/poultry
- purity and Rand index (Figure 16.4)
- the ship/boat LSI matrix (Example 18.4)
- PageRank (Example 21.1)

The web app has its own tests for the JSON functions and the server, including bad queries,
unknown endpoints and attempts to read files outside `web/`.

## Known limits

- The web app is for running on your own computer, not for the public internet.
- "Did you mean" only appears when a query finds nothing, and it suggests stemmed forms
  (e.g. *librari*).
- Phrase and proximity positions are counted after stop words are removed.
- Wildcards support `*` but not `?`.
- BM25 uses the Lucene form of idf, `log(1 + (N − df + 0.5) / (df + 0.5))`, which never goes
  negative.
