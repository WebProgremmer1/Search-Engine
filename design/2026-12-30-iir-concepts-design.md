# Design: covering *Introduction to Information Retrieval* in the search engine

Approved 2026-12-30. No deadline; go wide (a small, correct, tested version of each chapter).

## Intent
A learning / portfolio project: every major idea of the IIR book (Manning, Raghavan, Schütze)
is implemented from scratch, tested, measured where measurable, and mapped chapter → file in the README.
Clarity of the code matters more than speed or UI.

## Goals
- One CLI (`python cli.py <command>`) that exposes each concept.
- Pure Python; `numpy` only for LSI (ch18). No `ir_datasets` – Cranfield files are parsed directly.
- pytest tests for each module, worked out by hand on tiny corpora (existing style).
- Measured comparison of ranking methods on Cranfield (P@10, MAP, nDCG@10).
- README: chapter table, usage, benchmark table.
- Git history: one commit per chapter group; pushed to github.com/WebProgremmer1/Search-Engine only when the user says.

## Non-goals
Web UI, real internet crawling, embeddings, production performance.

## Anti-goals
Using libraries that hide the concept (e.g. nltk's stemmer, sklearn's k-means). Breaking the existing tests' intent.

## Approaches considered
1. **Wide, one module per chapter group (chosen)** – each concept small but real, all reachable from the CLI.
2. Deep – fewer chapters, each optimised and benchmarked at scale. Rejected: user wants breadth.
3. Notebook per chapter (like CS276 PA1). Rejected: existing project is a tested module codebase.

## Chapter → module map
| Ch | Concept | Module |
|----|---------|--------|
| 1 | Boolean retrieval, postings merge (intersect/union/NOT), query parser (`"phrase"`, AND/OR/NOT, `-word`) | `boolean.py` |
| 2 | Tokenization (Unicode/Cyrillic), stop words, hand-written Porter stemmer, positional index, phrase & proximity (`/k`) queries, skip pointers | `tokenizer.py`, `porter.py`, `indexer.py`, `boolean.py` |
| 3 | Wildcards (k-gram index), edit distance, k-gram/Jaccard spelling correction ("did you mean"), Soundex | `tolerant.py` |
| 4 | SPIMI block indexing + multiway merge | `spimi.py` |
| 5 | Gap + variable-byte and γ codes, dictionary-as-a-string, binary index file, Heaps & Zipf stats | `compression.py` |
| 6 | tf-idf weighting variants, vector space model, cosine (lnc.ltc) | `ranking.py` |
| 7 | Heap top-K, champion lists, (tiered) inexact retrieval | `ranking.py` |
| 8 | P, R, F, P@k, R-precision, AP/MAP, 11-point interpolated P, nDCG, kappa | `evaluation.py`, `cranfield.py` |
| 9 | Rocchio relevance feedback, pseudo-relevance feedback | `feedback.py` |
| 11 | BIM RSV, BM25 (existing) | `ranking.py` |
| 12 | Query-likelihood LM: Jelinek-Mercer and Dirichlet smoothing | `ranking.py` |
| 13 | Multinomial Naive Bayes, feature selection (mutual information) | `classify.py` |
| 14 | Rocchio and kNN classification | `classify.py` |
| 16 | k-means, purity / RI evaluation | `cluster.py` |
| 17 | HAC (single / complete / average link) | `cluster.py` |
| 18 | LSI via SVD (numpy), query folding | `lsi.py` |
| 19 | Shingling + MinHash near-duplicate detection | `web.py` |
| 20 | Crawler over a local HTML site: frontier, robots.txt, URL dedup | `web.py` |
| 21 | PageRank (power iteration, teleport), HITS | `web.py` |

Chapters 10 (XML retrieval) and 15 (SVMs) are skipped.

## Data
- `docs/*.txt` – the existing tiny corpus (kept).
- `data/cranfield/` – Cranfield collection (1400 docs, 225 queries, qrels), downloaded once with user permission.
- `data/classify/<label>/*.txt` – small hand-written labeled corpus for ch13/14/16.
- `data/web/*.html` – small linked HTML site for ch19–21.

## Decisions left to the builder
Exact CLI flags, file formats of the binary index, default parameters (k1, b, λ, μ, Rocchio α/β/γ).
