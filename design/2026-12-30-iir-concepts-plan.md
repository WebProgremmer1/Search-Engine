# IIR Concepts Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a small, tested version of each IIR chapter (1–9, 11–14, 16–21) in the existing search engine, reachable from one CLI.

**Architecture:** Flat modules next to the existing `tokenizer.py / indexer.py / ranking.py / search.py / cli.py`. Everything shares the `SearchIndex` dataclass, which becomes a positional index. Each task adds one module + one test file + one CLI subcommand.

**Tech Stack:** Python 3.13, pytest, ruff; numpy (LSI only). No other dependencies.

**Spec:** `design/2026-12-30-iir-concepts-design.md`

## Global Constraints
- Pure Python; `numpy` only in `lsi.py`. No nltk / sklearn / ir_datasets.
- Concept code written by hand (Porter stemmer, k-means, PageRank, codecs…).
- Existing tests keep their intent; only the strict xfail for Cyrillic is removed once it passes.
- Documents and queries go through the same analyzer (`idx.analyze`).
- One commit per task; push to `origin` only when the user says.
- Tests use tiny hand-checkable corpora (style of `tests/conftest.py`).

## Review Focus
1. Empty query / query of only stop words → no results, no crash (Task 2, 8 tests).
2. Query term not in vocabulary → ignored by rankers, suggested by "did you mean" (Task 5, 8).
3. Index built with stemming queried without it → impossible: analyzer flags saved in the index file (Task 3 test).
4. Malformed boolean query (`cat AND`, unbalanced parens/quotes) → `QueryError` with a message, CLI prints it (Task 4).
5. Division by zero on empty corpus / doc of only stop words (length 0) → scores stay finite (Task 8).

---

### Task 1: Git setup
- [ ] `git init` in `search/`, add remote `origin = https://github.com/WebProgremmer1/Search-Engine.git`, fetch, create branch `iir-concepts` from `origin/main`.
- [ ] Add `.gitignore`: `__pycache__/ .pytest_cache/ index.json index.bin data/cranfield/ .DS_Store Hack/`.
- [ ] Remove `main.py` (superseded by the modules), commit existing modules + tests: "Split main.py into modules, add tests".

### Task 2: Ch2 text processing
**Files:** Modify `tokenizer.py`; Create `porter.py`, `tests/test_porter.py`; Modify `tests/test_tokenizer.py`.
**Produces:** `tokenize(text) -> list[str]` (Unicode letters/digits, lowercase); `STOP_WORDS: frozenset`; `porter.stem(word) -> str`; `analyze(text, stem=False, stop=False) -> list[str]`.
- [ ] Tests: `stem` on `caresses→caress, ponies→poni, cats→cat, relational→relat, conditional→condit, generalization→gener, hopping→hop, agreed→agre, happy→happi, motoring→motor, sky→sky`; `analyze("The cats are running", stem=True, stop=True) == ["cat", "run"]`; `analyze("the a", stop=True) == []`; Cyrillic test passes (remove xfail).
- [ ] Implement Porter (1980) steps 1a–5b; tokenizer regex `[^\W_]+`.
- [ ] pytest green; commit "Ch2: Unicode tokenizer, stop words, Porter stemmer".

### Task 3: Ch2 positional index
**Files:** Modify `indexer.py`, `search.py`, tests.
**Produces:** `SearchIndex.positions: dict[str, dict[int, list[int]]]`; `idx.stem, idx.stop: bool`; `idx.analyze(text)`; `index` and `term_counts` derived from positions (same shapes as today); `build_index(folder, stem=False, stop=False)`; `build_index_from_texts(dict[name,text], stem, stop)`; `phrase_search` via positions (never opens files); `proximity_search(idx, w1, w2, k) -> list[int]` (book Fig. 2.12 POSITIONALINTERSECT); `intersect_with_skips(p1, p2) -> list[int]` (√L skips).
- [ ] Tests: `idx.positions["cat"] == {0: [0], 1: [0, 1]}`; phrase works after deleting the doc files; `proximity_search(idx,"cat","fish",1) == [1]`; skips give same result as plain intersect on random lists; save/load keeps `stem/stop`.
- [ ] Commit "Ch2: positional index, phrase/proximity, skip pointers".

### Task 4: Ch1 Boolean query language
**Files:** Create `boolean.py`, `tests/test_boolean.py`.
**Produces:** `intersect(p1,p2)`, `union(p1,p2)`, `and_not(p1,p2)` two-pointer merges over sorted lists; `parse(query: str) -> Node`; `run(idx, query: str) -> list[int]`; `QueryError`.
Grammar: `or := and ("OR" and)*`, `and := unary (["AND"] unary)*`, `unary := ("NOT"|"-") unary | atom`, `atom := term | "phrase words" | term /k term | ( or )`. Operators uppercase only.
- [ ] Tests on tiny corpus: `run("cat AND NOT fish") == [0]`, `run("dog OR bird") == [0,2]`, `run("cat -dog") == [1]`, `run('"cat dog"') == [0]`, `run("(dog OR fish) cat") == [0,1]`, `run("cat /1 fish") == [1]`, `run("cat AND")` raises `QueryError`.
- [ ] Commit "Ch1: postings merges and Boolean query parser".

### Task 5: Ch3 tolerant retrieval
**Files:** Create `tolerant.py`, tests.
**Produces:** `KGramIndex(vocab, k=2)` with `.terms_for(kgram)`; `wildcard(kgi, pattern) -> list[str]` (k-grams with `$` boundary + post-filter with fnmatch); `edit_distance(a,b) -> int`; `jaccard(a,b,k=2)`; `suggest(kgi, word, max_dist=2) -> list[str]`; `soundex(name) -> str`.
- [ ] Tests: `edit_distance("cat","cut")==1`, `("kitten","sitting")==3`; `wildcard(["red","retrieval","read"],"re*d")==["read","red"]`; `suggest` of `"pythn"` returns `"python"`; `soundex("Herman")=="H655"`, `soundex("Robert")=="R163"`.
- [ ] Commit "Ch3: wildcard k-gram index, spelling correction, Soundex".

### Task 6: Ch4 SPIMI
**Files:** Create `spimi.py`, tests.
**Produces:** `spimi_index(docs: dict[int,list[str]], block_dir, max_postings) -> list[Path]` (one sorted JSON-lines block per memory fill); `merge_blocks(paths) -> dict[str, dict[int, list[int]]]` (heap multiway merge).
- [ ] Test: with `max_postings=2` → ≥2 blocks, merged result == `build_index_from_texts(...).positions`.
- [ ] Commit "Ch4: SPIMI block indexing with multiway merge".

### Task 7: Ch5 compression
**Files:** Create `compression.py`, tests.
**Produces:** `gaps/ungaps`, `vb_encode(list[int])->bytes`, `vb_decode(bytes)->list[int]`, `gamma_encode(list[int])->str` (bit string), `gamma_decode`, `save_compressed(idx, path)`, `load_compressed(path) -> SearchIndex` (dictionary-as-a-string + VB postings/positions), `heaps_points(idx)`, `zipf_table(idx)`.
- [ ] Tests (book values): `vb_encode([824]) == bytes([0b00000110, 0b10111000])`, `vb_encode([5]) == bytes([0b10000101])`; `gamma_encode([13]) == "1110101"`, `gamma_encode([1]) == "0"`; round-trips; compressed save/load equals JSON index; file smaller than JSON on Cranfield-size sample.
- [ ] Commit "Ch5: VB and gamma codes, compressed index file, Heaps/Zipf".

### Task 8: Ch6/7/11/12 ranking
**Files:** Modify `ranking.py`, tests.
**Produces (added to `SCORERS` / `rank(idx, words, method, k=None)`):** `cosine` (lnc.ltc, doc norms precomputed), `bim` (RSV with ½ smoothing), `lm_jm` (λ=0.5), `lm_dir` (μ=2000); `top_k(scores, k)` via `heapq.nlargest`; `champion_lists(idx, r)` and `rank(..., champions=r)`.
- [ ] Tests: cosine of doc identical to query is highest and ≤1; LM scores are log-probabilities (<0) and doc containing term beats one not; `top_k` equals sorted slice; champion ranking returns subset; empty query and length-0 doc give `[]` / finite scores.
- [ ] Commit "Ch6/7/11/12: cosine VSM, BIM, query-likelihood LMs, top-K, champion lists".

### Task 9: Ch8 evaluation + Cranfield
**Files:** Create `evaluation.py`, `cranfield.py`, tests.
**Produces:** `precision, recall, f_measure, precision_at_k, r_precision, average_precision, mean_ap, ndcg_at_k, interpolated_11pt, kappa`; `cranfield.load(dir) -> (docs: dict[int,str], queries: dict[int,str], qrels: dict[int, dict[int,int]])` parsing `cran.all.1400`, `cran.qry` (queries renumbered 1..225), `cranqrel` (grade = 5 − relevance code, codes −1 → 4 treated as rel); `evaluate(idx, queries, qrels, method) -> dict[str,float]`.
- [ ] Tests: AP of ranking `[R,N,R]` with 2 relevant = (1+2/3)/2; nDCG of ideal ranking = 1; kappa on book example (Table 8.2) = 0.776 ± 0.001.
- [ ] Download Cranfield (`cran.tar.gz`, ir.dcs.gla.ac.uk) into `data/cranfield/` — needs user OK.
- [ ] Commit "Ch8: evaluation metrics and Cranfield benchmark".

### Task 10: Ch9 relevance feedback
**Files:** Create `feedback.py`, tests. **Produces:** `doc_vector(idx, docID) -> dict[str,float]` (tf-idf, normalized), `rocchio(q, rel, nonrel, α=1, β=0.75, γ=0.15) -> dict`, `expand_query(idx, words, rel_ids, n_terms=10)`, `pseudo_feedback(idx, words, k=10, method="bm25")`.
- [ ] Tests: rocchio moves toward relevant centroid and drops negative weights; PRF query contains original terms. Report MAP with/without PRF in README.
- [ ] Commit "Ch9: Rocchio and pseudo-relevance feedback".

### Task 11: Ch13/14 classification
**Files:** Create `classify.py`, `data/classify/{sport,tech,food}/*.txt` (~8 each), tests.
**Produces:** `NaiveBayes().fit(docs: list[list[str]], labels).predict(tokens)` (add-one smoothing, log space); `mutual_information(docs, labels, term, cls)`, `select_features(..., k)`; `RocchioClassifier`, `KNNClassifier(k=3)` with cosine.
- [ ] Tests: book Table 13.1 China example → NB predicts `china` for doc 5 (P≈0.0003 vs 0.0001); classifiers ≥ 80% leave-one-out accuracy on `data/classify`.
- [ ] Commit "Ch13/14: Naive Bayes, feature selection, Rocchio and kNN".

### Task 12: Ch16/17 clustering
**Files:** Create `cluster.py`, tests. **Produces:** `kmeans(vectors, k, seed=0, iters=50) -> list[int]`; `hac(vectors, link="single"|"complete"|"average") -> list[(a,b,sim)]` merges, `cut(merges, n, k)`; `purity(labels, gold)`, `rand_index(labels, gold)`.
- [ ] Tests: two well-separated 2-D blobs split correctly; book purity example (Fig 16.4) = 0.71 ± 0.01.
- [ ] Commit "Ch16/17: k-means and hierarchical clustering".

### Task 13: Ch18 LSI
**Files:** Create `lsi.py`, tests. **Produces:** `LSI(idx, k).search(words) -> list[(docID, score)]` via numpy SVD, query folding `q_k = Σ_k⁻¹ U_kᵀ q`.
- [ ] Test: book Fig 18.x ship/boat example — doc with `boat` scores > 0 for query `ship` with k=2.
- [ ] Commit "Ch18: latent semantic indexing".

### Task 14: Ch19–21 web
**Files:** Create `web.py`, `data/web/*.html` (~8 linked pages, incl. one near-duplicate and `robots.txt` disallowing one page), tests.
**Produces:** `shingles(tokens, k=4) -> set`, `minhash_signature(shingles, n=100, seed)`, `estimate_jaccard(sig1,sig2)`, `near_duplicates(docs, threshold=0.8)`; `crawl(start: Path, max_pages) -> dict[url, list[url]]` (BFS frontier, robots.txt, dedup, link extraction with `html.parser`); `pagerank(graph, alpha=0.15, tol=1e-8) -> dict`, `hits(graph) -> (hubs, auths)`.
- [ ] Tests: identical texts → estimate 1.0; disallowed page not crawled; PageRank sums to 1; PageRank of a 3-node graph matches a hand-computed power iteration (±1e-6); HITS authority of the most-linked page is highest.
- [ ] Commit "Ch19-21: MinHash near-duplicates, crawler, PageRank, HITS".

### Task 15: CLI + README
**Files:** Rewrite `cli.py` (argparse subcommands), Create `README.md`.
Commands: `index [--corpus docs|cranfield] [--stem] [--stop] [--compressed]`, `search QUERY [--rank …] [--k 10] [--feedback]` (boolean syntax when the query has operators/quotes; "did you mean" when 0 hits), `wildcard PATTERN`, `evaluate [--methods …] [--stem]`, `stats`, `classify`, `cluster`, `lsi QUERY`, `web`, `repl` (old interactive loop).
- [ ] Smoke test each command; tests for argument parsing of `search`.
- [ ] README: chapter→module table, usage, benchmark table filled from `evaluate`.
- [ ] Commit "CLI subcommands and README".
