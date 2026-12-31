# Web frontend implementation plan

**Spec:** `design/2026-12-30-web-frontend-design.md`. Stdlib only; reuse existing modules.

## Review Focus
1. Query text with `<script>` → shown as text, never executed (segments, `textContent`).
2. Cranfield missing → evaluation tab says how to download, no crash (`available: false`).
3. Bad Boolean query → `{error}` shown in the page, HTTP 200 JSON, not a 500.
4. Unknown endpoint / bad parameter → JSON error with status 400/404.
5. Empty query → empty results, no exception.

### Task 1: `api.py` + `tests/test_api.py`
- `search(q, corpus="docs", rank="bm25", stem=True, feedback=False, k=10) -> dict` keys:
  `results[{doc, title, score, segments}]`, `pipeline[{raw, stop, stem, df}]`, `tree`, `expanded`,
  `did_you_mean`, `error`, `count`, `ms`.
- `compare(q, corpus, stem) -> {method: [doc names]}`; `term(word, corpus, stem)`;
  `wildcard(pattern, corpus)`; `spell(word, corpus)`; `evaluation()`; `query_detail(qid, rank)`;
  `classify(text)`; `cluster(k)`; `web()`.
- Tests: hit segments mark "python"; `<script>` stays plain text; bad Boolean gives `error`;
  term postings for "python" in sample docs; web graph has 5 nodes and blocked `private.html`.

### Task 2: `server.py` + `tests/test_server.py`
- `make_server(port) -> ThreadingHTTPServer`; `/` → index.html; `/api/search?q=…` → JSON; unknown → 404 JSON.
- Test: start on port 0 in a thread, fetch `/api/search?q=python`, `/`, `/api/nope`.

### Task 3: `web/` page — five tabs (Search, Index, Evaluation, Classify & cluster, Web).
### Task 4: check every tab in the browser pane; screenshots; fix.
### Task 5: README section, commit, push branch.
