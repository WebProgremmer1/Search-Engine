# Design: web frontend ("the lab")

Approved 2026-12-30. Purpose: let the user see every part of the engine working on real data.

## Approach
Local web app, Python standard library only (`http.server`), one HTML page with plain JS/CSS,
no build step. Rejected: FastAPI/React (new dependencies for a learning project) and a static
published page (could not run the real Python code).

## Pieces
- `api.py` – pure functions returning JSON-ready dicts (testable without a server). Indexes are
  built once per (corpus, stem+stop) and kept in memory.
- `server.py` – `python server.py [--port 8000]`; serves `web/` and `/api/<name>?…`.
- `web/index.html`, `web/app.js`, `web/style.css`.

Endpoints: `search`, `compare`, `term`, `wildcard`, `spell`, `evaluation`, `query_detail`,
`classify`, `cluster`, `web`. Snippets are sent as segments `[{text, hit}]` so the page never
inserts document text as HTML.

## Look
- Subject: a study lab for an IR engine. The one bold element is the **query pipeline strip**:
  each query word shown going raw → stop word struck out → stem → document frequency.
- Colours: page `#F3F5F7`, ink `#1B2430`, graphite `#5B6573`, rule `#D9DEE5`,
  highlighter `#FFE066` (matched words, like a marker on paper), indigo `#2F3BA2` (links, active tab).
- Type: Charter / Iowan serif for document text and headings; system sans for controls;
  monospace only for positions and byte codes (real data).
- Layout: left rail of tabs, each with its book chapters; content left-aligned, ≤ 80ch text.
- Sentence case everywhere, no all-caps labels; charts as inline SVG drawn by JS.
