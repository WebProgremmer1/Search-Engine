// Search engine lab: plain JavaScript, no libraries.
// All document text is inserted with textContent, never innerHTML.

const $ = (sel) => document.querySelector(sel);

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "style") node.setAttribute("style", value);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of [].concat(children)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

const SVG = "http://www.w3.org/2000/svg";
function svg(tag, attrs = {}, children = []) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "text") node.textContent = v; else node.setAttribute(k, v);
  }
  for (const child of [].concat(children)) if (child) node.append(child);
  return node;
}

async function api(name, params = {}) {
  const query = new URLSearchParams(params).toString();
  const response = await fetch(`/api/${name}?${query}`);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

function fmt(x, digits = 3) { return Number(x).toFixed(digits); }
function show(target, ...nodes) { target.replaceChildren(...nodes.filter(Boolean)); }
function errorBox(message) { return el("div", { class: "notice error", text: message }); }

let INFO = { rankings: [], cranfield: false };
const RANK_NAME = (id) => (INFO.rankings.find((r) => r.id === id) || { name: id }).name;

/* ---------------- tabs ---------------- */
const loaded = {};
function openTab(name) {
  document.querySelectorAll(".rail [role=tab]").forEach((b) =>
    b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  document.querySelectorAll(".tab").forEach((t) => { t.hidden = t.id !== `tab-${name}`; });
  history.replaceState(null, "", `#${name}`);
  if (!loaded[name]) { loaded[name] = true; (TAB_INIT[name] || (() => {}))(); }
}
document.querySelectorAll(".rail [role=tab]").forEach((b) =>
  b.addEventListener("click", () => openTab(b.dataset.tab)));

/* ---------------- search ---------------- */
const EXAMPLES = {
  docs: ["python", '"machine learning"', "python -book", "learn /3 fun", "library OR book", "pythn"],
  cranfield: ["boundary layer", "supersonic flow over a wing", '"heat transfer" -laminar', "shok wave"],
};

function corpus() { return document.querySelector("input[name=corpus]:checked").value; }

function renderExamples() {
  const list = EXAMPLES[corpus()];
  show($("#search-examples"), el("span", { text: "Examples:" }),
    ...list.map((q) => el("button", { type: "button", text: q, onclick: () => { $("#q").value = q; runSearch(); } })));
}

function renderPipeline(steps, boolean) {
  if (!steps.length) return show($("#pipeline"));
  const tokens = steps.map((s) => {
    if (s.stop) return el("div", { class: "token stop", title: "Stop word: removed" }, [
      el("span", { class: "raw", text: s.raw }), el("span", { class: "df", text: "stop word" })]);
    const changed = s.stem !== s.raw;
    return el("div", { class: `token${s.df ? "" : " unknown"}${s.excluded ? " excluded" : ""}`, title: s.excluded ? "Excluded: results must not contain it" : null }, [
      changed ? el("span", { class: "raw", text: s.raw }) : null,
      changed ? el("span", { class: "arrow", text: " → " }) : null,
      el("span", { class: "stem", text: s.stem }),
      el("span", { class: "df", text: (s.excluded ? "excluded, " : "") + (s.df ? `in ${s.df} document${s.df > 1 ? "s" : ""}` : "not in the index") }),
    ]);
  });
  show($("#pipeline"), el("span", { class: "caption",
    text: boolean ? "Query words after the same processing as the documents (operators set aside)"
                  : "Your query after the same processing as the documents" }), ...tokens);
}

function renderTree(node) {
  const [kind, ...rest] = node;
  if (kind === "term") return el("li", {}, [el("span", { class: "leaf", text: rest[0] })]);
  if (kind === "phrase") return el("li", {}, [el("span", { class: "op", text: "phrase " }), el("span", { class: "leaf", text: `"${rest[0]}"` })]);
  if (kind === "near") return el("li", {}, [el("span", { class: "leaf", text: rest[0] }),
    el("span", { class: "op", text: ` within ${rest[2]} words of ` }), el("span", { class: "leaf", text: rest[1] })]);
  return el("li", {}, [el("span", { class: "op", text: kind.toUpperCase() }), el("ul", {}, rest.map(renderTree))]);
}

function snippet(segments) {
  return el("p", { class: "snippet" }, segments.map((s) => (s.hit ? el("mark", { text: s.text }) : s.text)));
}

async function runSearch(event) {
  if (event) event.preventDefault();
  const q = $("#q").value;
  const params = { q, corpus: corpus(), rank: $("#rank").value, stem: $("#stem").checked ? 1 : 0,
    feedback: $("#feedback").checked ? 1 : 0, k: 10 };
  history.replaceState(null, "", `#search`);
  if (!q.trim()) { show($("#pipeline")); show($("#search-meta")); show($("#search-out")); return; }
  try {
    if ($("#compare").checked) return await runCompare(params);
    const r = await api("search", params);
    renderPipeline(r.pipeline, r.boolean);
    const out = [];
    if (r.error) out.push(errorBox(`That Boolean query can't be read: ${r.error}. Operators are AND, OR, NOT in capitals, "quotes" for phrases, -word to exclude, word /3 word for nearness.`));
    if (r.tree) out.push(el("details", { class: "tree", open: true }, [
      el("summary", { text: "How the Boolean query was understood (chapter 1)" }), el("ul", {}, [renderTree(r.tree)])]));
    if (r.expanded && r.expanded.length) {
      const max = r.expanded[0].weight;
      out.push(el("div", {}, [el("div", { class: "meta", text: "Query expanded with Rocchio from the top 3 documents (chapter 9):" }),
        el("div", { class: "expanded" }, r.expanded.map((t) => el("span", { class: "chip weight", style: `--w:${Math.round((100 * t.weight) / max)}%` },
          [el("b", { text: t.term }), ` ${fmt(t.weight, 2)}`])))]));
    }
    if (!r.results.length && !r.error) {
      out.push(el("div", { class: "notice" }, r.did_you_mean
        ? ["No document contains that. Did you mean ", el("button", { class: "linklike", type: "button", text: r.did_you_mean,
            onclick: () => { $("#q").value = r.did_you_mean; runSearch(); } }), "? (edit distance and k-gram overlap, chapter 3)"]
        : ["No document matches. Try fewer words, or turn on stemming."]));
    }
    show($("#search-meta"), r.results.length ? el("span", {}, [el("b", { text: r.count }),
      ` matching document${r.count === 1 ? "" : "s"} in ${fmt(r.ms, 1)} ms, ranked by ${RANK_NAME(params.rank)}${params.feedback && !r.boolean ? " after feedback" : ""}`]) : null);
    const top = Math.max(...r.results.map((x) => Math.abs(x.score)), 1e-9);
    const isLM = params.rank.startsWith("lm_") && !params.feedback;
    const minScore = Math.min(...r.results.map((x) => x.score));
    out.push(el("ol", { class: "results" }, r.results.map((x) => {
      const share = isLM ? (x.score - minScore + 1) / (top - minScore + 1) : Math.max(0, x.score) / top;
      return el("li", { class: "result" }, [
        el("div", { class: "result-head" }, [el("span", { class: "result-title", text: x.title }),
          el("span", { class: "score", text: `${isLM ? "log P(q|d)" : "score"} ${fmt(x.score)}` })]),
        snippet(x.segments),
        el("div", { class: "scorebar", "aria-hidden": "true" }, [el("i", { style: `width:${Math.max(3, Math.round(share * 100))}%` })]),
      ]);
    })));
    show($("#search-out"), ...out);
  } catch (error) { show($("#search-out"), errorBox(error.message)); }
}

async function runCompare(params) {
  const [r, c] = await Promise.all([api("search", { ...params, feedback: 0 }), api("compare", params)]);
  renderPipeline(r.pipeline, r.boolean);
  show($("#search-meta"), el("span", { text: "Top 10 from every ranking. Highlighted: documents the BM25 top 10 also has." }));
  const bm25 = new Set(c.bm25.map((x) => x.doc));
  show($("#search-out"), el("div", { class: "compare" }, INFO.rankings.map((rank) =>
    el("div", { class: "col" }, [el("h4", { text: rank.name }),
      c[rank.id].length ? el("ol", {}, c[rank.id].map((x) => el("li", { class: rank.id !== "bm25" && bm25.has(x.doc) ? "same" : "", title: x.title, text: params.corpus === "docs" ? x.doc : `${x.doc}: ${x.title.slice(0, 28)}…` })))
        : el("p", { class: "hint", text: "No results" })]))));
}

function initSearch() {
  $("#search-form").addEventListener("submit", runSearch);
  for (const id of ["#rank", "#stem", "#feedback", "#compare"]) $(id).addEventListener("change", () => runSearch());
  document.querySelectorAll("input[name=corpus]").forEach((r) => r.addEventListener("change", () => {
    if (r.value === "cranfield" && !INFO.cranfield) {
      show($("#search-out"), errorBox("Cranfield is not downloaded yet. Put cran.all.1400, cran.qry and cranqrel in data/cranfield (see the README)."));
      document.querySelector("input[name=corpus][value=docs]").checked = true;
      return;
    }
    renderExamples();
    $("#q").value = EXAMPLES[corpus()][0];
    runSearch();
  }));
  renderExamples();
  $("#q").value = "python";
  runSearch();
}

/* ---------------- index ---------------- */
function icorpus() { return document.querySelector("input[name=icorpus]:checked").value; }

async function lookupTerm(event) {
  if (event) event.preventDefault();
  try {
    const t = await api("term", { word: $("#term").value, corpus: icorpus() });
    if (t.stop_word) return show($("#term-out"), el("p", { text: `“${t.input}” is a stop word, so the index does not store it (chapter 2.2.2).` }));
    if (!t.df) return show($("#term-out"), el("p", { text: `“${t.stem}” is not in the index.` }));
    const rows = t.postings.map((p) => el("tr", {}, [el("td", { text: p.doc }), el("td", { class: "num", text: p.positions.length }),
      el("td", { class: "positions", text: p.positions.join(", ") })]));
    const max = Math.max(t.raw_bytes, t.vb_bytes);
    show($("#term-out"),
      el("h4", {}, [`Postings list for `, el("mark", { text: t.stem }), t.stem !== t.input.toLowerCase() ? ` (from “${t.input}”, Porter stemmer)` : ""]),
      el("div", { class: "stats" }, [
        el("div", { class: "stat" }, [el("b", { text: t.df }), el("span", { text: "document frequency" })]),
        el("div", { class: "stat" }, [el("b", { text: t.cf }), el("span", { text: "occurrences" })]),
        el("div", { class: "stat" }, [el("b", { text: fmt(t.idf, 2) }), el("span", { text: `idf = log(${t.N} / ${t.df})` })]),
      ]),
      el("table", {}, [el("thead", {}, el("tr", {}, [el("th", { text: "Document" }), el("th", { class: "num", text: "tf" }), el("th", { text: "Positions (chapter 2.4)" })])),
        el("tbody", {}, rows)]),
      t.more ? el("p", { class: "hint", text: `…and ${t.more} more documents.` }) : null,
      el("h4", { style: "margin-top:1rem", text: "Compressed (chapter 5)" }),
      el("p", { class: "hint", text: `DocIDs are stored as gaps: ${t.gaps.slice(0, 12).join(", ")}${t.gaps.length > 12 ? ", …" : ""}` }),
      el("div", {}, [el("span", { class: "hint", text: "Variable byte codes of the first gaps (high bit 1 = last byte):" }),
        el("div", { class: "bits" }, t.vb_hex.map((b) => el("span", {}, [el("b", { text: b[0] }), b.slice(1)])))]),
      el("div", { style: "margin-top:.4rem" }, [el("span", { class: "hint", text: "γ codes of the same gaps + 1:" }),
        el("div", { class: "bits" }, t.gamma.map((g) => el("span", { text: g })))]),
      el("div", { class: "sizebar" }, [
        el("span", { text: `4-byte integers ${t.raw_bytes} B` }), el("i", { style: `width:${(100 * t.raw_bytes) / max}%` }),
        el("span", { text: `Variable byte ${t.vb_bytes} B` }), el("i", { class: "vb", style: `width:${(100 * t.vb_bytes) / max}%` }),
      ]));
  } catch (error) { show($("#term-out"), errorBox(error.message)); }
}

async function runWildcard(event) {
  if (event) event.preventDefault();
  const w = await api("wildcard", { pattern: $("#wild").value, corpus: icorpus() });
  show($("#wild-out"), el("h4", { text: `${w.total} term${w.total === 1 ? "" : "s"} match ${w.pattern}` }),
    el("div", { class: "expanded" }, w.matches.map((m) => el("button", { class: "chip", type: "button", title: `in ${m.df} documents`,
      onclick: () => { $("#term").value = m.term; lookupTerm(); } }, [el("b", { text: m.term }), ` ${m.df}`]))),
    el("p", { class: "hint", text: "Found by intersecting bigrams like $l, le, ea, then checking the pattern. Click a term to see its postings." }));
}

async function runSpell(event) {
  if (event) event.preventDefault();
  const s = await api("spell", { word: $("#spell").value, corpus: icorpus() });
  show($("#spell-out"), el("h4", { text: `Did you mean…` }),
    s.suggestions.length ? el("div", { class: "expanded" }, s.suggestions.map((t) => el("span", { class: "chip" }, [el("b", { text: t })])))
      : el("p", { class: "hint", text: "Nothing within 2 edits." }),
    el("p", {}, ["Soundex code ", el("code", { text: s.soundex || "—" }), s.sounds_like.length ? `: sounds like ${s.sounds_like.join(", ")}` : ""]));
}

function initIndex() {
  $("#term-form").addEventListener("submit", lookupTerm);
  $("#wild-form").addEventListener("submit", runWildcard);
  $("#spell-form").addEventListener("submit", runSpell);
  document.querySelectorAll("input[name=icorpus]").forEach((r) => r.addEventListener("change", () => {
    if (r.value === "cranfield" && !INFO.cranfield) {
      document.querySelector("input[name=icorpus][value=docs]").checked = true;
      return show($("#term-out"), errorBox("Cranfield is not downloaded yet (see the README)."));
    }
    if (r.value === "cranfield") { $("#term").value = "turbulence"; $("#wild").value = "super*"; $("#spell").value = "presure"; }
    else { $("#term").value = "python"; $("#wild").value = "lea*"; $("#spell").value = "pyton"; }
    lookupTerm(); runWildcard(); runSpell();
  }));
  lookupTerm(); runWildcard(); runSpell();
}

/* ---------------- evaluation ---------------- */
const METRICS = [["P@10", "Precision at 10"], ["R-prec", "R-precision"], ["MAP", "Mean average precision"], ["nDCG@10", "nDCG at 10"]];

function barChart(rows) {
  const methods = [...new Set(rows.map((r) => r.method))];
  const width = 760, rowH = 34, left = 210, height = methods.length * rowH + 40;
  const max = Math.max(...rows.map((r) => r.MAP));
  const x = (v) => left + (v / max) * (width - left - 60);
  const g = svg("svg", { viewBox: `0 0 ${width} ${height}`, width: "100%", role: "img", "aria-label": "Mean average precision of each ranking, with and without stemming" });
  methods.forEach((m, i) => {
    const y = 20 + i * rowH;
    const name = m === "bm25+PRF" ? "BM25 + feedback" : RANK_NAME(m);
    g.append(svg("text", { x: left - 10, y: y + 15, "text-anchor": "end", class: "node-label", text: name }));
    for (const [stem, dy, color] of [[true, 0, "#2F3BA2"], [false, 13, "#A4ACB8"]]) {
      const r = rows.find((row) => row.method === m && row.stem === stem);
      if (!r) continue;
      g.append(svg("rect", { x: left, y: y + dy, width: x(r.MAP) - left, height: 11, fill: color, rx: 2 }));
      g.append(svg("text", { x: x(r.MAP) + 6, y: y + dy + 10, text: fmt(r.MAP) }));
    }
  });
  g.append(svg("rect", { x: left, y: height - 14, width: 11, height: 11, fill: "#2F3BA2" }));
  g.append(svg("text", { x: left + 16, y: height - 4, text: "with stemming and stop words" }));
  g.append(svg("rect", { x: left + 220, y: height - 14, width: 11, height: 11, fill: "#A4ACB8" }));
  g.append(svg("text", { x: left + 236, y: height - 4, text: "without" }));
  return g;
}

function curveChart(points) {
  const w = 420, h = 260, l = 40, b = 30, t = 10, r = 10;
  const X = (v) => l + v * (w - l - r), Y = (v) => t + (1 - v) * (h - t - b);
  const g = svg("svg", { viewBox: `0 0 ${w} ${h}`, width: "100%", role: "img", "aria-label": "Interpolated precision-recall curve" });
  for (let i = 0; i <= 10; i += 2) {
    g.append(svg("line", { x1: X(0), x2: X(1), y1: Y(i / 10), y2: Y(i / 10), stroke: "#E4E8EE" }));
    g.append(svg("text", { x: l - 6, y: Y(i / 10) + 4, "text-anchor": "end", text: (i / 10).toFixed(1) }));
    g.append(svg("text", { x: X(i / 10), y: h - b + 16, "text-anchor": "middle", text: (i / 10).toFixed(1) }));
  }
  g.append(svg("text", { x: X(0.5), y: h - 2, "text-anchor": "middle", text: "recall" }));
  g.append(svg("text", { x: 10, y: Y(0.5), transform: `rotate(-90 10 ${Y(0.5)})`, "text-anchor": "middle", text: "precision" }));
  const d = points.map((p, i) => `${i ? "L" : "M"}${X(i / 10)},${Y(p)}`).join(" ");
  g.append(svg("path", { d, fill: "none", stroke: "#2F3BA2", "stroke-width": 2.5 }));
  points.forEach((p, i) => g.append(svg("circle", { cx: X(i / 10), cy: Y(p), r: 3.5, fill: "#2F3BA2" })));
  return g;
}

async function loadQuery() {
  try {
    const d = await api("query_detail", { qid: $("#qid").value, rank: $("#qrank").value });
    show($("#curve"), el("h4", { text: "11-point interpolated precision–recall" }), curveChart(d.curve),
      el("div", { class: "stats" }, [
        el("div", { class: "stat" }, [el("b", { text: fmt(d.ap) }), el("span", { text: "average precision" })]),
        el("div", { class: "stat" }, [el("b", { text: fmt(d.p10, 1) }), el("span", { text: "precision at 10" })]),
        el("div", { class: "stat" }, [el("b", { text: fmt(d.ndcg10) }), el("span", { text: "nDCG at 10" })]),
        el("div", { class: "stat" }, [el("b", { text: d.relevant_total }), el("span", { text: "relevant documents" })]),
      ]));
    const grade = ["", "minor interest", "useful", "highly relevant", "complete answer"];
    show($("#top10"), el("h4", { text: "Top 10, with the judges’ relevance" }),
      el("ol", { class: "results" }, d.top.map((x) => el("li", { class: "result" }, [
        el("div", { class: "result-head" }, [el("span", { text: `${x.doc}. ${x.title}` }),
          el("span", { class: `grade${x.grade ? "" : " no"}`, text: x.grade ? grade[x.grade] : "not relevant" })])]))));
  } catch (error) { show($("#curve"), errorBox(error.message)); }
}

async function initEvaluation() {
  try {
    const e = await api("evaluation");
    if (!e.available) return show($("#eval-out"), errorBox(`Cranfield is not downloaded. Unpack cran.tar.gz from ir.dcs.gla.ac.uk into ${e.path}, then reload.`));
    const best = {};
    for (const [key] of METRICS) best[key] = Math.max(...e.rows.map((r) => r[key]));
    const table = el("table", {}, [
      el("thead", {}, el("tr", {}, [el("th", { text: "Ranking" }), el("th", { text: "Stemming and stop words" }),
        ...METRICS.map(([key, name]) => el("th", { class: "num", title: name, text: key }))])),
      el("tbody", {}, e.rows.map((r) => el("tr", {}, [
        el("td", { text: r.method === "bm25+PRF" ? "BM25 + feedback" : RANK_NAME(r.method) }), el("td", { text: r.stem ? "yes" : "no" }),
        ...METRICS.map(([key]) => el("td", { class: "num", style: r[key] === best[key] ? "font-weight:700" : "", text: fmt(r[key]) }))]))),
    ]);
    show($("#eval-out"), el("div", { class: "panel" }, [el("h4", { text: "Mean average precision" }), barChart(e.rows)]),
      el("details", { class: "panel" }, [el("summary", { text: "All measures (bold = best)" }), table]));
    $("#qid").replaceChildren(...e.queries.map((q) => el("option", { value: q.id, text: `${q.id}. ${q.text.slice(0, 90)}` })));
    $("#qrank").replaceChildren(...INFO.rankings.map((r) => el("option", { value: r.id, text: r.name })));
    $("#eval-query").hidden = false;
    $("#qid").addEventListener("change", loadQuery);
    $("#qrank").addEventListener("change", loadQuery);
    loadQuery();
  } catch (error) { show($("#eval-out"), errorBox(error.message)); }
}

/* ---------------- classify & cluster ---------------- */
async function runClassify(event) {
  if (event) event.preventDefault();
  try {
    const c = await api("classify", { text: $("#ctext").value });
    const probs = Object.entries(c.nb_probability).sort((a, b) => b[1] - a[1]);
    show($("#classify-out"),
      el("div", { class: "panel" }, [el("h4", { text: "Predictions" }),
        ...c.predictions.map((p) => el("div", { class: "prediction" }, [
          el("span", {}, [p.model, el("span", { class: "hint", text: `  ${Math.round(p.accuracy * 100)}% leave-one-out accuracy` })]),
          el("b", { class: `label-${p.label}`, text: p.label })])),
        el("p", { class: "hint", text: `Words used: ${c.tokens.join(", ") || "none"}` }),
        el("h4", { style: "margin-top:1rem", text: "Naive Bayes probability per class" }),
        el("div", { class: "probs" }, probs.flatMap(([cls, p]) => [el("span", { class: `label-${cls}`, text: cls }),
          el("i", { style: `width:${Math.max(1, p * 100)}%` }), el("span", { class: "num", text: `${(p * 100).toFixed(1)}%` })]))]),
      el("div", { class: "panel" }, [el("h4", { text: "Most informative words (mutual information, chapter 13.5)" }),
        ...Object.entries(c.features).map(([cls, words]) => el("p", {}, [el("b", { class: `label-${cls}`, text: `${cls}: ` }), words.join(", ")]))]));
  } catch (error) { show($("#classify-out"), errorBox(error.message)); }
}

async function runCluster(event) {
  if (event) event.preventDefault();
  try {
    const c = await api("cluster", { k: $("#ck").value });
    const colors = ["#1F6F8B", "#6B3FA0", "#9A5B13", "#2E7D4F", "#B3261E", "#5B6573"];
    show($("#cluster-out"),
      el("div", { class: "panel" }, el("table", {}, [
        el("thead", {}, el("tr", {}, [el("th", { text: "Method" }), el("th", { class: "num", text: "Purity" }), el("th", { class: "num", text: "Rand index" })])),
        el("tbody", {}, c.rows.map((r) => el("tr", {}, [el("td", { text: r.method }), el("td", { class: "num", text: fmt(r.purity, 2) }), el("td", { class: "num", text: fmt(r.rand, 2) })])))])),
      el("p", { class: "hint", text: "On these short texts, single and complete link put most of them into one big cluster (chapter 17.2 explains why single link chains). Group average does best." }),
      el("details", { class: "panel" }, [el("summary", { text: "Which text went where (group-average clusters)" }),
        el("table", {}, [el("thead", {}, el("tr", {}, [el("th", { text: "Cluster" }), el("th", { text: "Real label" }), el("th", { text: "Text" })])),
          el("tbody", {}, [...c.assignments].sort((a, b) => a.average - b.average).map((a) => el("tr", {}, [
            el("td", {}, [el("span", { class: "dot", style: `background:${colors[a.average % colors.length]}` }), String(a.average + 1)]),
            el("td", { class: `label-${a.gold}`, text: a.gold }), el("td", { text: a.text })])))])]));
  } catch (error) { show($("#cluster-out"), errorBox(error.message)); }
}

function initClassify() {
  $("#classify-form").addEventListener("submit", runClassify);
  $("#cluster-form").addEventListener("submit", runCluster);
  runClassify(); runCluster();
}

/* ---------------- web ---------------- */
function graphChart(w) {
  const width = 900, height = 380, cx = width / 2, cy = height / 2, R = 140;
  const pos = {};
  w.nodes.forEach((n, i) => {
    const a = (2 * Math.PI * i) / w.nodes.length - Math.PI / 2;
    pos[n.url] = { x: cx + R * Math.cos(a) * 2.1, y: cy + R * Math.sin(a) };
  });
  const maxPR = Math.max(...w.nodes.map((n) => n.pagerank));
  const radius = (n) => 14 + 30 * Math.sqrt(n.pagerank / maxPR);
  const byUrl = Object.fromEntries(w.nodes.map((n) => [n.url, n]));
  const g = svg("svg", { viewBox: `0 0 ${width} ${height}`, width: "100%", role: "img", "aria-label": "Link graph of the crawled site, circle size by PageRank" });
  g.append(svg("defs", {}, svg("marker", { id: "arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" },
    svg("path", { d: "M0,0 L10,5 L0,10 z", fill: "#8E98A6" }))));
  for (const e of w.edges) {
    const a = pos[e.from], b = pos[e.to];
    const dx = b.x - a.x, dy = b.y - a.y, len = Math.hypot(dx, dy);
    const ra = radius(byUrl[e.from]), rb = radius(byUrl[e.to]) + 3;
    const bend = 18, mx = (a.x + b.x) / 2 - (dy / len) * bend, my = (a.y + b.y) / 2 + (dx / len) * bend;
    g.append(svg("path", { d: `M${a.x + (dx / len) * ra},${a.y + (dy / len) * ra} Q${mx},${my} ${b.x - (dx / len) * rb},${b.y - (dy / len) * rb}`,
      fill: "none", stroke: "#B8C0CC", "stroke-width": 1.4, "marker-end": "url(#arrow)" }));
  }
  for (const n of w.nodes) {
    const p = pos[n.url];
    g.append(svg("circle", { cx: p.x, cy: p.y, r: radius(n), fill: "#E8EAF7", stroke: "#2F3BA2", "stroke-width": 2 }, svg("title", { text: `${n.url}: PageRank ${fmt(n.pagerank)}` })));
    g.append(svg("text", { x: p.x, y: p.y + 4, "text-anchor": "middle", class: "node-label", text: fmt(n.pagerank, 2) }));
    g.append(svg("text", { x: p.x, y: p.y + radius(n) + 18, "text-anchor": "middle", class: "node-label", text: n.url }));
  }
  return g;
}

async function initWeb() {
  try {
    const w = await api("web");
    const nodes = [...w.nodes].sort((a, b) => b.pagerank - a.pagerank);
    show($("#web-out"),
      el("div", { class: "panel graph" }, [el("h4", { text: "Link graph" }), graphChart(w)]),
      el("div", { class: "grid-2 web-grid" }, [
        el("div", { class: "panel" }, [el("h4", { text: "PageRank and HITS (chapter 21)" }),
          el("table", {}, [el("thead", {}, el("tr", {}, [el("th", { text: "Page" }), el("th", { class: "num", text: "PageRank" }), el("th", { class: "num", text: "Hub" }), el("th", { class: "num", text: "Authority" })])),
            el("tbody", {}, nodes.map((n) => el("tr", {}, [el("td", { text: n.url }), el("td", { class: "num", text: fmt(n.pagerank) }), el("td", { class: "num", text: fmt(n.hub) }), el("td", { class: "num", text: fmt(n.authority) })])))]),
          el("p", { class: "hint", text: "PageRank: a random surfer follows links and jumps to a random page 15% of the time. Hubs link to good authorities; authorities are linked from good hubs." })]),
        el("div", {}, [el("div", { class: "panel" }, [el("h4", { text: "What the crawler skipped (chapter 20)" }),
          el("pre", { text: w.robots.trim() }),
          el("p", {}, ["Blocked by robots.txt: ", w.blocked.join(", ") || "none"]),
          el("p", {}, ["Broken links: ", w.missing.join(", ") || "none"]),
          el("p", { class: "hint", text: "Links to other hosts are not followed, and #fragments are removed so a page is fetched once." })]),
        el("div", { class: "panel" }, [el("h4", { text: "Near duplicates (chapter 19, MinHash)" }),
          ...(w.duplicates.length ? w.duplicates.map((d) => el("p", {}, [el("b", { text: d.a }), " and ", el("b", { text: d.b }), ` share about ${Math.round(d.jaccard * 100)}% of their 4-word shingles.`]))
            : [el("p", { text: "None found." })])])]),
      ]));
  } catch (error) { show($("#web-out"), errorBox(error.message)); }
}

const TAB_INIT = { search: initSearch, index: initIndex, evaluation: initEvaluation, classify: initClassify, web: initWeb };

/* ---------------- start ---------------- */
(async function start() {
  try { INFO = await api("info"); } catch (error) { document.body.prepend(errorBox(`The server is not answering: ${error.message}`)); }
  $("#rank").replaceChildren(...INFO.rankings.map((r) => el("option", { value: r.id, text: r.name })));
  const first = location.hash.slice(1);
  openTab(TAB_INIT[first] ? first : "search");
})();
