"""Command line interface: one subcommand per group of IIR concepts.

    python cli.py search "python -snake" --rank bm25
    python cli.py evaluate                     (needs data/cranfield)
    python cli.py --help                       (all commands)
"""
import argparse
import sys
from pathlib import Path

import boolean
import cranfield
from compression import (heaps_fit, heaps_points, load_compressed, save_compressed,
                         zipf_table)
from feedback import pseudo_feedback, vector_search
from indexer import build_index, load_index, save_index
from ranking import SCORERS, score_all, top_k
from search import first_matching_line
from tolerant import KGramIndex, soundex, suggest, wildcard

PROJECT_DIR = Path(__file__).parent
DOCS_FOLDER = PROJECT_DIR / "docs"
CACHE_PATH = PROJECT_DIR / "index.json"
CRANFIELD_CACHE = cranfield.DEFAULT_DIR / "index.json"


### Getting an index: load the cache if it is current, otherwise build it
def _cache_is_fresh(cache, docs_dir):
    newest = max((p.stat().st_mtime for p in Path(docs_dir).glob("*.txt")), default=0)
    return cache.stat().st_mtime >= newest


def _load_cached(args):
    if args.corpus == "cranfield":
        cache, docs_dir = CRANFIELD_CACHE, cranfield.DEFAULT_DIR
    else:
        cache, docs_dir = Path(args.cache), Path(args.docs_dir)
    for path, loader in ((cache.with_suffix(".bin"), load_compressed), (cache, load_index)):
        if path.exists() and _cache_is_fresh(path, docs_dir):
            idx = loader(path, docs_dir)
            if idx is not None and (idx.stem, idx.stop) == (args.stem, args.stop):
                return idx
    return None


def build(args):
    if args.corpus == "cranfield":
        if not (cranfield.DEFAULT_DIR / "cran.all.1400").exists():
            sys.exit("Cranfield is not downloaded: put cran.all.1400, cran.qry and "
                     f"cranqrel in {cranfield.DEFAULT_DIR}")
        idx, _, _ = cranfield.build(stem=args.stem, stop=args.stop)
        cache = CRANFIELD_CACHE
    else:
        idx = build_index(args.docs_dir, stem=args.stem, stop=args.stop)
        cache = Path(args.cache)
    if getattr(args, "compressed", False):
        save_compressed(idx, cache.with_suffix(".bin"))
    else:
        cache.with_suffix(".bin").unlink(missing_ok=True)
        save_index(idx, cache)
    return idx


def get_index(args):
    return _load_cached(args) or build(args)


### search
def did_you_mean(idx, words):
    kgi = KGramIndex(idx.positions, frequencies={w: idx.df(w) for w in idx.positions})
    fixes = []
    for w in words:
        if w not in idx.positions:
            options = suggest(kgi, w)
            fixes.append(options[0] if options else w)
        else:
            fixes.append(w)
    return fixes if fixes != list(words) else None


def preview(idx, args, docID, query_words):
    name = idx.documents[docID]
    if args.corpus == "cranfield":
        text = _cranfield_text(name)
        return text[:100] + ("..." if len(text) > 100 else "")
    return first_matching_line(idx, name, query_words)


_CRAN_DOCS = {}


def _cranfield_text(name):
    if not _CRAN_DOCS:
        _CRAN_DOCS.update({str(d): t for d, t in cranfield.load()[0].items()})
    return _CRAN_DOCS.get(name, "")


def do_search(idx, args, query):
    if boolean.is_boolean_query(query):
        try:
            tree = boolean.parse(query)
            matches = boolean.run(idx, query)
        except boolean.QueryError as error:
            print(f"Query error: {error}")
            return
        words = [w for term in boolean.query_terms(tree) for w in idx.analyze(term)]
        scores = score_all(idx, words, args.rank, candidates=set(matches))
        scores.update({d: 0.0 for d in matches if d not in scores})
        results = top_k(scores, args.k)
    elif args.feedback:
        words = idx.analyze(query)
        ids = pseudo_feedback(idx, words, k=args.feedback_docs, method=args.rank)
        results = vector_search(idx, _expanded_for_display(idx, words, args), None)
        results = [(d, s) for d, s in results if d in set(ids)][: args.k]
    else:
        words = idx.analyze(query)
        results = top_k(score_all(idx, words, args.rank, champions=args.champions), args.k)

    if not results:
        print("No matches found.")
        fix = did_you_mean(idx, idx.analyze(query))
        if fix:
            print(f"Did you mean: {' '.join(fix)}?")
        return

    for position, (docID, score) in enumerate(results, start=1):
        print(f"{position}. {idx.documents[docID]}  score: {score:.3f}")
        if position <= 5:
            print(f"   {preview(idx, args, docID, words)}")


def _expanded_for_display(idx, words, args):
    from feedback import expand_query
    from ranking import rank

    first = [d for d, _ in rank(idx, words, args.rank, k=args.feedback_docs)]
    expanded = expand_query(idx, words, first)
    if expanded:
        terms = sorted(expanded, key=lambda t: -expanded[t])[:8]
        print("Expanded query: " + ", ".join(f"{t} ({expanded[t]:.2f})" for t in terms))
    return expanded


def cmd_search(args):
    do_search(get_index(args), args, args.query)


def cmd_repl(args):
    idx = get_index(args)
    print('Type a query (e.g. python -snake, "exact phrase", cat /3 dog). Empty line quits.')
    while True:
        try:
            query = input("> ").strip()
        except EOFError:
            break
        if not query:
            break
        do_search(idx, args, query)


def cmd_index(args):
    idx = build(args)
    kind = "compressed" if args.compressed else "JSON"
    print(f"Indexed {idx.total_docs} documents, {len(idx.positions)} terms ({kind}).")


### tolerant retrieval
def cmd_wildcard(args):
    idx = get_index(args)
    terms = wildcard(KGramIndex(idx.positions), args.pattern.lower())
    if not terms:
        print("No terms match.")
    for t in terms:
        print(f"{t}: {', '.join(idx.documents[d] for d in idx.index[t])}")


def cmd_spell(args):
    idx = get_index(args)
    kgi = KGramIndex(idx.positions, frequencies={w: idx.df(w) for w in idx.positions})
    word = args.word.lower()
    options = suggest(kgi, word)
    print(f"Suggestions for {word!r}: {', '.join(options) if options else 'none'}")
    print(f"Soundex {soundex(word)}: " + ", ".join(
        sorted(t for t in idx.positions if t.isalpha() and soundex(t) == soundex(word))[:10]))


### statistics and compression
def cmd_stats(args):
    idx = get_index(args)
    tokens = sum(idx.doc_lengths.values())
    print(f"Documents N = {idx.total_docs}, tokens T = {tokens}, vocabulary M = {len(idx.positions)}")
    k, b = heaps_fit(heaps_points(idx))
    print(f"Heaps' law fit: M = {k:.1f} * T^{b:.2f}   (book, Reuters-RCV1: k = 44, b = 0.49)")
    print("Zipf's law (rank * cf should stay roughly constant):")
    for rank_, term, cf in zipf_table(idx)[:10]:
        print(f"  {rank_:>3}. {term:<15} cf = {cf:<6} rank*cf = {rank_ * cf}")

    tmp = Path(args.cache).with_name("_stats_tmp")
    save_index(idx, tmp.with_suffix(".json"))
    save_compressed(idx, tmp.with_suffix(".bin"))
    json_size = tmp.with_suffix(".json").stat().st_size
    bin_size = tmp.with_suffix(".bin").stat().st_size
    tmp.with_suffix(".json").unlink()
    tmp.with_suffix(".bin").unlink()
    print(f"Index size: JSON {json_size:,} bytes, VB-compressed {bin_size:,} bytes "
          f"({bin_size / json_size:.0%})")


### evaluation
def cmd_evaluate(args):
    from evaluation import evaluate

    if not (cranfield.DEFAULT_DIR / "cran.all.1400").exists():
        sys.exit(f"Cranfield is not downloaded: put the files in {cranfield.DEFAULT_DIR}")
    docs, queries, qrels = cranfield.load()
    settings = [(True, True), (False, False)] if args.compare_stemming else [(args.stem, args.stop)]
    print("| method | stem+stop | P@10 | R-prec | MAP | nDCG@10 |")
    print("|---|---|---|---|---|---|")
    for stem, stop in settings:
        from indexer import build_index_from_texts
        idx = build_index_from_texts({str(d): t for d, t in docs.items()}, stem, stop)
        rows = [(m, None) for m in args.methods]
        if args.feedback:
            rows.append(("bm25+PRF", lambda i, w: pseudo_feedback(i, w, k=10)))
        for name, search in rows:
            r = evaluate(idx, queries, qrels, name if search is None else "bm25",
                         doc_key=int, search=search)
            print(f"| {name} | {'yes' if stem else 'no'} | {r['P@10']:.3f} | "
                  f"{r['R-prec']:.3f} | {r['MAP']:.3f} | {r['nDCG@10']:.3f} |")


### classification and clustering
def cmd_classify(args):
    from classify import (KNNClassifier, NaiveBayes, RocchioClassifier, leave_one_out,
                          load_labeled, select_features)
    from tokenizer import analyze

    docs, labels = load_labeled()
    models = {"Naive Bayes": NaiveBayes, "Rocchio": RocchioClassifier,
              "kNN (k=3)": lambda: KNNClassifier(3)}
    print(f"{len(docs)} documents, classes: {', '.join(sorted(set(labels)))}")
    for name, make in models.items():
        print(f"  {name:<12} leave-one-out accuracy {leave_one_out(make, docs, labels):.0%}")
    for c in sorted(set(labels)):
        print(f"  top features for {c} (mutual information): "
              + ", ".join(select_features(docs, labels, c, 5)))
    if args.text:
        tokens = analyze(args.text, stem=True, stop=True)
        for name, make in models.items():
            print(f"{name}: {make().fit(docs, labels).predict(tokens)}")


def cmd_cluster(args):
    from classify import DEFAULT_DIR
    from cluster import cut, hac, kmeans, purity, rand_index
    from feedback import doc_vectors
    from indexer import build_index_from_texts

    texts, gold = {}, []
    for folder in sorted(p for p in DEFAULT_DIR.iterdir() if p.is_dir()):
        for f in sorted(folder.glob("*.txt")):
            texts[f"{folder.name}/{f.name}"] = f.read_text(encoding="utf-8")
            gold.append(folder.name)
    idx = build_index_from_texts(texts, stem=True, stop=True)
    vectors = [doc_vectors(idx)[d] for d in sorted(idx.documents)]
    if not 1 <= args.k <= len(vectors):
        sys.exit(f"--k must be between 1 and {len(vectors)}")

    labels = kmeans(vectors, args.k, seed=args.seed, restarts=args.restarts)
    print(f"k-means (k={args.k}): purity {purity(labels, gold):.2f}, "
          f"Rand index {rand_index(labels, gold):.2f}")
    for link in ("single", "complete", "average"):
        flat = cut(hac(vectors, link), len(vectors), args.k)
        print(f"HAC {link:<8} link: purity {purity(flat, gold):.2f}, "
              f"Rand index {rand_index(flat, gold):.2f}")


def cmd_lsi(args):
    from lsi import LSI

    idx = get_index(args)
    model = LSI(idx, k=args.dims, weighting="tf")   # raw counts as in IIR 18.4
    results = model.search(idx.analyze(args.query), k=args.k)
    if not results:
        print("No matches found.")
    for docID, score in results:
        print(f"{idx.documents[docID]}  similarity {score:.3f}")


### web
def cmd_web(args):
    from web import WEB_DIR, crawl, hits, link_graph, near_duplicates, pagerank

    pages = crawl(WEB_DIR)
    print(f"Crawled {len(pages)} pages (robots.txt respected): {', '.join(pages)}")
    graph = link_graph(pages)
    pr = pagerank(graph)
    hubs, auths = hits(graph)
    print("PageRank            hub     authority")
    for url in sorted(pr, key=pr.get, reverse=True):
        print(f"  {url:<16} {pr[url]:.3f}   {hubs[url]:.3f}   {auths[url]:.3f}")
    for a, b, j in near_duplicates({u: p.tokens for u, p in pages.items()}, threshold=0.6):
        print(f"Near duplicates: {a} ~ {b} (MinHash Jaccard estimate {j:.2f})")


### argument parsing
def make_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--corpus", choices=["docs", "cranfield"], default="docs")
    common.add_argument("--docs-dir", default=str(DOCS_FOLDER))
    common.add_argument("--cache", default=str(CACHE_PATH))
    common.add_argument("--no-stem", dest="stem", action="store_false",
                        help="index without the Porter stemmer")
    common.add_argument("--no-stop", dest="stop", action="store_false",
                        help="keep stop words")

    ranking = argparse.ArgumentParser(add_help=False)
    ranking.add_argument("--rank", choices=sorted(SCORERS), default="bm25")
    ranking.add_argument("-k", type=int, default=10, help="number of results")

    parser = argparse.ArgumentParser(description="A search engine built from "
                                     "Introduction to Information Retrieval.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("index", parents=[common], help="build and save the index")
    p.add_argument("--compressed", action="store_true", help="VB-compressed binary file")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("search", parents=[common, ranking], help="ranked or Boolean search")
    p.add_argument("query")
    p.add_argument("--feedback", action="store_true", help="pseudo relevance feedback")
    p.add_argument("--feedback-docs", type=int, default=3)
    p.add_argument("--champions", type=int, default=None, help="use champion lists of size r")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("repl", parents=[common, ranking], help="interactive search")
    p.set_defaults(func=cmd_repl, feedback=False, champions=None, feedback_docs=3)

    p = sub.add_parser("wildcard", parents=[common], help="wildcard terms, e.g. pyth*")
    p.add_argument("pattern")
    p.set_defaults(func=cmd_wildcard)

    p = sub.add_parser("spell", parents=[common], help="spelling suggestions and Soundex")
    p.add_argument("word")
    p.set_defaults(func=cmd_spell)

    p = sub.add_parser("stats", parents=[common], help="Heaps, Zipf and index sizes")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("evaluate", parents=[common], help="P@10, MAP, nDCG on Cranfield")
    p.add_argument("--methods", nargs="+", default=["count", "tfidf", "cosine", "bim",
                                                    "bm25", "lm_jm", "lm_dir"])
    p.add_argument("--feedback", action="store_true", help="also evaluate BM25 + PRF")
    p.add_argument("--compare-stemming", action="store_true")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("classify", help="Naive Bayes, Rocchio and kNN on data/classify")
    p.add_argument("text", nargs="?")
    p.set_defaults(func=cmd_classify)

    p = sub.add_parser("cluster", help="k-means and HAC on data/classify")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--restarts", type=int, default=10)
    p.set_defaults(func=cmd_cluster)

    p = sub.add_parser("lsi", parents=[common], help="latent semantic search")
    p.add_argument("query")
    p.add_argument("--dims", type=int, default=2)
    p.add_argument("-k", type=int, default=10)
    p.set_defaults(func=cmd_lsi)

    p = sub.add_parser("web", help="crawl data/web, PageRank, HITS, near duplicates")
    p.set_defaults(func=cmd_web)
    return parser


def main(argv=None):
    args = make_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
