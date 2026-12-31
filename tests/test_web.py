import pytest

from web import (
    WEB_DIR, crawl, estimate_jaccard, hits, link_graph, minhash_signature,
    near_duplicates, pagerank, shingles,
)


### Shingling and MinHash (IIR 19.6)
def test_shingles():
    assert shingles("a rose is a rose".split(), k=2) == {
        ("a", "rose"), ("rose", "is"), ("is", "a")}


def test_minhash_identical_sets():
    s = shingles("the quick brown fox jumps over the lazy dog".split())
    assert estimate_jaccard(minhash_signature(s), minhash_signature(s)) == 1.0


def test_minhash_estimates_jaccard():
    a = {(i,) for i in range(100)}
    b = {(i,) for i in range(50, 150)}        # true Jaccard = 50 / 150
    est = estimate_jaccard(minhash_signature(a, n=400), minhash_signature(b, n=400))
    assert est == pytest.approx(1 / 3, abs=0.08)


def test_minhash_disjoint_sets():
    a, b = {("x", "y")}, {("p", "q")}
    assert estimate_jaccard(minhash_signature(a), minhash_signature(b)) < 0.1


### Crawler (IIR chapter 20) over the local site in data/web
@pytest.fixture(scope="module")
def site():
    return crawl(WEB_DIR)


def test_crawl_follows_links(site):
    assert {"index.html", "ir.html", "ranking.html", "pagerank.html", "ir-copy.html"} <= set(site)


def test_crawl_respects_robots_txt(site):
    assert "private.html" not in site
    assert "secret.html" not in site     # only reachable through the disallowed page


def test_crawl_skips_missing_and_external(site):
    assert "missing.html" not in site
    assert all(not url.startswith("http") for url in site)


def test_crawl_dedups_fragments(site):
    assert "pagerank.html#top" not in site


def test_crawl_respects_max_pages():
    assert len(crawl(WEB_DIR, max_pages=2)) == 2


def test_crawl_extracts_text(site):
    assert "inverted index" in site["ir.html"].text.lower()


def test_near_duplicate_mirror_found(site):
    pairs = near_duplicates({u: p.tokens for u, p in site.items()}, threshold=0.6)
    assert [(a, b) for a, b, _ in pairs] == [("ir-copy.html", "ir.html")]


### PageRank (IIR 21.2)
def test_pagerank_book_example_21_1():
    # IIR Example 21.1: 1<->2, 2<->3, teleport 0.5 -> (5/18, 4/9, 5/18)
    graph = {1: [2], 2: [1, 3], 3: [2]}
    pr = pagerank(graph, teleport=0.5)
    assert pr == pytest.approx({1: 5 / 18, 2: 4 / 9, 3: 5 / 18}, abs=1e-6)


def test_pagerank_sums_to_one_with_dangling_node():
    pr = pagerank({"a": ["b"], "b": ["c"], "c": []})
    assert sum(pr.values()) == pytest.approx(1)
    assert pr["c"] > pr["a"]


def test_pagerank_on_site(site):
    pr = pagerank(link_graph(site))
    assert max(pr, key=pr.get) in {"index.html", "ranking.html", "ir.html"}
    assert pr["ir-copy.html"] < pr["ir.html"]


### HITS (IIR 21.3)
def test_hits_authority_and_hub():
    graph = {"h1": ["a", "b"], "h2": ["a", "b"], "h3": ["a"], "a": [], "b": []}
    hubs, auths = hits(graph)
    assert max(auths, key=auths.get) == "a"
    assert hubs["h1"] > hubs["h3"]


def test_short_documents_are_not_duplicates():
    # fewer tokens than k gives no shingles; two such docs must not look identical
    assert near_duplicates({"x": ["a", "b"], "y": ["c"]}) == []


def test_identical_short_documents_are_duplicates():
    assert [(a, b) for a, b, _ in near_duplicates({"x": ["a", "b"], "y": ["a", "b"]})] == [("x", "y")]
