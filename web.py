"""Web search topics (IIR chapters 19-21).

ch. 19  near-duplicate detection with shingles and MinHash
ch. 20  a polite crawler: URL frontier, robots.txt, duplicate URL elimination
ch. 21  link analysis: PageRank and HITS

The crawler works on a local folder (data/web) through file paths, so the
tests and demos never touch the network; the frontier/robots/dedup logic is
the same as for http URLs.
"""
import random
import zlib
from collections import deque
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urldefrag, urljoin
from urllib.robotparser import RobotFileParser

from tokenizer import tokenize

WEB_DIR = Path(__file__).parent / "data" / "web"


### Shingling and MinHash (IIR 19.6)
def shingles(tokens, k=4):
    """Set of k-word shingles (contiguous word sequences).
    A document shorter than k words becomes one shingle (the whole document),
    so two different short documents do not both get an empty set."""
    if len(tokens) < k:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i:i + k]) for i in range(len(tokens) - k + 1)}


PRIME = (1 << 61) - 1


def _hash(shingle):
    return zlib.crc32(" ".join(map(str, shingle)).encode("utf-8"))


def minhash_signature(shingle_set, n=200, seed=0):
    """For n random hash functions h(x) = (a x + b) mod p, keep the minimum value.
    P(min of A == min of B) = Jaccard(A, B), so matching positions estimate J."""
    rng = random.Random(seed)
    functions = [(rng.randrange(1, PRIME), rng.randrange(PRIME)) for _ in range(n)]
    values = [_hash(s) for s in shingle_set]
    return [min(((a * v + b) % PRIME for v in values), default=PRIME) for a, b in functions]


def estimate_jaccard(sig1, sig2):
    return sum(x == y for x, y in zip(sig1, sig2)) / len(sig1)


def near_duplicates(docs, threshold=0.8, k=4):
    """docs: {name: tokens}. Pairs (a, b, estimated Jaccard) above the threshold."""
    sets = {name: shingles(tokens, k) for name, tokens in docs.items()}
    sigs = {name: minhash_signature(s) for name, s in sets.items() if s}   # skip empty docs
    names = sorted(sigs)
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            j = estimate_jaccard(sigs[a], sigs[b])
            if j >= threshold:
                pairs.append((a, b, j))
    return pairs


### Crawler (IIR chapter 20)
class _PageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links, self.parts = [], []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)

    def handle_data(self, data):
        self.parts.append(data)


@dataclass
class Page:
    url: str
    text: str
    links: list = field(default_factory=list)

    @property
    def tokens(self):
        return tokenize(self.text)


def crawl(site_dir, start="index.html", max_pages=100):
    """Breadth-first crawl of a local site. Returns {url: Page} in crawl order."""
    site_dir = Path(site_dir)
    base = "http://local.site/"
    robots = RobotFileParser()
    robots_file = site_dir / "robots.txt"
    robots.parse(robots_file.read_text().splitlines() if robots_file.exists() else [])

    frontier = deque([start])     # FIFO queue = breadth first
    seen = {start}                # duplicate URL elimination
    pages = {}
    while frontier and len(pages) < max_pages:
        url = frontier.popleft()
        if not robots.can_fetch("*", base + url):
            continue              # politeness: robots exclusion
        path = site_dir / url
        if not path.is_file():
            continue              # broken link
        parser = _PageParser()
        parser.feed(path.read_text(encoding="utf-8"))

        links = []
        for href in parser.links:
            absolute, _fragment = urldefrag(urljoin(base + url, href))
            if not absolute.startswith(base):
                continue          # stay on this host
            link = absolute[len(base):]
            links.append(link)
            if link not in seen:
                seen.add(link)
                frontier.append(link)
        pages[url] = Page(url, " ".join(" ".join(parser.parts).split()), links)
    return pages


def link_graph(pages):
    """{url: [linked urls]} restricted to crawled pages, without duplicates."""
    return {u: sorted({link for link in p.links if link in pages and link != u})
            for u, p in pages.items()}


### PageRank (IIR 21.2): power iteration on the random-surfer chain
def pagerank(graph, teleport=0.15, tol=1e-10, max_iterations=1000):
    nodes = sorted(set(graph) | {v for out in graph.values() for v in out}, key=str)
    n = len(nodes)
    rank = dict.fromkeys(nodes, 1 / n)
    for _ in range(max_iterations):
        new = dict.fromkeys(nodes, teleport / n)
        for u in nodes:
            out = graph.get(u, [])
            if out:   # follow a random out-link with probability 1 - teleport
                share = (1 - teleport) * rank[u] / len(out)
                for v in out:
                    new[v] += share
            else:     # dead end: teleport uniformly
                for v in nodes:
                    new[v] += (1 - teleport) * rank[u] / n
        if sum(abs(new[v] - rank[v]) for v in nodes) < tol:
            return new
        rank = new
    return rank


### HITS (IIR 21.3): hubs point to good authorities, authorities are pointed to by good hubs
def hits(graph, iterations=100):
    nodes = sorted(set(graph) | {v for out in graph.values() for v in out}, key=str)
    hub = dict.fromkeys(nodes, 1.0)
    auth = dict.fromkeys(nodes, 1.0)
    for _ in range(iterations):
        auth = {v: sum(hub[u] for u in nodes if v in graph.get(u, [])) for v in nodes}
        norm = sum(auth.values()) or 1
        auth = {v: a / norm for v, a in auth.items()}
        hub = {u: sum(auth[v] for v in graph.get(u, [])) for u in nodes}
        norm = sum(hub.values()) or 1
        hub = {u: h / norm for u, h in hub.items()}
    return hub, auth
