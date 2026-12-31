"""Boolean retrieval (IIR chapter 1) with phrase and proximity operators (ch. 2).

Grammar (operators are UPPERCASE, so "or" as a word is still searchable):
    query   := or_expr
    or_expr := and_expr ("OR" and_expr)*
    and_expr:= unary (["AND"] unary)*        two terms side by side mean AND
    unary   := ("NOT" | "-") unary | atom
    atom    := TERM ["/k" TERM] | "a quoted phrase" | "(" or_expr ")"

parse() builds a small tree of tuples; run() evaluates it with the
linear-time merges of IIR section 1.3.
"""
import re

from search import phrase_search, proximity_search


class QueryError(ValueError):
    pass


### Merges of two sorted postings lists, O(x + y)
def intersect(p1, p2):
    answer, i, j = [], 0, 0
    while i < len(p1) and j < len(p2):
        if p1[i] == p2[j]:
            answer.append(p1[i])
            i += 1
            j += 1
        elif p1[i] < p2[j]:
            i += 1
        else:
            j += 1
    return answer


def union(p1, p2):
    answer, i, j = [], 0, 0
    while i < len(p1) and j < len(p2):
        if p1[i] == p2[j]:
            answer.append(p1[i])
            i += 1
            j += 1
        elif p1[i] < p2[j]:
            answer.append(p1[i])
            i += 1
        else:
            answer.append(p2[j])
            j += 1
    return answer + p1[i:] + p2[j:]


def and_not(p1, p2):
    """docs in p1 but not in p2 (x AND NOT y without building NOT y)."""
    answer, i, j = [], 0, 0
    while i < len(p1):
        if j >= len(p2) or p1[i] < p2[j]:
            answer.append(p1[i])
            i += 1
        elif p1[i] == p2[j]:
            i += 1
            j += 1
        else:
            j += 1
    return answer


### Parsing
TOKEN = re.compile(r'"[^"]*"|"|\(|\)|/\S*|-|[^\s()"]+')


def _lex(query):
    tokens = TOKEN.findall(query)
    if '"' in tokens:
        raise QueryError("unclosed quote")
    return tokens


class _Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.i = 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self):
        token = self.peek()
        self.i += 1
        return token

    def parse(self):
        if not self.tokens:
            raise QueryError("empty query")
        tree = self.or_expr()
        if self.peek() is not None:
            raise QueryError(f"unexpected {self.peek()!r}")
        return tree

    def or_expr(self):
        node = self.and_expr()
        while self.peek() == "OR":
            self.take()
            node = ("or", node, self.and_expr())
        return node

    def and_expr(self):
        node = self.unary()
        while self.peek() not in (None, "OR", ")"):
            if self.peek() == "AND":
                self.take()
            node = ("and", node, self.unary())
        return node

    def unary(self):
        if self.peek() in ("NOT", "-"):
            self.take()
            return ("not", self.unary())
        return self.atom()

    def atom(self):
        token = self.take()
        if token is None:
            raise QueryError("query ends too early")
        if token == "(":
            node = self.or_expr()
            if self.take() != ")":
                raise QueryError("missing ')'")
            return node
        if token in ("AND", "OR", ")") or token.startswith("/"):
            raise QueryError(f"unexpected {token!r}")
        if token.startswith('"'):
            return ("phrase", token[1:-1])
        if self.peek() and self.peek().startswith("/"):
            k = self.take()[1:]
            if not k.isdigit():
                raise QueryError("proximity needs a number, e.g. cat /3 dog")
            other = self.take()
            if other is None or other in ("AND", "OR", "NOT", "(", ")", "-"):
                raise QueryError("proximity needs a word after /k")
            return ("near", token, other, int(k))
        return ("term", token)


def parse(query):
    return _Parser(_lex(query)).parse()


### Evaluation. None means "no constraint" (e.g. a term that was a stop word).
def _evaluate(idx, node):
    kind = node[0]
    if kind == "term":
        words = idx.analyze(node[1])
        if not words:
            return None
        if len(words) > 1:   # "e-mail" -> e mail: treat as a phrase
            return phrase_search(idx, words)
        return idx.index.get(words[0], [])
    if kind == "phrase":
        words = idx.analyze(node[1])
        return phrase_search(idx, words) if words else None
    if kind == "near":
        a, b = idx.analyze(node[1]), idx.analyze(node[2])
        if len(a) != 1 or len(b) != 1:
            raise QueryError("proximity works on single words")
        return proximity_search(idx, a[0], b[0], node[3])
    if kind == "not":
        inner = _evaluate(idx, node[1])
        return and_not(sorted(idx.documents), inner or [])
    if kind == "and":
        left, right = node[1], node[2]
        # x AND NOT y: use and_not instead of materialising NOT y
        if right[0] == "not":
            base = _evaluate(idx, left)
            base = sorted(idx.documents) if base is None else base
            excluded = _evaluate(idx, right[1])
            return and_not(base, excluded or [])
        a, b = _evaluate(idx, left), _evaluate(idx, right)
        if a is None:
            return b
        if b is None:
            return a
        return intersect(a, b)
    if kind == "or":
        a, b = _evaluate(idx, node[1]), _evaluate(idx, node[2])
        if a is None or b is None:
            return a if b is None else b
        return union(a, b)
    raise QueryError(f"unknown node {kind}")


def run(idx, query):
    """Evaluate a Boolean query string, returning sorted docIDs."""
    result = _evaluate(idx, parse(query))
    return [] if result is None else result


def is_boolean_query(query):
    """True if the query uses operators, quotes or parentheses."""
    return bool(re.search(r'\b(AND|OR|NOT)\b|["()]|(^|\s)-\w|/\d', query))


def query_terms(node):
    """All analyzable words in a parsed query, except negated ones (for ranking)."""
    kind = node[0]
    if kind in ("term", "phrase"):
        return [node[1]]
    if kind == "near":
        return [node[1], node[2]]
    if kind == "not":
        return []
    return query_terms(node[1]) + query_terms(node[2])
