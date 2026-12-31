"""Text processing (IIR chapter 2): tokenization, stop words, stemming.

Documents and queries must go through exactly the same `analyze` call,
otherwise "running" in a query would never meet "run" in the index.
"""
import re

from porter import stem as porter_stem

# Any run of Unicode letters or digits. [^\W_] = "word characters except _",
# so Cyrillic, Greek, accented letters are kept (the old regex kept only a-z).
TOKEN = re.compile(r"[^\W_]+")

# A short stop list (IIR Figure 2.5 plus common function words).
STOP_WORDS = frozenset("""
a an and are as at be by for from has he in is it its of on that the to was
were will with this these those or not but if then than so such can could
do does did have had i you we they she him her them his our your their
which who whom what when where why how all any each into about over also
""".split())


def tokenize(text):
    """Lowercase and split into letter/digit tokens."""
    return TOKEN.findall(text.lower())


def analyze(text, stem=False, stop=False):
    """tokenize -> optionally drop stop words -> optionally Porter-stem."""
    words = tokenize(text)
    if stop:
        words = [w for w in words if w not in STOP_WORDS]
    if stem:
        words = [porter_stem(w) for w in words]
    return words
