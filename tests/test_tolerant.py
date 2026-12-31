import pytest

from tolerant import KGramIndex, edit_distance, jaccard, soundex, suggest, wildcard

VOCAB = ["red", "retrieval", "read", "python", "pythonic", "board", "border", "lord", "morbid"]


### k-gram index (IIR 3.2.2)
def test_bigrams_include_boundaries():
    kgi = KGramIndex(["cat"], k=2)
    assert kgi.kgrams("cat") == {"$c", "ca", "at", "t$"}
    assert kgi.terms_for("$c") == {"cat"}


@pytest.mark.parametrize("pattern, expected", [
    ("re*d", ["read", "red"]),   # "retrieval" has re & d but the post-filter drops it
    ("pyth*", ["python", "pythonic"]),
    ("*ord", ["lord"]),
    ("*or*", ["border", "lord", "morbid"]),
    ("red", ["red"]),
    ("zz*", []),
])
def test_wildcard(pattern, expected):
    assert wildcard(KGramIndex(VOCAB), pattern) == expected


### Edit distance (IIR Figure 3.5)
@pytest.mark.parametrize("a, b, d", [
    ("cat", "cut", 1), ("kitten", "sitting", 3), ("", "abc", 3), ("same", "same", 0),
    ("fast", "cats", 3),
])
def test_edit_distance(a, b, d):
    assert edit_distance(a, b) == d


def test_jaccard_of_bigrams():
    # IIR 3.3.4: bord vs boardroom
    # bord: $b bo or rd d$ ; boardroom: $b bo oa ar rd dr ro oo om m$  -> 3 shared / 12 total
    assert jaccard("bord", "boardroom") == pytest.approx(3 / 12)


### Spelling correction (IIR 3.3)
def test_suggest_finds_closest():
    assert suggest(KGramIndex(VOCAB), "pythn")[0] == "python"


def test_suggest_known_word_is_itself():
    assert suggest(KGramIndex(VOCAB), "board")[0] == "board"


def test_suggest_nothing_close():
    assert suggest(KGramIndex(VOCAB), "xylophone") == []


def test_suggest_prefers_frequent_terms_on_ties():
    kgi = KGramIndex(["cart", "card"], frequencies={"cart": 1, "card": 9})
    assert suggest(kgi, "carx")[0] == "card"


### Soundex (IIR 3.4)
@pytest.mark.parametrize("name, code", [
    ("Herman", "H655"), ("Hermann", "H655"), ("Robert", "R163"), ("Rupert", "R163"),
    ("Tymczak", "T522"), ("Lee", "L000"),
])
def test_soundex(name, code):
    assert soundex(name) == code
