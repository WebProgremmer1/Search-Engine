import pytest

from porter import stem

# Examples from Porter (1980) and IIR section 2.2.4
@pytest.mark.parametrize("word, expected", [
    ("caresses", "caress"), ("ponies", "poni"), ("cats", "cat"),
    ("relational", "relat"), ("conditional", "condit"),
    ("generalization", "gener"), ("hopping", "hop"), ("agreed", "agre"),
    ("happy", "happi"), ("motoring", "motor"), ("sky", "sky"),
    ("running", "run"), ("learning", "learn"), ("operational", "oper"),
    ("hopeful", "hope"), ("filing", "file"), ("controll", "control"),
])
def test_porter_examples(word, expected):
    assert stem(word) == expected


def test_short_words_unchanged():
    assert stem("is") == "is"
    assert stem("a") == "a"
