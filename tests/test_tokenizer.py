import pytest

from tokenizer import tokenize


def test_lowercases_words():
    assert tokenize("Python IS Great") == ["python", "is", "great"]


def test_punctuation_splits_words():
    assert tokenize("hello, world! e-mail") == ["hello", "world", "e", "mail"]


def test_keeps_numbers():
    assert tokenize("Python 3.13") == ["python", "3", "13"]


def test_extra_whitespace_and_newlines_ignored():
    assert tokenize("  one\n\ttwo   three ") == ["one", "two", "three"]


def test_empty_text_gives_no_words():
    assert tokenize("") == []
    assert tokenize("!!! ...") == []


# Known limitation (roadmap step 5): the regex only keeps a-z and 0-9,
# so non-English words disappear. xfail = "we expect this to fail for now".
# When it starts passing, pytest will tell us, and we remove the mark.
@pytest.mark.xfail(reason="tokenizer drops non-Latin letters", strict=True)
def test_keeps_cyrillic_words():
    assert tokenize("Привет мир") == ["привет", "мир"]
