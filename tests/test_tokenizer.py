import pytest

from tokenizer import tokenize, analyze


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


def test_keeps_cyrillic_words():
    assert tokenize("Привет, мир!") == ["привет", "мир"]


def test_underscore_splits_words():
    assert tokenize("snake_case") == ["snake", "case"]


### analyze(): tokenize -> drop stop words -> stem (same for docs and queries)
def test_analyze_default_is_plain_tokenize():
    assert analyze("The Cats") == ["the", "cats"]


def test_analyze_stop_and_stem():
    assert analyze("The cats are running", stem=True, stop=True) == ["cat", "run"]


def test_analyze_only_stop_words_gives_nothing():
    assert analyze("the a is", stop=True) == []
