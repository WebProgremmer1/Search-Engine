from search import (search_and, search_or, phrase_search, first_matching_line,
                    proximity_search, intersect_with_skips)

# Reminder of the tiny corpus (see conftest.py):
#   0 a.txt  "cat dog"
#   1 b.txt  "cat cat fish"
#   2 c.txt  "bird"


### AND: every query word must be in the document
def test_and_single_word(idx):
    assert search_and(idx, ["cat"]) == [0, 1]


def test_and_requires_all_words(idx):
    assert search_and(idx, ["cat", "fish"]) == [1]


def test_and_with_unknown_word_finds_nothing(idx):
    assert search_and(idx, ["cat", "unicorn"]) == []


def test_and_empty_query(idx):
    assert search_and(idx, []) == []


### OR: at least one query word must be in the document
def test_or_combines_documents(idx):
    assert search_or(idx, ["dog", "bird"]) == [0, 2]


def test_or_no_duplicates(idx):
    # "cat" is in docs 0 and 1, "fish" in 1: doc 1 must appear only once
    assert search_or(idx, ["cat", "fish"]) == [0, 1]


def test_or_unknown_word_ignored(idx):
    assert search_or(idx, ["unicorn", "bird"]) == [2]


### PHRASE: words must be next to each other, in order
def test_phrase_in_order(idx):
    assert phrase_search(idx, ["cat", "dog"]) == [0]


def test_phrase_wrong_order_not_found(idx):
    # AND would match doc 0 ("cat" and "dog" are both there) ...
    assert search_and(idx, ["dog", "cat"]) == [0]
    # ... but the phrase "dog cat" does not appear
    assert phrase_search(idx, ["dog", "cat"]) == []


def test_phrase_repeated_word(idx):
    assert phrase_search(idx, ["cat", "cat"]) == [1]


def test_phrase_empty_query(idx):
    assert phrase_search(idx, []) == []


### Preview line shown under each result
def test_first_matching_line(idx):
    assert first_matching_line(idx, "a.txt", {"dog"}) == "Cat, dog!"


def test_first_matching_line_missing_file(idx):
    assert first_matching_line(idx, "nope.txt", {"dog"}) == "Preview unavailable."


### Positional phrase search never reads the files
def test_phrase_uses_index_not_files(idx, docs_folder):
    for f in docs_folder.glob("*.txt"):
        f.unlink()
    assert phrase_search(idx, ["cat", "dog"]) == [0]


### Proximity: words within k positions of each other (IIR Fig. 2.12)
def test_proximity_within_one(idx):
    assert proximity_search(idx, "cat", "fish", 1) == [1]


def test_proximity_too_far(idx):
    assert proximity_search(idx, "fish", "cat", 0) == []


def test_proximity_is_symmetric(idx):
    assert proximity_search(idx, "fish", "cat", 1) == [1]


### Skip pointers (IIR 2.3) give the same answer as a plain merge
def test_skip_intersect_matches_plain():
    import random
    rng = random.Random(0)
    for _ in range(50):
        a = sorted(rng.sample(range(200), rng.randint(0, 60)))
        b = sorted(rng.sample(range(200), rng.randint(0, 60)))
        assert intersect_with_skips(a, b) == sorted(set(a) & set(b))
