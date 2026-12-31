import pytest

from boolean import QueryError, and_not, intersect, parse, run, union

# Tiny corpus (conftest.py): 0 "cat dog", 1 "cat cat fish", 2 "bird"


### Merges over sorted postings lists (IIR 1.3, exercise 1.11)
def test_intersect():
    assert intersect([1, 2, 4, 11, 31, 45, 173, 174], [2, 31, 54, 101]) == [2, 31]


def test_union():
    assert union([1, 3, 5], [2, 3, 6]) == [1, 2, 3, 5, 6]


def test_and_not():
    assert and_not([1, 2, 3, 4], [2, 4, 9]) == [1, 3]


### Query language
@pytest.mark.parametrize("query, expected", [
    ("cat", [0, 1]),
    ("cat AND fish", [1]),
    ("cat fish", [1]),                 # implicit AND
    ("dog OR bird", [0, 2]),
    ("cat AND NOT fish", [0]),
    ("cat -dog", [1]),
    ("NOT cat", [2]),
    ('"cat dog"', [0]),
    ('"dog cat"', []),
    ("(dog OR fish) cat", [0, 1]),
    ("cat /1 fish", [1]),
    ("bird OR cat AND fish", [1, 2]),  # AND binds tighter than OR
    ("Cat", [0, 1]),                   # terms are analyzed like documents
    ("unicorn", []),
])
def test_run(idx, query, expected):
    assert run(idx, query) == expected


@pytest.mark.parametrize("bad", ["cat AND", "(cat", '"cat', "OR cat", "cat /x fish", ""])
def test_malformed_queries_raise(idx, bad):
    with pytest.raises(QueryError):
        run(idx, bad)


def test_parse_tree_shape():
    assert parse("a OR b c") == ("or", ("term", "a"), ("and", ("term", "b"), ("term", "c")))
