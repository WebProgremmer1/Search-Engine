import pytest

from indexer import build_index


# A tiny corpus we control completely, so every expected answer
# can be worked out by hand. Tests never touch the real docs/ folder,
# so adding or editing real documents can't break them.
#
#   docID  file    words                 length
#   0      a.txt   cat dog               2
#   1      b.txt   cat cat fish          3
#   2      c.txt   bird                  1
#
#   N = 3 documents, average length = (2 + 3 + 1) / 3 = 2
TINY_DOCS = {
    "a.txt": "Cat, dog!",
    "b.txt": "cat CAT fish",
    "c.txt": "bird",
}


@pytest.fixture
def docs_folder(tmp_path):
    # tmp_path is a fresh empty folder pytest creates for each test
    for name, text in TINY_DOCS.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path


@pytest.fixture
def idx(docs_folder):
    return build_index(docs_folder)
