import numpy as np
import pytest

from indexer import build_index_from_texts
from lsi import LSI

# IIR Example 18.4 term-document matrix
SHIPS = {
    "d1": "ship ocean voyage",
    "d2": "boat ocean",
    "d3": "ship",
    "d4": "voyage trip",
    "d5": "voyage",
    "d6": "trip",
}


@pytest.fixture
def ships():
    return build_index_from_texts(SHIPS)


def test_full_rank_reconstructs_matrix(ships):
    model = LSI(ships, k=5, weighting="tf")
    assert np.allclose(model.reconstruct(), model.matrix)


def test_singular_values_sorted(ships):
    s = LSI(ships, k=5, weighting="tf").sigma
    assert list(s) == sorted(s, reverse=True)


def test_synonym_found_in_latent_space(ships):
    # d2 says "boat", not "ship", but shares "ocean" with d1
    scores = dict(LSI(ships, k=2, weighting="tf").search(["ship"]))
    assert scores[1] > 0.5


def test_plain_vector_space_misses_synonym(ships):
    from ranking import rank
    assert 1 not in {d for d, _ in rank(ships, ["ship"], "cosine")}


def test_unknown_query_gives_nothing(ships):
    assert LSI(ships, k=2).search(["unicorn"]) == []
