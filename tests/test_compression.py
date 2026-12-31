import pytest

from compression import (
    gamma_decode, gamma_encode, gaps, heaps_points, load_compressed,
    save_compressed, ungaps, vb_decode, vb_encode, zipf_table,
)
from indexer import build_index_from_texts, save_index


### Gaps (IIR 5.3): store differences between docIDs
def test_gaps_round_trip():
    assert gaps([283047, 283154, 283159, 283202]) == [283047, 107, 5, 43]
    assert ungaps([283047, 107, 5, 43]) == [283047, 283154, 283159, 283202]


### Variable byte (IIR Table 5.4): 7 bits per byte, high bit marks the last byte
def test_vb_book_examples():
    assert vb_encode([824]) == bytes([0b00000110, 0b10111000])
    assert vb_encode([5]) == bytes([0b10000101])
    assert vb_encode([214577]) == bytes([0b00001101, 0b00001100, 0b10110001])


@pytest.mark.parametrize("numbers", [[0], [1, 127, 128, 16383, 16384, 10**9], []])
def test_vb_round_trip(numbers):
    assert vb_decode(vb_encode(numbers)) == numbers


### Gamma codes (IIR Table 5.5): unary(length) + offset
@pytest.mark.parametrize("n, code", [
    (1, "0"), (2, "100"), (3, "101"), (4, "11000"), (9, "1110001"),
    (13, "1110101"), (24, "111101000"), (1025, "111111111100000000001"),
])
def test_gamma_book_examples(n, code):
    assert gamma_encode([n]) == code


def test_gamma_round_trip():
    numbers = [1, 2, 3, 13, 1025, 7, 1]
    assert gamma_decode(gamma_encode(numbers)) == numbers


def test_gamma_rejects_zero():
    with pytest.raises(ValueError):
        gamma_encode([0])


### Compressed index file
TEXTS = {f"d{i}.txt": " ".join(f"w{(i * j) % 37}" for j in range(60)) for i in range(40)}


def test_compressed_index_round_trip(tmp_path):
    idx = build_index_from_texts(TEXTS, stem=True)
    save_compressed(idx, tmp_path / "index.bin")
    loaded = load_compressed(tmp_path / "index.bin", tmp_path)
    assert loaded.positions == idx.positions
    assert loaded.documents == idx.documents
    assert loaded.stem is True and loaded.stop is False


def test_compressed_file_smaller_than_json(tmp_path):
    idx = build_index_from_texts(TEXTS)
    save_index(idx, tmp_path / "index.json")
    save_compressed(idx, tmp_path / "index.bin")
    assert (tmp_path / "index.bin").stat().st_size < (tmp_path / "index.json").stat().st_size / 3


### Statistics (IIR 5.1)
def test_heaps_points_grow():
    idx = build_index_from_texts(TEXTS)
    points = heaps_points(idx)
    tokens = [t for t, _ in points]
    vocab = [m for _, m in points]
    assert tokens == sorted(tokens) and vocab == sorted(vocab)
    assert vocab[-1] == len(idx.positions)


def test_zipf_table_sorted_by_frequency():
    idx = build_index_from_texts({"a": "x x x y y z"})
    assert zipf_table(idx) == [(1, "x", 3), (2, "y", 2), (3, "z", 1)]
