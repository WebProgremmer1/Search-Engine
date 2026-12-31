import pytest

from cluster import cut, hac, kmeans, purity, rand_index


def blobs():
    left = [{"x": 0.0 + dx, "y": 0.0 + dy} for dx, dy in [(0, 0), (0.2, 0.1), (0.1, 0.3), (0.3, 0.2)]]
    right = [{"x": 5.0 + dx, "y": 5.0 + dy} for dx, dy in [(0, 0), (0.2, 0.1), (0.1, 0.3), (0.3, 0.2)]]
    return left + right, [0] * 4 + [1] * 4


def same_partition(a, b):
    return purity(a, b) == 1 and purity(b, a) == 1


### k-means (IIR Figure 16.5)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_kmeans_separates_blobs(seed):
    points, gold = blobs()
    assert same_partition(kmeans(points, 2, seed=seed), gold)


def test_kmeans_k_equals_n():
    points, _ = blobs()
    assert sorted(kmeans(points, len(points))) == list(range(len(points)))


### Hierarchical agglomerative clustering (IIR chapter 17)
@pytest.mark.parametrize("link", ["single", "complete"])
def test_hac_separates_blobs(link):
    points, gold = blobs()
    merges = hac(points, link)
    assert len(merges) == len(points) - 1
    assert same_partition(cut(merges, len(points), 2), gold)


def test_hac_merge_similarities_decrease_for_single_link():
    points, _ = blobs()
    sims = [s for _, _, s in hac(points, "single")]
    assert sims == sorted(sims, reverse=True)


def test_cut_into_n_clusters_is_singletons():
    points, _ = blobs()
    assert sorted(cut(hac(points), len(points), len(points))) == list(range(len(points)))


### External evaluation (IIR 16.3, Figure 16.4)
# cluster 1: 5 x, 1 o   cluster 2: 1 x, 4 o, 1 d   cluster 3: 2 x, 3 d
CLUSTERS = [1] * 6 + [2] * 6 + [3] * 5
GOLD = list("xxxxxo") + list("xooood") + list("xxddd")


def test_purity_book_example():
    assert purity(CLUSTERS, GOLD) == pytest.approx(12 / 17)


def test_rand_index_book_example():
    assert rand_index(CLUSTERS, GOLD) == pytest.approx((20 + 72) / 136)


def test_kmeans_restarts_never_worse():
    import random
    from cluster import rss
    rng = random.Random(3)
    points = [{"x": rng.random(), "y": rng.random()} for _ in range(30)]
    single = rss(points, kmeans(points, 4, seed=0))
    best = rss(points, kmeans(points, 4, seed=0, restarts=10))
    assert best <= single


### Group-average link (IIR eq. 17.3): mean dot product over all pairs of the merged cluster
def unit(x, y):
    n = (x * x + y * y) ** 0.5
    return {"x": x / n, "y": y / n}


def test_gaac_separates_directions():
    points = [unit(1, 0.05), unit(1, 0.1), unit(1, 0.0), unit(0.05, 1), unit(0.1, 1), unit(0, 1)]
    assert same_partition(cut(hac(points, "average"), 6, 2), [0, 0, 0, 1, 1, 1])


def test_gaac_merge_similarity_is_mean_pairwise_dot():
    points = [unit(1, 0), unit(1, 0.2), unit(0, 1)]
    a, b, s = hac(points, "average")[0]
    assert {a, b} == {0, 1}
    assert s == pytest.approx(points[0]["x"] * points[1]["x"] + points[0]["y"] * points[1]["y"])


@pytest.mark.parametrize("k", [0, 9])
def test_kmeans_rejects_bad_k(k):
    points, _ = blobs()
    with pytest.raises(ValueError):
        kmeans(points, k)
