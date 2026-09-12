from src.data import subset


def test_reproducible():
    ids = [f"u{i}" for i in range(1000)]
    a = subset.select_user_subset(ids, seed=7, n=50)
    b = subset.select_user_subset(ids, seed=7, n=50)
    assert a == b


def test_size_and_membership():
    ids = [f"u{i}" for i in range(1000)]
    out = subset.select_user_subset(ids, seed=7, n=50)
    assert len(out) == 50
    assert set(out) <= set(ids)


def test_n_exceeds_all():
    ids = [f"u{i}" for i in range(5)]
    out = subset.select_user_subset(ids, seed=7, n=100)
    assert out == sorted(ids)
