import random

from src.evaluation import metrics, pool, split


def test_metrics_rank_based():
    ranks = [1, 3, 12]
    assert abs(metrics.hr_at_k(ranks, 1) - 1 / 3) < 1e-9
    assert abs(metrics.hr_at_k(ranks, 5) - 2 / 3) < 1e-9
    assert abs(metrics.mrr(ranks) - (1 + 1 / 3 + 1 / 12) / 3) < 1e-9
    # NDCG@5: rank1→1, rank3→0.5, rank12→0，均值 0.5
    assert abs(metrics.ndcg_at_k(ranks, 5) - 0.5) < 1e-9


def test_metrics_empty():
    assert metrics.hr_at_k([], 5) == 0.0
    assert metrics.mrr([]) == 0.0


def test_split_holdout():
    def q(ts):
        return {"qid": f"q{ts}", "correct": 1, "ts": ts}

    s_q = [q(i) for i in range(10)]  # N=10
    train, test = split.split_respond_events(s_q, holdout=5)
    assert len(test) == 5
    assert len(train) == 5
    assert test[0]["ts"] == 5  # 最后 5 个 respond 事件

    s_q2 = [q(i) for i in range(3)]  # N=3 < holdout
    train2, test2 = split.split_respond_events(s_q2, holdout=5)
    assert len(test2) == 3
    assert train2 == []

    assert split.split_respond_events([], holdout=5) == ([], [])


def test_candidate_pool():
    rng = random.Random(0)
    q_pool = [f"q{i}" for i in range(200)]
    cand = pool.build_candidate_pool("q0", q_pool, n_neg=99, rng=rng)
    assert len(cand) == 100
    assert cand[0] == "q0"  # positive 在首位
    negs = cand[1:]
    assert "q0" not in negs
    assert len(set(negs)) == 99  # 不重复
