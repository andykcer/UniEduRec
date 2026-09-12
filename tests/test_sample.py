import random

from src.data import sample


def _q(qid, correct, ts):
    return {"qid": qid, "correct": correct, "ts": ts}


def _l(lid, ts):
    return {"lid": lid, "ts": ts}


def _e(eid, ts):
    return {"eid": eid, "ts": ts}


def test_min_history_filter():
    s_q = [_q(f"q{i}", 1, i) for i in range(12)]  # ts 0..11
    rows = sample.build_samples(s_q, [], [], "u1", [f"n{i}" for i in range(100)], random.Random(0))

    # ts 0..9 各 < 10 前置 → 跳过；ts 10、11 各生成 2 行
    assert len(rows) == 4
    assert rows[0]["candidate_qid"] == "q10"
    assert rows[0]["label"] == 1
    assert len(rows[0]["hist_q_ids"]) == 10


def test_negative_shares_history():
    s_q = [_q(f"q{i}", 1, i) for i in range(12)]
    rows = sample.build_samples(s_q, [], [], "u1", [f"n{i}" for i in range(100)], random.Random(0))

    pos, neg = rows[0], rows[1]
    assert pos["label"] == 1
    assert neg["label"] == 0
    assert neg["candidate_qid"] != pos["candidate_qid"]
    assert neg["hist_q_ids"] == pos["hist_q_ids"]
    assert neg["hist_q_correct"] == pos["hist_q_correct"]


def test_strict_temporal_cutoff():
    s_q = [_q(f"q{i}", 1, i) for i in range(12)]
    s_l = [_l("l_before", 9), _l("l_same", 10)]  # 已按 ts 升序（extract 契约）
    s_e = [_e("e_future", 11)]
    rows = sample.build_samples(s_q, s_l, s_e, "u1", [f"n{i}" for i in range(100)], random.Random(0))

    pos = rows[0]  # target q10 (ts=10)
    assert pos["candidate_qid"] == "q10"
    assert pos["hist_l_ids"] == ["l_before"]  # l_same(ts=10) 严格早于 → 排除
    assert pos["hist_e_ids"] == []            # e_future(ts=11) 未来 → 排除
