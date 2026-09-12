"""三序列 → next-observed-question 样本构造。"""
import bisect

from . import config


def build_samples(s_q, s_l, s_e, user_id, question_pool, rng):
    """
    从单用户三序列构造样本行列表（positive + K 个 negative）。

    每个 respond 事件（作为 target）当且仅当其之前 S_Q 长度 ≥ MIN_HISTORY 时生成样本；
    历史 = 该 target timestamp 之前的所有 Q/L/E 事件（严格早于 target）。

    参数:
        s_q, s_l, s_e: extract_sequences 的输出（均已按 ts 升序）。
        user_id: 用户原始 id（字符串）。
        question_pool: 全局 question_id 列表（负采样池）。
        rng: random.Random 实例，保证可复现。

    返回:
        list[dict]，每个 dict 一行样本，含 user_id / label / candidate_qid / 各历史列。
    """
    q_ts = [e["ts"] for e in s_q]
    l_ts = [e["ts"] for e in s_l]
    e_ts = [e["ts"] for e in s_e]

    samples = []
    for q_evt in s_q:
        target_ts = q_evt["ts"]
        qi = bisect.bisect_left(q_ts, target_ts)
        li = bisect.bisect_left(l_ts, target_ts)
        ei = bisect.bisect_left(e_ts, target_ts)

        if qi < config.MIN_HISTORY:
            continue

        hist_q = s_q[:qi]
        hist_l = s_l[:li]
        hist_e = s_e[:ei]

        base = {
            "user_id": user_id,
            "hist_q_ids": [e["qid"] for e in hist_q],
            "hist_q_correct": [e["correct"] for e in hist_q],
            "hist_q_ts": [e["ts"] for e in hist_q],
            "hist_l_ids": [e["lid"] for e in hist_l],
            "hist_l_ts": [e["ts"] for e in hist_l],
            "hist_e_ids": [e["eid"] for e in hist_e],
            "hist_e_ts": [e["ts"] for e in hist_e],
        }

        samples.append({**base, "label": 1, "candidate_qid": q_evt["qid"]})
        for _ in range(config.K_NEGATIVE):
            neg = _sample_negative(question_pool, q_evt["qid"], rng)
            samples.append({**base, "label": 0, "candidate_qid": neg})

    return samples


def _sample_negative(question_pool, positive_qid, rng):
    """从全局池采一个 ≠ positive 的 question_id（不过滤其是否出现在历史中）。"""
    while True:
        neg = rng.choice(question_pool)
        if neg != positive_qid:
            return neg
