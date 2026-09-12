"""1:99 候选池构造（1 positive + n_neg 个全局负采样）。"""
import random


def build_candidate_pool(positive_qid, question_pool, n_neg=99, rng=None):
    """返回 [positive_qid] + n_neg 个 ≠ positive 的不重复负采样 question_id。

    question_pool: 全局 question_id 列表（全量）。rng 为 random.Random（固定 seed 保证可复现）。
    """
    rng = rng or random.Random(0)
    draw = rng.sample(question_pool, n_neg + 1)  # 多抽 1 个兜底 positive 被抽中
    negatives = [q for q in draw if q != positive_qid][:n_neg]
    return [positive_qid] + negatives
