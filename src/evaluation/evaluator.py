"""评估器：提取序列 → 切分 → 候选池 → 批量评分 → 排名 → 聚合指标。"""
import random

import numpy as np
import pandas as pd
import torch

from ..data import config as data_config
from ..data import extract as extract_mod
from ..model import UniEduRecModel
from ..training import vocab as vocab_mod
from ..training.trainer import binary_auc
from . import metrics, pool, split


def extract_users(user_ids, correct_map):
    """逐用户读原始日志提取三序列。返回 [(uid, s_q, s_l, s_e), ...]。"""
    extracted = []
    for uid in user_ids:
        csv_path = data_config.KT3_DIR / f"{uid}.csv"
        if not csv_path.exists():
            continue
        log_df = pd.read_csv(csv_path)
        s_q, s_l, s_e = extract_mod.extract_sequences(log_df, correct_map)
        extracted.append((uid, s_q, s_l, s_e))
    return extracted


def collect_ids(extracted):
    """收集所有序列里出现的 l/e id，用于补齐词表（contents 之外可能出现的 id）。"""
    l_ids = {e["lid"] for _, _, s_l, _ in extracted for e in s_l}
    e_ids = {e["eid"] for _, _, _, s_e in extracted for e in s_e}
    return l_ids, e_ids


def build_vocabs_and_model(extracted):
    """从 contents universe ∪ 序列实际 id 建词表，并构造 UniEduRecModel。"""
    l_ids, e_ids = collect_ids(extracted)
    questions = pd.read_csv(data_config.QUESTIONS_CSV)
    lectures = pd.read_csv(data_config.CONTENTS_DIR / "lectures.csv")

    question_vocab = vocab_mod.build_vocab_from_universe(sorted(map(str, questions["question_id"])))
    lecture_vocab = vocab_mod.build_vocab_from_universe(
        sorted(set(map(str, lectures["lecture_id"])) | {str(x) for x in l_ids}))
    expl_vocab = vocab_mod.build_vocab_from_universe(
        sorted(set(map(str, questions["explanation_id"].dropna())) | {str(x) for x in e_ids}))
    user_vocab = vocab_mod.build_vocab_from_universe(sorted(uid for uid, *_ in extracted))

    vocabs = {"question": question_vocab, "lecture": lecture_vocab, "explanation": expl_vocab, "user": user_vocab}
    model = UniEduRecModel(
        num_questions=len(question_vocab) + 1,
        num_lectures=len(lecture_vocab) + 1,
        num_explanations=len(expl_vocab) + 1,
        num_users=len(user_vocab) + 1,
    )
    return vocabs, model


def evaluate_users(model, extracted, vocabs, seed=42, holdout=5, n_neg=99, max_len=512):
    """对 extracted 用户做正式评估。返回 (metrics_dict, n_test)。"""
    question_pool = list(vocabs["question"].keys())
    rng = random.Random(seed)
    ranks = []
    aucs = []
    n_test = 0

    model.eval()
    with torch.no_grad():
        for uid, s_q, s_l, s_e in extracted:
            _, test_s_q = split.split_respond_events(s_q, holdout=holdout)
            for target in test_s_q:
                target_ts = target["ts"]
                hist_q = [e for e in s_q if e["ts"] < target_ts]
                hist_l = [e for e in s_l if e["ts"] < target_ts]
                hist_e = [e for e in s_e if e["ts"] < target_ts]

                cand_pool = pool.build_candidate_pool(target["qid"], question_pool, n_neg=n_neg, rng=rng)
                scores = _score_pool(model, vocabs, uid, hist_q, hist_l, hist_e, cand_pool, max_len)

                order = np.argsort(-scores)  # 降序
                rank = int(np.where(order == 0)[0][0]) + 1  # positive 在 scores 下标 0
                ranks.append(rank)

                labels = np.zeros(n_neg + 1)
                labels[0] = 1
                aucs.append(binary_auc(scores, labels))
                n_test += 1

    return metrics.summarize(ranks, aucs), n_test


def _score_pool(model, vocabs, uid, hist_q, hist_l, hist_e, cand_pool, max_len):
    """同一历史 + 100 个不同 candidate 一次前向，返回 100 个 score。"""
    device = next(model.parameters()).device  # 跟随模型所在设备（CPU/GPU/DataParallel）
    B = len(cand_pool)
    q_ids = [vocabs["question"][str(e["qid"])] for e in hist_q][-max_len:]
    q_correct = [int(e["correct"]) for e in hist_q][-max_len:]
    l_ids = [vocabs["lecture"][str(e["lid"])] for e in hist_l][-max_len:]
    e_ids = [vocabs["explanation"][str(e["eid"])] for e in hist_e][-max_len:]
    user_idx = vocabs["user"][str(uid)]
    cand_idx = [vocabs["question"][str(c)] for c in cand_pool]

    Lq, Ll, Le = len(q_ids), len(l_ids), len(e_ids)

    q_ids_t = torch.tensor([q_ids] * B, dtype=torch.long, device=device)
    q_correct_t = torch.tensor([q_correct] * B, dtype=torch.long, device=device)
    l_ids_t = torch.tensor([l_ids] * B, dtype=torch.long, device=device)
    e_ids_t = torch.tensor([e_ids] * B, dtype=torch.long, device=device)
    user_t = torch.full((B,), user_idx, dtype=torch.long, device=device)
    cand_t = torch.tensor(cand_idx, dtype=torch.long, device=device)
    q_len_t = torch.full((B,), Lq, dtype=torch.long, device=device)
    l_len_t = torch.full((B,), Ll, dtype=torch.long, device=device)
    e_len_t = torch.full((B,), Le, dtype=torch.long, device=device)

    out = model(user_t, q_ids_t, q_correct_t, l_ids_t, e_ids_t, cand_t, q_len_t, l_len_t, e_len_t)
    return out.squeeze(1).cpu().numpy()
