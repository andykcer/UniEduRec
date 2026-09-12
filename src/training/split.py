"""行序时间序切分：每用户 hold out 最后 min(holdout, N) 个 positive（含配对 negative）。"""
import numpy as np


def split_train_indices(table, holdout=5):
    """根据 samples.parquet 的行序（用户分组 + 组内 target 时间升序 + positive 后跟 K=1 negative），
    返回 (train_idx, val_idx) 的 numpy 索引数组。

    对每个用户，其最后 min(holdout, N_pos) 个 positive 样本及其紧随的 negative 标记为 val（hold out），
    其余为 train。test 目标不进入训练（防泄漏）。
    """
    user_ids = table["user_id"].to_numpy()
    labels = table["label"].to_numpy()
    n = len(labels)
    train_mask = np.ones(n, dtype=bool)

    i = 0
    while i < n:
        j = i
        while j < n and user_ids[j] == user_ids[i]:
            j += 1
        _mark_holdout(labels, train_mask, i, j, holdout)
        i = j

    train_idx = np.nonzero(train_mask)[0]
    val_idx = np.nonzero(~train_mask)[0]
    return train_idx, val_idx


def _mark_holdout(labels, train_mask, start, end, holdout):
    """在组 [start, end) 内，把最后 min(holdout, N_pos) 个 positive 及其配对 negative 标记为 hold out。"""
    pos_idx = [k for k in range(start, end) if labels[k] == 1]
    n_hold = min(holdout, len(pos_idx))
    if n_hold == 0:
        return
    for p in pos_idx[-n_hold:]:
        train_mask[p] = False
        if p + 1 < end and labels[p + 1] == 0:  # K=1 配对的 negative
            train_mask[p + 1] = False
