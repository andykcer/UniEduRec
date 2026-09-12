import pyarrow as pa

from src.training.split import split_train_indices


def _make_table():
    # u1: 6 个 positive（12 行），u2: 3 个 positive（6 行），共 18 行
    users = ["u1"] * 12 + ["u2"] * 6
    labels = [1, 0] * 6 + [1, 0] * 3
    return pa.table({"user_id": users, "label": labels})


def test_split_holdout_count():
    train_idx, val_idx = split_train_indices(_make_table(), holdout=5)
    # u1 6 positive → hold 5（10 行）；u2 3 positive → hold 3（6 行）
    assert len(val_idx) == 16
    assert len(train_idx) == 2  # u1 的第 1 对（2 行）


def test_split_disjoint_and_cover():
    train_idx, val_idx = split_train_indices(_make_table(), holdout=5)
    assert len(set(train_idx) & set(val_idx)) == 0
    assert set(train_idx) | set(val_idx) == set(range(18))


def test_split_holds_last_positives():
    train_idx, val_idx = split_train_indices(_make_table(), holdout=5)
    assert 0 in train_idx and 1 in train_idx  # u1 第一对是 train
    assert 2 in val_idx and 10 in val_idx and 11 in val_idx  # u1 最后 5 对


def test_split_holdout_one():
    train_idx, val_idx = split_train_indices(_make_table(), holdout=1)
    assert len(val_idx) == 4  # 每用户只 hold 最后 1 对
    assert 10 in val_idx and 11 in val_idx  # u1 最后 positive + negative
    assert 16 in val_idx and 17 in val_idx  # u2 最后 positive + negative
