import torch
import torch.nn as nn

from src.model import UniEduRecModel
from src.training.dataset import collate_fn
from src.training.optimizer import make_optimizers
from src.training.trainer import binary_auc
from src.training.vocab import build_vocab_from_universe


def test_vocab_one_based():
    v = build_vocab_from_universe(["a", "b", "c"])
    assert v == {"a": 1, "b": 2, "c": 3}  # 1-based，index 0 保留
    assert 0 not in v.values()


def test_collate_padding_and_lengths():
    batch = [
        {"user_id": 1, "label": 1.0, "candidate_qid": 5, "q_ids": [1, 2, 3], "q_correct": [1, 0, 1], "l_ids": [4], "e_ids": []},
        {"user_id": 2, "label": 0.0, "candidate_qid": 6, "q_ids": [7], "q_correct": [0], "l_ids": [], "e_ids": [8, 9]},
    ]
    out = collate_fn(batch)
    assert out["q_ids"].shape == (2, 3)
    assert out["q_len"].tolist() == [3, 1]
    assert out["l_len"].tolist() == [1, 0]
    assert out["e_len"].tolist() == [0, 2]
    assert out["q_ids"][1, 1:].tolist() == [0, 0]  # padding = 0
    assert out["label"].dtype == torch.float32
    assert out["q_correct"].dtype == torch.long


def test_optimizer_grouping():
    model = UniEduRecModel(10, 5, 5, 5)
    opt_s, opt_d = make_optimizers(model)
    sparse_ids = {id(p) for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters()}
    assert {id(p) for p in opt_s.param_groups[0]["params"]} == sparse_ids
    dense_ids = {id(p) for p in opt_d.param_groups[0]["params"]}
    assert dense_ids
    assert dense_ids.isdisjoint(sparse_ids)


def test_auc_perfect():
    assert abs(binary_auc([0.9, 0.1, 0.8, 0.2], [1, 0, 1, 0]) - 1.0) < 1e-9


def test_auc_reversed():
    assert abs(binary_auc([0.9, 0.1, 0.8, 0.2], [0, 1, 0, 1]) - 0.0) < 1e-9


def test_auc_degenerate():
    assert binary_auc([0.5, 0.5], [1, 1]) == 0.5  # 全正
    assert binary_auc([0.5, 0.5], [0, 0]) == 0.5  # 全负
    assert binary_auc([0.5, 0.5], [1, 0]) == 0.5  # 并列
