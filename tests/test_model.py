import torch
import pytest

from src.model import ModelConfig, UniEduRecModel


def _make_model(**cfg):
    return UniEduRecModel(
        num_questions=100, num_lectures=50, num_explanations=30, num_users=20,
        config=ModelConfig(**cfg),
    )


def _batch(B=4, Lq=12, Ll=5, Le=3):
    user_id = torch.randint(1, 20, (B,))
    q_ids = torch.randint(1, 100, (B, Lq))
    q_correct = torch.randint(0, 2, (B, Lq))
    l_ids = torch.randint(1, 50, (B, Ll))
    e_ids = torch.randint(1, 30, (B, Le))
    candidate_qid = torch.randint(1, 100, (B,))
    q_len = torch.full((B,), Lq, dtype=torch.long)
    l_len = torch.full((B,), Ll, dtype=torch.long)
    e_len = torch.full((B,), Le, dtype=torch.long)
    return user_id, q_ids, q_correct, l_ids, e_ids, candidate_qid, q_len, l_len, e_len


def test_forward_shape_and_no_nan():
    model = _make_model()
    out = model(*_batch())
    assert out.shape == (4, 1)
    assert not torch.isnan(out).any()


def test_backward_produces_grads():
    model = _make_model()
    out = model(*_batch())
    loss = out.mean()
    loss.backward()
    g = model.embeddings.question_emb.weight.grad
    assert g is not None
    assert torch.isfinite(g).all()


def test_empty_l_and_e_sequences():
    model = _make_model()
    B = 4
    user_id, q_ids, q_correct, l_ids, e_ids, candidate_qid, q_len, l_len, e_len = _batch(B)
    # L、E 置空：id 张量长度 0，长度全 0
    l_ids = torch.zeros(B, 0, dtype=torch.long)
    e_ids = torch.zeros(B, 0, dtype=torch.long)
    l_len = torch.zeros(B, dtype=torch.long)
    e_len = torch.zeros(B, dtype=torch.long)
    out = model(user_id, q_ids, q_correct, l_ids, e_ids, candidate_qid, q_len, l_len, e_len)
    assert out.shape == (B, 1)
    assert not torch.isnan(out).any()
    out.mean().backward()


def test_readout_empty_returns_zeros():
    from src.model.readout import SequenceReadout
    d = 8
    readout = SequenceReadout(d, num_heads=2)
    q = torch.randn(3, 1, d)
    h_empty = torch.zeros(3, 0, d)  # 整批空 → L=0
    lengths = torch.zeros(3, dtype=torch.long)
    out = readout._readout(readout.ca_l, q, h_empty, lengths)
    assert out.shape == (3, d)
    assert (out == 0).all()


def test_readout_mixed_empty_zeroed():
    from src.model.readout import SequenceReadout
    d = 8
    readout = SequenceReadout(d, num_heads=2)
    q = torch.randn(3, 1, d)
    h = torch.randn(3, 5, d)
    lengths = torch.tensor([0, 3, 5])  # 样本 0 为空
    out = readout._readout(readout.ca_l, q, h, lengths)
    assert out.shape == (3, d)
    assert (out[0] == 0).all()  # 空序列 → 全零，不靠 residual 兜底


def test_candidate_and_history_share_question_table():
    model = _make_model()
    args = _batch(B=1)
    out1 = model(*args)
    cid = args[5][0].item()  # candidate_qid
    with torch.no_grad():
        model.embeddings.question_emb.weight[cid] += 1.0
    out2 = model(*args)
    # candidate 走 question_emb 表（与历史 Q 同一张表），扰动该行会影响输出
    assert not torch.allclose(out1, out2)


def test_non_default_switch_raises():
    with pytest.raises(NotImplementedError):
        _make_model(query_mode="pool")
    with pytest.raises(NotImplementedError):
        _make_model(query_conditioning="global")
    with pytest.raises(NotImplementedError):
        _make_model(enable_domains=("Q",))
