import torch

from src.model_v3.uniedurec import UniEduRecConfig, UniEduRecModel, _bpr_loss


def make_model():
    cfg = UniEduRecConfig(d=32, layers=1, heads=4, max_len=8)
    return UniEduRecModel(50, 10, cfg), cfg


def toy_batch(B=3, K=5, L=8):
    vi = torch.randint(1, 50, (B, L)); vt = torch.randint(0, 2, (B, L))
    vm = torch.zeros(B, L, dtype=torch.bool)
    pi = torch.randint(1, 50, (B, L)); pt = torch.randint(0, 2, (B, L))
    pm = torch.zeros(B, L, dtype=torch.bool)
    for b, n in enumerate((5, 5, 0)): vm[b, :n] = True
    for b, n in enumerate((5, 0, 0)): pm[b, :n] = True
    u = torch.arange(B)
    cand = torch.randint(1, 50, (B, K)); ct = torch.randint(0, 2, (B, K))
    return u, vi, vt, vm, pi, pt, pm, cand, ct


def test_forward_no_nan_with_empty_and_padding():
    model, _ = make_model(); model.eval()
    args = toy_batch()
    with torch.no_grad():
        s = model.score_candidates(*args)
    assert s.shape == (3, 5)
    assert not torch.isnan(s).any()
    assert torch.isfinite(s).all()


def test_candidate_aware_and_both_histories():
    model, _ = make_model(); model.eval()
    u, vi, vt, vm, pi, pt, pm, cand, ct = toy_batch()
    with torch.no_grad():
        base = model.score_candidates(u, vi, vt, vm, pi, pt, pm, cand, ct)
        # change candidate identity/type -> score changes
        ct2 = ct.clone(); ct2[:, 0] = 1 - ct2[:, 0]
        cand2 = cand.clone(); cand2[:, 0] = (cand2[:, 0] + 1) % 49 + 1
        changed_c = model.score_candidates(u, vi, vt, vm, pi, pt, pm, cand2, ct2)
        # remove problem history for row 0 -> score changes
        pm2 = pm.clone(); pm2[0] = False
        changed_p = model.score_candidates(u, vi, vt, vm, pi, pt, pm2, cand, ct)
        # remove video history for row 0 -> score changes
        vm2 = vm.clone(); vm2[0] = False
        changed_v = model.score_candidates(u, vi, vt, vm2, pi, pt, pm, cand, ct)
    assert not torch.allclose(base, changed_c)
    assert not torch.allclose(base[0], changed_p[0])
    assert not torch.allclose(base[0], changed_v[0])


def test_single_scoring_head_no_typed_heads():
    model, _ = make_model()
    names = [n for n, _ in model.named_modules()]
    assert sum(1 for n in names if n == "score_head") == 1
    assert not any("video_head" in n or "problem_head" in n for n in names)


def test_bpr_loss_finite():
    pos = torch.randn(4, 1)
    neg = torch.randn(4, 4)
    loss = _bpr_loss(pos, neg)
    assert torch.isfinite(loss)
    # identical scores => -log(sigmoid(0)) = log(2)
    zero = torch.zeros(4, 4)
    loss0 = _bpr_loss(torch.zeros(4, 1), zero)
    assert abs(loss0.item() - 0.6931472) < 1e-4
