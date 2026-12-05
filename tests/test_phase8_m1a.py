import numpy as np
import torch

from src.model_v3.uniedurec import UniEduRecConfig, UniEduRecModel
from src.model_v3.phase8.m1a_model import UniEduRecM1aModel
from src.model_v3.phase8.side_features import age_bucket, dual_seq_m1a


def make_model(seed=2026):
    cfg = UniEduRecConfig(d=32, layers=1, heads=4, max_len=8)
    ci = torch.zeros(50, dtype=torch.long); ci[1] = 1  # video item1 has course
    ei = torch.zeros(50, dtype=torch.long); ei[2] = 1  # problem item2 has exercise
    torch.manual_seed(seed); base = UniEduRecModel(50, 10, cfg)
    torch.manual_seed(seed); model = UniEduRecM1aModel(50, 10, cfg, ci, ei, 1, 1)
    common = {k: v.detach().clone() for k, v in base.state_dict().items()
              if k in model.state_dict() and base.state_dict()[k].shape == model.state_dict()[k].shape}
    model.load_state_dict(common, strict=False)
    return base, model


def test_age_bucket_boundaries_and_zero_vs_padding():
    assert age_bucket(None) == 0
    assert age_bucket(-1) == 0
    assert age_bucket(0) == 1
    assert age_bucket(1) == 2
    assert age_bucket(60) == 2
    assert age_bucket(61) == 3
    assert age_bucket(300) == 3
    assert age_bucket(301) == 4
    assert age_bucket(604800) == 8
    assert age_bucket(604801) == 9


def test_dual_seq_first_history_uses_real_age_and_order():
    # items/types/eidx/ts_key/epoch
    ev = (np.array([1, 2, 1], dtype=np.int32), np.array([0, 1, 0], dtype=np.int8),
          np.array([0, 1, 2], dtype=np.int32), np.array([100, 200, 300], dtype=np.int64),
          np.array([100.0, 200.0, 300.0]))
    (vi, vt, vm, va), (pi, pt, pm, pa) = dual_seq_m1a(ev, 3, 500.0, 8)
    assert all(vm[:2]) and not vm[2]
    assert va[0] == age_bucket(400) and va[1] == age_bucket(200)
    assert pm[0] and not pm[1]
    assert pa[0] == age_bucket(300)


def test_course_exercise_mapping_and_unknown():
    base, m = make_model()
    t = torch.tensor([0, 1])
    r = m.resource_representation(torch.tensor([1, 2]), torch.tensor([0, 1]))
    # changing known side embeddings changes the known resource only
    with torch.no_grad():
        m.course_emb.weight[1].fill_(1.0)
        r2 = m.resource_representation(torch.tensor([1, 2]), torch.tensor([0, 1]))
    assert not torch.allclose(r[0], r2[0])
    assert torch.allclose(r[1], r2[1])
    # item 3 has no course/exercise; changing both tables must not affect it
    with torch.no_grad():
        m.course_emb.weight[1].fill_(2.0); m.exercise_emb.weight[1].fill_(3.0)
        u = m.resource_representation(torch.tensor([3]), torch.tensor([0]))
        base_u = m.item_emb(torch.tensor([3]))
    assert torch.allclose(u, base_u)


def test_forward_dual_histories_no_nan():
    _, m = make_model(); m.eval()
    B, L = 2, 8
    vi = torch.zeros(B, L, dtype=torch.long); vi[0, 0] = 1
    vt = torch.zeros(B, L, dtype=torch.long); vm = torch.zeros(B, L, dtype=torch.bool); vm[0, 0] = True
    va = torch.zeros(B, L, dtype=torch.long); va[0, 0] = 1
    pi = torch.zeros(B, L, dtype=torch.long); pi[1, 0] = 2
    pt = torch.ones(B, L, dtype=torch.long); pm = torch.zeros(B, L, dtype=torch.bool); pm[1, 0] = True
    pa = torch.zeros(B, L, dtype=torch.long); pa[1, 0] = 1
    cand = torch.tensor([[1], [2]]); ct = torch.tensor([[0], [1]])
    with torch.no_grad():
        s = m.score_candidates(torch.arange(B), vi, vt, vm, va, pi, pt, pm, pa, cand, ct)
    assert s.shape == (2, 1) and torch.isfinite(s).all()


def test_both_histories_and_shared_head():
    _, m = make_model(); m.eval()
    B, L = 2, 8
    vi = torch.zeros(B, L, dtype=torch.long); vi[:, 0] = 1
    vt = torch.zeros(B, L, dtype=torch.long); vm = torch.zeros(B, L, dtype=torch.bool); vm[:, 0] = True
    va = torch.ones(B, L, dtype=torch.long)
    pi = torch.zeros(B, L, dtype=torch.long); pi[:, 0] = 2
    pt = torch.ones(B, L, dtype=torch.long); pm = torch.zeros(B, L, dtype=torch.bool); pm[:, 0] = True
    pa = torch.ones(B, L, dtype=torch.long)
    cand = torch.tensor([[1], [2]]); ct = torch.tensor([[0], [1]])
    with torch.no_grad():
        a = m.score_candidates(torch.arange(B), vi, vt, vm, va, pi, pt, pm, pa, cand, ct)
        pm2 = pm.clone(); pm2[:] = False; pa2 = pa.clone(); pa2[:] = 0
        b = m.score_candidates(torch.arange(B), vi, vt, vm, va, pi, pt, pm2, pa2, cand, ct)
        vm2 = vm.clone(); vm2[:] = False; va2 = va.clone(); va2[:] = 0
        c = m.score_candidates(torch.arange(B), vi, vt, vm2, va2, pi, pt, pm, pa, cand, ct)
    assert not torch.allclose(a, b)
    assert not torch.allclose(a, c)
    names = [n for n, _ in m.named_modules()]
    assert sum(1 for n in names if n == "score_head") == 1


def test_baseline_common_init_identical():
    base, m = make_model(2027)
    bs, ms = base.state_dict(), m.state_dict()
    common = [k for k in bs if k in ms and bs[k].shape == ms[k].shape]
    diff = max(float((bs[k].float() - ms[k].float()).abs().max()) for k in common)
    assert diff == 0.0
