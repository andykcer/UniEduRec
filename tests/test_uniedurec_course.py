import torch
import torch.nn.functional as F

from src.model_v3.uniedurec import UniEduRecConfig
from src.model_v3.uniedurec_course import UniEduRecCourseModel


def make_model():
    cfg = UniEduRecConfig(d=32, layers=1, heads=4, max_len=8)
    ci = torch.zeros(50, dtype=torch.long)
    ci[1] = 1  # video with Course
    ci[2] = 1  # another video same Course
    # item 3: problem / fallback; item 4: video fallback
    m = UniEduRecCourseModel(50, 10, cfg, ci, n_courses=1, alpha=0.1)
    return m, cfg


def run_one(m, video_item, problem_item, cand_item, cand_type):
    vi = torch.zeros(1, 8, dtype=torch.long)
    vt = torch.zeros(1, 8, dtype=torch.long)
    vm = torch.zeros(1, 8, dtype=torch.bool)
    pi = torch.zeros(1, 8, dtype=torch.long)
    pt = torch.zeros(1, 8, dtype=torch.long)
    pm = torch.zeros(1, 8, dtype=torch.bool)
    if video_item is not None:
        vi[0, 0] = video_item; vm[0, 0] = True
    if problem_item is not None:
        pi[0, 0] = problem_item; pt[0, 0] = 1; pm[0, 0] = True
    with torch.no_grad():
        return m.score_candidates(torch.tensor([0]), vi, vt, vm, pi, pt, pm,
                                  torch.tensor([[cand_item]]), torch.tensor([[cand_type]]))


def test_no_nan_empty_and_course_forward():
    m, _ = make_model(); m.eval()
    s = run_one(m, None, 3, 3, 1)
    assert torch.isfinite(s).all()
    s2 = run_one(m, 1, None, 1, 0)
    assert torch.isfinite(s2).all()


def test_problem_representation_unaffected_by_course():
    m, _ = make_model(); m.eval()
    m.course_emb.weight.data.zero_()
    a = run_one(m, None, 3, 3, 1)  # no video history; problem only
    m.course_emb.weight.data.normal_(std=0.5)
    b = run_one(m, None, 3, 3, 1)
    assert torch.allclose(a, b)


def test_video_candidate_and_history_both_use_course():
    m, _ = make_model(); m.eval()
    m.course_emb.weight.data.zero_()
    a = run_one(m, 1, None, 1, 0)  # video history + video candidate
    m.course_emb.weight.data.normal_(std=0.5)
    b = run_one(m, 1, None, 1, 0)
    assert not torch.allclose(a, b)
    # changing the course of a video history also changes a Problem candidate score
    c = run_one(m, 1, None, 3, 1)
    m.course_emb.weight.data.zero_()
    d = run_one(m, 1, None, 3, 1)
    assert not torch.allclose(c, d)


def test_fallback_video_has_no_course_effect():
    m, _ = make_model(); m.eval()
    m.course_emb.weight.data.zero_()
    a = run_one(m, 4, None, 4, 0)  # video item 4 has course index 0
    m.course_emb.weight.data.normal_(std=0.5)
    b = run_one(m, 4, None, 4, 0)
    assert torch.allclose(a, b)


def test_course_embedding_receives_gradient():
    m, _ = make_model(); m.train()
    vi = torch.zeros(1, 8, dtype=torch.long); vi[0, 0] = 1
    vt = torch.zeros(1, 8, dtype=torch.long)
    vm = torch.zeros(1, 8, dtype=torch.bool); vm[0, 0] = True
    pi = torch.zeros(1, 8, dtype=torch.long)
    pt = torch.zeros(1, 8, dtype=torch.long)
    pm = torch.zeros(1, 8, dtype=torch.bool)
    s = m.score_candidates(torch.tensor([0]), vi, vt, vm, pi, pt, pm,
                           torch.tensor([[1]]), torch.tensor([[0]]))
    loss = -F.logsigmoid(s).mean()
    loss.backward()
    assert m.course_emb.weight.grad is not None
    assert torch.isfinite(m.course_emb.weight.grad).all()
    assert (m.course_emb.weight.grad.abs().sum(1) > 0).any()
