import math

import pytest

from src.data import config as data_config
from src.data import contents as contents_mod
from src.data import subset as subset_mod
from src.evaluation.evaluator import build_vocabs_and_model, evaluate_users, extract_users

pytestmark = pytest.mark.skipif(
    not data_config.KT3_DIR.exists() or not data_config.QUESTIONS_CSV.exists(),
    reason="real data not present",
)


def test_eval_smoke():
    user_ids = subset_mod.select_user_subset(subset_mod.list_user_ids(), seed=0, n=40)
    correct_map = contents_mod.load_question_correct_answer()
    extracted = extract_users(user_ids, correct_map)
    vocabs, model = build_vocabs_and_model(extracted)

    metrics_dict, n_test = evaluate_users(model, extracted, vocabs, seed=0, holdout=5, n_neg=99)

    expected = sum(min(5, len(s_q)) for _, s_q, _, _ in extracted)
    assert n_test == expected
    assert n_test > 0

    for k, v in metrics_dict.items():
        assert math.isfinite(v) and 0.0 <= v <= 1.0, f"{k}={v}"
