import math

import pytest

from src.data import build as data_build
from src.data import config as data_config
from src.data import subset
from src.training.train_loop import run_experiment

pytestmark = pytest.mark.skipif(
    not data_config.KT3_DIR.exists() or not data_config.QUESTIONS_CSV.exists(),
    reason="real data not present",
)


def test_train_loop_smoke(tmp_path):
    # 本地冒烟用小子集 + max_len=128（eval 的 B=100 自注意力 O(L²)，CPU 上 512 太慢）
    user_ids = subset.select_user_subset(subset.list_user_ids(), seed=0, n=20)
    total = data_build.build(users=user_ids, seed=0, output_dir=tmp_path)
    assert total > 0

    metrics, n_test = run_experiment(
        n_users=20, epochs=2, batch_size=32, seed=0, max_len=128,
        samples_path=tmp_path / "samples.parquet")

    assert n_test > 0
    for k, v in metrics.items():
        assert math.isfinite(v) and 0.0 <= v <= 1.0, f"{k}={v}"
