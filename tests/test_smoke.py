import pandas as pd
import pyarrow.parquet as pq
import pytest

from src.data import build, config, subset

pytestmark = pytest.mark.skipif(
    not config.KT3_DIR.exists() or not config.QUESTIONS_CSV.exists(),
    reason="real data not present",
)


def test_smoke_tiny_subset(tmp_path):
    ids = subset.select_user_subset(subset.list_user_ids(), seed=config.SEED, n=5)
    total = build.build(users=ids, seed=config.SEED, output_dir=tmp_path)
    assert total > 0

    tbl = pq.read_table(tmp_path / "samples.parquet")
    assert tbl.schema.names == config.SAMPLE_COLUMNS

    # 无泄漏：样本 schema 不含 correct_answer，candidate 只含 question_id
    assert "correct_answer" not in tbl.schema.names
    assert "correctness" not in tbl.schema.names

    labels = set(pd.unique(tbl.column("label").to_pandas()))
    assert labels <= {0, 1}

    cand = tbl.column("candidate_qid").to_pandas()
    assert all(str(c).startswith(config.PREFIX_QUESTION) for c in cand)

    ids_col = tbl.column("hist_q_ids").to_pandas()
    corr_col = tbl.column("hist_q_correct").to_pandas()
    assert all(len(i) == len(c) for i, c in zip(ids_col, corr_col))
