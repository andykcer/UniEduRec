import math

import pyarrow.parquet as pq
import pytest
import torch
from torch.utils.data import DataLoader, random_split

from src.data import build as data_build
from src.data import config as data_config
from src.data import subset
from src.model import UniEduRecModel
from src.training import vocab as vocab_mod
from src.training.dataset import UniEduRecDataset, collate_fn
from src.training.trainer import Trainer

pytestmark = pytest.mark.skipif(
    not data_config.KT3_DIR.exists() or not data_config.QUESTIONS_CSV.exists(),
    reason="real data not present",
)


def test_training_smoke(tmp_path):
    # 1. 生成小规模 samples.parquet
    ids = subset.select_user_subset(subset.list_user_ids(), seed=0, n=60)
    total = data_build.build(users=ids, seed=0, output_dir=tmp_path)
    assert total > 0

    # 2. vocab → model → dataset → trainer → one train step + one validation
    table = pq.read_table(tmp_path / "samples.parquet")
    vocabs, sizes = vocab_mod.build_vocabs(
        table, data_config.QUESTIONS_CSV, data_config.CONTENTS_DIR / "lectures.csv")
    model = UniEduRecModel(
        sizes["num_questions"], sizes["num_lectures"],
        sizes["num_explanations"], sizes["num_users"])

    dataset = UniEduRecDataset(table, vocabs, max_len=512)
    n_val = max(1, int(len(dataset) * 0.1))
    gen = torch.Generator().manual_seed(0)
    train_ds, val_ds = random_split(dataset, [len(dataset) - n_val, n_val], generator=gen)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,
                              collate_fn=collate_fn, generator=torch.Generator().manual_seed(0))
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collate_fn)

    trainer = Trainer(model, seed=0)
    loss = trainer.train_step(next(iter(train_loader)))
    assert math.isfinite(loss)

    val_loss, auc = trainer.validate(val_loader)
    assert math.isfinite(val_loss)
    assert 0.0 <= auc <= 1.0
