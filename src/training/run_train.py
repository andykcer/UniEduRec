"""CLI：vocab → 载数据 → split → 1 train step → 1 validation，打印 loss/AUC（V1 验收）。"""
import argparse
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, random_split

from ..data import config as data_config
from ..model import UniEduRecModel
from . import vocab as vocab_mod
from .dataset import UniEduRecDataset, collate_fn
from .trainer import Trainer, set_seed

# 训练只读这些列（时间戳列 list<int64> 内存大且模型用不到）
_SAMPLE_COLUMNS = ["user_id", "label", "candidate_qid", "hist_q_ids", "hist_q_correct", "hist_l_ids", "hist_e_ids"]


def run(samples_path=None, batch_size=32, val_ratio=0.1, seed=42, max_len=512):
    samples_path = Path(samples_path) if samples_path else (data_config.OUTPUT_DIR / "samples.parquet")
    set_seed(seed)

    table = pq.read_table(samples_path, columns=_SAMPLE_COLUMNS)
    vocabs, sizes = vocab_mod.build_vocabs(
        table, data_config.QUESTIONS_CSV, data_config.CONTENTS_DIR / "lectures.csv")

    model = UniEduRecModel(
        num_questions=sizes["num_questions"],
        num_lectures=sizes["num_lectures"],
        num_explanations=sizes["num_explanations"],
        num_users=sizes["num_users"],
    )

    dataset = UniEduRecDataset(table, vocabs, max_len=max_len)
    del table  # 编码后释放 arrow 表，降低内存
    n_val = max(1, int(len(dataset) * val_ratio))
    n_train = len(dataset) - n_val
    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=gen)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_fn, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    trainer = Trainer(model, seed=seed)

    train_loss = trainer.train_step(next(iter(train_loader)))
    print(f"[train] one batch: loss={train_loss:.4f}")

    val_loss, auc = trainer.validate(val_loader)
    print(f"[val] loss={val_loss:.4f} auc={auc:.4f}")

    return {"train_loss": train_loss, "val_loss": val_loss, "auc": auc}


def main(argv=None):
    parser = argparse.ArgumentParser(description="UniEduRec V1 training smoke (one batch + one validation).")
    parser.add_argument("--samples-path", type=str, default=None, help="samples.parquet 路径")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-len", type=int, default=512)
    args = parser.parse_args(argv)

    run(samples_path=args.samples_path, batch_size=args.batch_size,
        val_ratio=args.val_ratio, seed=args.seed, max_len=args.max_len)


if __name__ == "__main__":
    main()
