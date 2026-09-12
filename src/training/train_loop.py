"""正式训练循环编排：extract → vocab/model → 载样本 → 行序切分 → 多 epoch fit → 训练后评估。"""
import argparse
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split

from ..data import config as data_config
from ..data import contents as contents_mod
from ..data import subset as subset_mod
from ..evaluation.evaluator import build_vocabs_and_model, evaluate_users, extract_users
from .dataset import SAMPLE_COLUMNS, UniEduRecDataset, collate_fn
from .split import split_train_indices
from .trainer import Trainer, get_device, set_seed


def run_experiment(n_users=8000, epochs=3, batch_size=32, holdout=5, seed=42,
                   ckpt_path=None, max_len=512, samples_path=None, device=None, n_gpus=None):
    set_seed(seed)
    user_ids = subset_mod.select_user_subset(subset_mod.list_user_ids(), seed=seed, n=n_users)

    # 词表 + 模型（覆盖 train/eval 全部 id，train/eval 共享同一套）
    correct_map = contents_mod.load_question_correct_answer()
    extracted = extract_users(user_ids, correct_map)
    vocabs, model = build_vocabs_and_model(extracted)

    # 设备：单卡默认，多卡可选 DataParallel（小模型可能无收益，见设计）
    device = get_device(device)
    model = model.to(device)
    if n_gpus and n_gpus > 1:
        if device == "cpu":
            raise ValueError("--n-gpus 需要 CUDA 设备")
        n_dev = min(n_gpus, torch.cuda.device_count())
        model = nn.DataParallel(model, device_ids=list(range(n_dev)))
        print(f"[device] DataParallel over {n_dev} GPUs")

    # 训练样本 + 行序切分（test 不进训练）
    samples_path = Path(samples_path) if samples_path else (data_config.OUTPUT_DIR / "samples.parquet")
    table = pq.read_table(samples_path, columns=SAMPLE_COLUMNS)
    train_idx, _ = split_train_indices(table, holdout=holdout)
    dataset = UniEduRecDataset(table, vocabs, max_len=max_len)
    del table

    # 从 train 里再随机切监控 val
    train_subset = Subset(dataset, train_idx)
    n_val = max(1, int(len(train_subset) * 0.1))
    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(train_subset, [len(train_subset) - n_val, n_val], generator=gen)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_fn, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    # 训练
    trainer = Trainer(model, seed=seed, device=device)
    trainer.fit(train_loader, val_loader, epochs, ckpt_path=ckpt_path)

    # 训练后正式评估（raw-log test + 1:99 + 排序指标）
    metrics, n_test = evaluate_users(model, extracted, vocabs, seed=seed, holdout=holdout, n_neg=99, max_len=max_len)
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    print(f"n_test: {n_test}")
    return metrics, n_test


def main(argv=None):
    parser = argparse.ArgumentParser(description="UniEduRec formal training loop (multi-epoch + eval).")
    parser.add_argument("--n-users", type=int, default=8000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--holdout", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt-path", type=str, default=None)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--samples-path", type=str, default=None)
    parser.add_argument("--device", type=str, default=None, help="cuda / cuda:0 / cpu，默认自动检测")
    parser.add_argument("--n-gpus", type=int, default=None, help=">1 时用 DataParallel 多卡")
    args = parser.parse_args(argv)

    run_experiment(n_users=args.n_users, epochs=args.epochs, batch_size=args.batch_size,
                   holdout=args.holdout, seed=args.seed, ckpt_path=args.ckpt_path,
                   max_len=args.max_len, samples_path=args.samples_path,
                   device=args.device, n_gpus=args.n_gpus)


if __name__ == "__main__":
    main()
