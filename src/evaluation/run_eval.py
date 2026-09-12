"""CLI：subset → 提取 → 建 vocab → 建 model → 评估 → 打印指标。"""
import argparse

from ..data import config as data_config
from ..data import contents as contents_mod
from ..data import subset as subset_mod
from ..training.trainer import set_seed
from .evaluator import build_vocabs_and_model, evaluate_users, extract_users


def run(n_users=300, seed=42, holdout=5, n_neg=99, max_len=512):
    set_seed(seed)
    user_ids = subset_mod.select_user_subset(subset_mod.list_user_ids(), seed=seed, n=n_users)

    correct_map = contents_mod.load_question_correct_answer()
    extracted = extract_users(user_ids, correct_map)
    vocabs, model = build_vocabs_and_model(extracted)

    metrics_dict, n_test = evaluate_users(
        model, extracted, vocabs, seed=seed, holdout=holdout, n_neg=n_neg, max_len=max_len)

    for k, v in metrics_dict.items():
        print(f"{k}: {v:.4f}")
    print(f"n_test: {n_test}")
    return metrics_dict, n_test


def main(argv=None):
    parser = argparse.ArgumentParser(description="UniEduRec formal evaluation (holdout + 1:99 + ranking).")
    parser.add_argument("--n-users", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--holdout", type=int, default=5)
    parser.add_argument("--n-neg", type=int, default=99)
    parser.add_argument("--max-len", type=int, default=512)
    args = parser.parse_args(argv)

    run(args.n_users, args.seed, args.holdout, args.n_neg, args.max_len)


if __name__ == "__main__":
    main()
