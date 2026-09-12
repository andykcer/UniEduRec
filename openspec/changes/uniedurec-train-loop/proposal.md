## Why

前四个 change 打通了「数据→模型→训练→评估」的管道，但 `run_train` 只做了 1 个 `train_step`
（loss≈0.69、AUC≈0.5 的随机基线，已确认正确）。要让模型真正学到东西、看到 loss 下降 / AUC 上升，
需要**正式训练循环**：多 epoch 迭代、按时间序切分（排除 test 防泄漏）、checkpoint、训练后自动接正式评估。

## What Changes

- 扩展 `Trainer`：新增 `fit()` 多 epoch 训练循环、per-epoch 日志、checkpoint 保存/加载。
- 新增时间序切分：每个用户最后 `min(5, N)` 个 respond 事件对应的样本排除在训练集外（防泄漏）。
- 新增编排入口 `train_loop.py`：提取 → 词表/模型 → 载样本 → 切分 → 多 epoch 训练 → 训练后正式评估。
- 复用既有 `extract` / `build_vocabs_and_model` / `UniEduRecDataset` / `evaluate_users`。

## Capabilities

### New Capabilities

- `uniedurec-train-loop`: UniEduRec 正式训练循环（多 epoch + 时间序切分 + checkpoint + 训练后评估）。

### Modified Capabilities

（无 —— 不改变既有 capability 的 requirement 语义，纯新增训练闭环能力。）

## Impact

- 扩展 `src/training/trainer.py`（fit + checkpoint）；新增 `src/training/split.py`、`src/training/train_loop.py`。
- 复用 `src/data`（extract/subset）、`src/evaluation`（extract_users/build_vocabs_and_model/evaluate_users）、`src/model`。
- 数据源：`processed/samples.parquet`（训练）+ KT3 原始日志（评估 test 目标）。
- 不触碰 data / model / evaluation 既有代码（只新增与扩展 training）。
