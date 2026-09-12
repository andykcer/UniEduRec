## Context

- 上游：`kt3-data-processing` 产出 samples.parquet（行按用户分组、组内按 target 时间升序）；
  `uniedurec-training` 的 `Trainer` 只有 `train_step`/`validate`；`uniedurec-evaluation` 有
  `extract_users`/`build_vocabs_and_model`/`evaluate_users`（per-user holdout + 1:99 + 指标）。
- 目标：真正训练（多 epoch）、防泄漏（test 不进训练）、可恢复（checkpoint）、训练后自动评估。
- 关键事实：samples.parquet 无 target timestamp，但行序已按「用户分组 + 组内时间升序」，
  故可用**行序切分**识别每用户最后 min(5,N) 个 respond 样本，无需重读日志。

## Goals / Non-Goals

**Goals:**

- 多 epoch 训练，loss 可见下降、训练后评估输出合法指标。
- 时间序切分保证 test 样本不参与训练（防泄漏）。
- checkpoint 可保存/恢复（模型 + 双优化器 + epoch）。
- 训练后自动接正式评估（1:99 + 排序指标）。

**Non-Goals:**

- 不做超参搜索/早停/lr scheduler（V1 不调参，默认超参占位）。
- 不做分布式/混合精度/多卡。
- 不改数据层与评估层的既有代码。

## Decisions

### D1. 能力边界与命名

本 change = 新 capability `uniedurec-train-loop`：把 training 的「单步」扩展为「多 epoch 闭环」，
并编排训练→评估。复用既有 extract / vocab / dataset / evaluate，不重写。

### D2. 数据流

```
subset(seed,8000) → extract_users(原始日志) → build_vocabs_and_model(全 id 覆盖)
                 ↘ 载 samples.parquet → 行序切分(train/val) → UniEduRecDataset
trainer.fit(N epochs, checkpoint) → evaluate_users(训练后模型, extracted, vocabs)
```

词表用 `build_vocabs_and_model(extracted)` 构建（contents ∪ 全部提取序列的 id），保证训练样本与
评估 test 历史的 id 都被覆盖，且 train/eval 用同一套词表与模型。

### D3. 时间序切分（行序，防泄漏）

samples.parquet 行按用户分组、组内 target 时间升序，且每个 positive 紧跟其 K=1 negative。
切分规则：对每个用户，`hold out` 最后 `min(5, N_pos)` 个 positive（及其配对 negative），其余为 train。

- **理由**：等价于「排除最后 min(5,N) 个 respond 事件」，无需 target timestamp；test 不进训练。
- **已知近似**：N<15 的低活跃用户，个别 history<10 的 respond 事件未入 samples（数据层门控），
  hold out 的 positive 数略少于理论 min(5,N)。此类用户极少，记为已知取舍。
- **备选**：改数据层加 target_ts 列。否决 —— 需改已完成的 kt3-data-processing 且重跑数据。

### D4. Trainer.fit（多 epoch + checkpoint）

```python
def fit(self, train_loader, val_loader, epochs, ckpt_path=None, log_every=1):
    for ep in range(epochs):
        for batch in train_loader: self.train_step(batch)
        val_loss, auc = self.validate(val_loader)
        log(ep, val_loss, auc)
        if ckpt_path: self.save_checkpoint(ckpt_path, ep)
```

复用既有 `train_step`/`validate`（BCE + 双优化器 + AUC）。

### D5. Checkpoint 格式

`torch.save({"model": state_dict, "sparse_opt": ..., "dense_opt": ..., "epoch": n}, path)`；
`load_checkpoint` 恢复三者并返回 epoch。双优化器状态分开存（Adagrad/AdamW）。

### D6. 训练后正式评估

训练结束后，用训练好的 `model` + 同一 `vocabs` + `extracted` 调 `evaluate_users`，输出
HR@1/5/10、NDCG@1/5/10、MRR、AUC。评估 test 目标 = 每用户最后 min(5,N) 个 respond 事件（raw log，全历史）。

### D7. 文件结构

```
src/training/
  trainer.py     + fit() / save_checkpoint() / load_checkpoint()
  split.py       + split_train_indices(table, holdout=5)  # 行序切分
  train_loop.py  + run_experiment() + CLI
```

### D8. 默认超参（V1 占位，不调参）

`epochs=3`、`batch_size=32`、`lr_sparse=0.01`、`lr_dense=1e-3`、`holdout=5`、`seed=42`。

## Risks / Trade-offs

- **[R1] N<15 用户切分近似** → 低活跃用户极少数，记为已知取舍；正式消融再精确化。
- **[R2] 训练耗时**（8000 用户 × epochs）→ 服务器 GPU；本地冒烟小子集。
- **[R3] 词表一致性** → 统一用 `build_vocabs_and_model(extracted)`，train/eval 共享。
- **[R4] loss 递减可能波动** → 冒烟只断言有限 + 指标合法，不强断言单调递减。

## Open Questions

- **[O1] 早停 / lr scheduler**：V1 不纳入，正式实验再定。
- **[O2] 评估频率**：V1 训练后评估一次；是否每 K epoch 评估留待实验。
- **[O3] 归档策略**：本 change 是全新 capability（无既有主 spec），delta 以 ADDED 正常归档，无幂等顾虑。
