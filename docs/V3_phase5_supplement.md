# UniEduRec V3 — Phase 5 补充审计

状态：抽样与结构审计完成；全量收敛训练见 `phase5_full/`
数据：`data/processed/v3`
明细：`phase5/supplement_audit.json`

---

## 1. 300k 训练样本抽样

- 方法：`numpy.random.RandomState(2026).choice(N=1,248,781, 300,000, replace=False)`；
  对训练 records 均匀无放回抽样。
- 抽样在**record 级**进行，不改变用户内事件顺序；每条 record 保留原始 `event_idx`，
  历史仍由 `event_idx` 之前的完整事件构造。

| 项 | 全量 | 300k 子集 |
|---|---:|---:|
| records | 1,248,781 | 300,000 |
| 唯一用户 | 64,062 | 63,562 |
| 用户覆盖率 | 100% | **99.22%** |
| Video positives | 99,871 (7.997%) | 23,967 (7.989%) |
| Problem positives | 1,148,910 | 276,033 |
| 每用户正例 P50 / P90 / P99 | 20 / 20 / 20 | 5 / 7 / 9 |
| 仅 1 条正例的用户 | — | 2,235 |

结论：

- 用户覆盖近 100%，类型比例与全量几乎一致；
- 300k 子集把每用户正例从 20 降到中位 5 条，必然降低每用户训练强度；
- 时间顺序未被破坏。

---

## 2. 历史长度与截断

target 时刻的历史长度（未截断）：

| 分位 | 全量 records | 300k 子集 |
|---|---:|---:|
| P50 | 126 | 126 |
| P90 | 478 | 479 |
| P99 | 1,337 | 1,334 |
| >50 的比例 | **73.96%** | 73.99% |

- 当前 SASRec / Dual-stream / UniEduRec 均使用 `max_len=50`；
- **约 74% 的 target 历史被截断**，这是重要的信息损失；
- 后续应做 max_len 50/100/200 的敏感性；本轮不改变冻结协议。

---

## 3. Dual-stream 结构检查

| 项 | 结果 |
|---|---|
| padding | right padding |
| last-valid | `_pool_last` 取 length-1；空行 zero |
| 空序列 | dummy masked token + 输出 zero |
| 融合 | `MLP(concat(h_V, h_P))` |
| 两类历史对候选开放 | 是 |
| candidate-aware multi-query | 否（结构对照） |
| 历史截断 | max_len=50，见 §2 |

空/非空组合 forward：

| case | NaN | nonpad V | nonpad P |
|---|---:|---:|---:|
| both nonempty | 0 | 9 | 24 |
| empty video | 0 | 0 | 24 |
| empty problem | 0 | 9 | 0 |
| both empty | 0 | 0 | 0 |

结论：padding / empty / last-valid 处理正确；唯一明显的信息损失是 `max_len=50` 截断。

---

## 4. 收敛审计（已完成）

全量 **1,248,781** training records，2 epochs，batch 512；
每 epoch 在 `samples_natural_valid` 前 **20k** target 上计算 Filtered HR@5；
按 validation HR@5 选最佳 checkpoint。输出在 `phase5_full/`，未覆盖 Phase 5 结果。

### SASRec

| epoch | train loss | val HR@5 | 秒 |
|---:|---:|---:|---:|
| 1 | 0.1465 | 0.7563 | 1765 |
| 2 | **0.0279** | **0.7998** | 1751 |

最佳 checkpoint：**epoch 2**。

Test（Natural — Filtered，n=312,760）：

| HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---:|---:|---:|---:|---:|
| **0.8565** | **0.8845** | **0.7981** | **0.8072** | **0.7857** |

Full：HR@5 **0.8363**，MRR 0.7672。

分类型 / 切片（HR@5）：Video **0.8445**，Problem **0.8581**；
VV **0.8896**，VP 0.6976，PV 0.6280，PP **0.8600**。

### Dual-stream

| epoch | train loss | val HR@5 | 秒 |
|---:|---:|---:|---:|
| 1 | 0.2025 | 0.6204 | 2575 |
| 2 | **0.0777** | **0.7161** | 2574 |

最佳 checkpoint：**epoch 2**。

Test（Natural — Filtered）：

| HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---:|---:|---:|---:|---:|
| **0.7871** | **0.8342** | **0.6890** | **0.7044** | **0.6678** |

Full：HR@5 0.7685，MRR 0.6520。

分类型 / 切片（HR@5）：Video 0.6580，Problem 0.8045；
VV 0.6617，VP 0.6961，PV 0.6405，PP 0.8059。

### 结论

- 两个模型在 epoch 2 均达到最佳 validation HR@5，train loss 仍在下降；
  说明 2 epoch 提供了合理训练机会，但尚未完全收敛，可继续训练。
- 与 Phase 5 的 300k/1 epoch 相比提升显著：
  - SASRec 0.7419 → **0.8565**
  - Dual-stream 0.5910 → **0.7871**
- 梯度 / 参数 / score 有限性抽查：两项均 `finite=True`，NaN=0。
- 全量训练显著更强，**Phase 6 UniEduRec 的 300k 结果不能与这些全量结果直接比较**。
