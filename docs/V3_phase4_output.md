# UniEduRec V3 — Phase 4 产物（简单 baseline + 评估流程）

状态：**完成，待验收**（2026-11-27）
输出目录：`data/processed/v3\phase4`
OpenSpec change：`v3-mooccubex-unified-ranking`（tasks 5.1–5.3b）

> 本轮只实现简单、可靠的 baseline 与评估流程；
> 未实现 UniEduRec 多 Query 模型；未进入最终模型训练。

---

## 1. 代码清单

| 文件 | 作用 |
|---|---|
| `src/evaluation_v3/metrics.py` | HR@K / NDCG@K / MRR；rank 与 miss/inf 处理 |
| `src/evaluation_v3/evaluate.py` | 统一评估：Filtered / Non-repeat / Full；per-type / VV-VP-PV-PP 切片 |
| `src/baselines/heuristic.py` | Popularity / Always-Problem / Same-as-Previous / Type-Prior / Video-only / Problem-only / Random |
| `src/baselines/mf.py` | 简单可训练 MF baseline（验证训练与评估流程） |
| `scripts/run_phase4.py` | 运行 baseline、MF 训练、指标验证、结果汇总 |

所有 baseline 实现统一接口：

```
score(user_ids, prev_types, item_ids, item_types) -> np.ndarray
```

所有 baseline 读取**同一份 Phase 3 评估样本**。

---

## 2. 评估协议

- **Filtered（主）**：`positive_eligible=True & is_repeat_target=False`，n=**312,760**；
- **Full（补充）**：全部 **320,310**；cold-start 与 repeat 计为 miss；
- **Non-repeat（中间）**：318,390；
- **Natural（主采样）**；**Type-balanced（敏感性）**；
- **1:99 sampled ranking**，不是 full-catalog ranking。

Coverage（Test）：

```
total                     320,310
eligible                  314,579
repeat                      1,920
ineligible                  5,731
non_repeat                318,390
filtered                  312,760
cold_start_non_repeat       5,630
video_total                42,366
problem_total             277,944
video_eligible_non_repeat  37,284
problem_eligible_non_repeat 275,476
```

---

## 3. Natural — Filtered（主表）

| model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| popularity | 0.3288 | 0.4668 | 0.2202 | 0.2646 | 0.2223 |
| always_problem | 0.3126 | 0.4412 | 0.2096 | 0.2510 | 0.2111 |
| same_as_previous | 0.4060 | 0.5383 | 0.2855 | 0.3282 | 0.2808 |
| type_prior | 0.3422 | 0.4815 | 0.2298 | 0.2747 | 0.2307 |
| video_only | 0.1943 | 0.4239 | 0.1289 | 0.2025 | 0.1624 |
| problem_only | 0.3126 | 0.4412 | 0.2096 | 0.2510 | 0.2111 |
| random | 0.0502 | 0.1008 | 0.0294 | 0.0455 | 0.0518 |
| **mf** | **0.6741** | **0.7147** | **0.6199** | **0.6330** | **0.6155** |

## 4. Natural — Full（补充）

| model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| popularity | 0.3210 | 0.4558 | 0.2150 | 0.2584 | 0.2170 |
| always_problem | 0.3052 | 0.4308 | 0.2047 | 0.2451 | 0.2062 |
| same_as_previous | 0.3964 | 0.5256 | 0.2788 | 0.3205 | 0.2741 |
| type_prior | 0.3341 | 0.4702 | 0.2244 | 0.2682 | 0.2252 |
| video_only | 0.1897 | 0.4139 | 0.1259 | 0.1978 | 0.1586 |
| problem_only | 0.3052 | 0.4308 | 0.2047 | 0.2451 | 0.2062 |
| random | 0.0490 | 0.0984 | 0.0287 | 0.0444 | 0.0505 |
| **mf** | **0.6582** | **0.6979** | **0.6053** | **0.6181** | **0.6010** |

## 5. Type-balanced — Filtered（采样敏感性）

| model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| popularity | 0.4204 | 0.5717 | 0.2901 | 0.3391 | 0.2849 |
| always_problem | 0.4202 | 0.5624 | 0.2918 | 0.3379 | 0.2858 |
| same_as_previous | 0.4627 | 0.6195 | 0.3231 | 0.3739 | 0.3155 |
| type_prior | 0.4514 | 0.6047 | 0.3135 | 0.3632 | 0.3062 |
| video_only | 0.0590 | 0.0784 | 0.0435 | 0.0498 | 0.0582 |
| problem_only | 0.4202 | 0.5624 | 0.2918 | 0.3379 | 0.2858 |
| random | 0.0498 | 0.0994 | 0.0294 | 0.0453 | 0.0519 |
| **mf** | **0.6571** | **0.7017** | **0.5994** | **0.6138** | **0.5948** |

---

## 6. 分类型 / 切片（Natural — Filtered，HR@5）

| model | Video (n=37,284) | Problem (n=275,476) | VV (30,862) | VP (3,310) | PV (6,422) | PP (272,166) |
|---|---:|---:|---:|---:|---:|---:|
| popularity | 0.1443 | 0.3537 | 0.1306 | 0.3396 | 0.2102 | 0.3539 |
| same_as_previous | **0.8057** | 0.3518 | **0.9734** | 0.0843 | 0.0000 | 0.3551 |
| type_prior | 0.2483 | 0.3549 | 0.2999 | 0.3353 | 0.0000 | 0.3551 |
| mf | 0.4751 | **0.7010** | 0.4587 | **0.6701** | **0.5539** | **0.7014** |

观察：

- `same_as_previous` 在 VV 上极高（0.9734），但 PV 为 0、VP 仅 0.0843 → 纯粹的类型惯性，不是统一排序能力；
- MF 在四类切片上都显著高于启发式，尤其是 PP 与跨类型切片；
- 这说明简单可训练 baseline 已能利用用户-资源交互，而不仅是类型先验。

---

## 7. MF 训练配置与结果

```
dim                 64
epochs              3
batch_size          4,096
lr                  1e-3
weight_decay        1e-6
n_train_neg         4
max_pos_per_user    20（每个用户最后 20 个训练事件）
seed                2026
device              cpu
pairs               6,243,905
positives           1,248,781
negatives           4,995,124
items               1,417,809（含 <unk>）
users               64,062
epoch losses        0.6667 → 0.5373 → 0.3224
```

- 训练负例从统一候选池均匀采样（4 / positive）；
- 评估使用固定的 1:99 样本文件；
- MF 是**简单 baseline**，不是最终 UniEduRec 模型。

---

## 8. 指标计算验证

`phase4/metrics_verification.json` → **pass = true**

1. **Synthetic ranks** `[1,2,3,4,101]`：
   - HR@5 = 0.8
   - NDCG@5 = 0.512321...
   - MRR = 0.418647...
2. **Miss / inf 处理**：ranks `[1, inf]` → HR@1 = 0.5、MRR = 0.5。
3. **Actual popularity (Filtered)**：独立重算 HR@5 / NDCG@5 / MRR 与报告值完全一致。
4. **Random sanity**：HR@5 ≈ 0.050、HR@10 ≈ 0.101，符合 1:99 均匀随机的期望。

---

## 9. OpenSpec 进度

```
5.1 score_candidates 接口          [x]
5.2 heuristic baselines             [x]
5.3 Video-only / Problem-only       [x]
5.3b MF（简单可训练 baseline）       [x]
5.4 SASRec                          [ ] 后续
5.5 Dual-stream                     [ ] 后续

总进度：20/42
```

---

## 10. Phase 4 审计与修正（2026-11-28）

### 10.1 False negative 检查

修复前（训练负例未排除未来 valid/test 正例）：

```
训练 records              1,248,781
每 record 负例            4
总负例                   4,995,124
与未来正例交集             25
交集率                    0.0005%（5.0e-6）
涉及用户                  25
```

修复后（排除未来 valid/test 正例）：

```
交集                      0
```

### 10.2 max_pos_per_user=20 策略

- 每个用户取**最后 20 个 train 事件**作为正例（靠近验证/测试边界，更贴近评估分布）；
- 类型分布：

| 范围 | Video | Problem | Video 占比 |
|---|---:|---:|---:|
| 全体 train 事件 | 753,112 | 13,090,159 | 5.44% |
| 选中正例 | 99,871 | 1,148,910 | **8.00%** |
| 采样负例 | 242,183 | 4,752,941 | 4.85% |

- 选中正例的视频占比高于全体训练事件（8.00% vs 5.44%），因为用户近期行为更偏视频；该偏差已如实记录。

### 10.3 ID 空间与泄漏检查

- **类型限定全局 ID**：`V:<ccid>` / `P:<problem_id>`；
- Video ID 与 Problem ID 冲突：**0**；
- 训练正例全部来自 `split=train`；
- 负例来自训练样本候选池；
- consumed 快照为**正例事件时刻**（修复了 v1 在用户末尾取快照的问题）；
- 无 validation/test 事件进入训练输入。

### 10.4 审计产物

| 文件 | 内容 |
|---|---|
| `phase4/training_pairs.parquet` | v2 训练 pairs（排除未来正例，类型限定 ID） |
| `phase4/training_pairs_audit.parquet` | 修复前采样（用于 false-negative 审计） |
| `phase4/id_map_items.parquet` | `V:/P:` → item_idx + type |
| `phase4/id_map_users.parquet` | user_id → user_idx |
| `phase4/mf_audit.json` | 完整审计结果 |

**v1 结果保留**：`mf.pt`、`results_mf.json`、`training_config.json` 未覆盖。
v2 结果在 `phase5/`（MF v2、SASRec、Dual-stream）。

---

## 11. 说明与边界

1. **1:99 sampled ranking**；论文不得称为 full-catalog ranking。
2. **Filtered 主 / Full 补充**；Filtered 只改变分母，分数与负例完全相同。
3. **Natural 主 / Type-balanced 敏感性**。
4. `same_as_previous` 的高分主要来自类型惯性，不能作为统一排序能力的证据。
5. MF 训练负例为 4/positive，评估负例为 99；所有 baseline 的**评估样本完全一致**。
6. 本轮未实现 SASRec / Dual-stream / UniEduRec 多 Query；等待 Phase 4 验收后再继续。
7. 不删除或覆盖 Phase 2 / Phase 3 冻结产物。
