# UniEduRec V3 — Phase 5 产物（审计 MF v2 / SASRec / Dual-stream）

状态：**完成，待验收**（2026-11-28）
输出目录：`data/processed/v3\phase5`
OpenSpec change：`v3-mooccubex-unified-ranking`（tasks 5.4–5.5）

> 本轮只实现简单、可靠的序列 baseline；未实现 UniEduRec 的 candidate-aware
> multi-query。

---

## 1. Phase 4 训练数据审计

### 1.1 False negative（训练负例 ∩ 未来 valid/test 正例）

| 项 | 修复前 | 修复后 |
|---|---:|---:|
| 训练 records | 1,248,781 | 1,248,781 |
| 每 record 负例 | 4 | 4 |
| 总负例 | 4,995,124 | 4,995,124 |
| 与未来正例交集 | **25** | **0** |
| 交集率 | **0.0005%** | **0%** |
| 涉及用户 | 25 | 0 |

- 25 次 false negative 全部来自“训练负例恰好是同一用户未来的 valid/test 正例”；
- v2 训练数据已排除每个用户的全部未来 valid/test 正例；
- v1 结果保留，未覆盖。

### 1.2 `max_pos_per_user=20` 策略

每个用户取**最后 20 个 train 事件**作为正例（靠近验证/测试边界）。

| 范围 | Video | Problem | Video 占比 |
|---|---:|---:|---:|
| 全体 train 事件 | 753,112 | 13,090,159 | 5.44% |
| 选中正例 | 99,871 | 1,148,910 | **8.00%** |
| 采样负例 | 242,183 | 4,752,941 | **4.85%** |

选中正例的视频占比高于全体训练事件；这是“近期行为更偏视频”的真实分布，
已在数据构造中保留并记录。

### 1.3 ID 空间与泄漏检查

- 类型限定全局 ID：`V:<ccid>` / `P:<problem_id>`；
- Video/Problem ID 冲突：**0**；
- 索引 0 保留给 `<unk>`/padding，真实 item 从 1 开始；
- 训练正例全部来自 `split=train`；
- 负例来自训练样本候选池；
- consumed 快照为**正例事件时刻**（v1 在用户末尾取快照的问题已修复）；
- 无 validation/test 事件进入训练输入。

### 1.4 审计产物

```
phase4/training_pairs.parquet            # v2 训练 pairs（排除未来正例）
phase4/training_pairs_audit.parquet      # 修复前采样（审计用）
phase4/id_map_items.parquet              # V:/P: -> item_idx + type
phase4/id_map_users.parquet              # user_id -> user_idx
phase4/mf_audit.json                     # 完整审计结果
```

---

## 2. 一个重要的实现修复：NaN

初版 SASRec / Dual-stream 使用 **left padding + causal mask**：
最早位置的 padding query 所有 key 都被 mask，softmax 产生 NaN。
Dual-stream 的 NaN 让 `rank = 1`，因此出现虚假的 HR@5=0.9939。

修复：

- 改为 **right padding**；
- 用 `last-valid gather` 取每个序列最后一个有效 hidden；
- 空序列显式返回零向量；
- 重新训练 SASRec / Dual-stream。

旧结果保留为 `*_leftpad_nan.*`，仅作对照，不作为有效结果。

---

## 3. MF v2

训练配置：

```
dim 64 | epochs 3 | batch 4096 | lr 1e-3 | weight_decay 1e-6
pairs 6,243,905（1,248,781 positive + 4,995,124 negative）
items 1,417,809（含 <unk>）| users 64,062 | device cpu
loss 0.6667 → 0.5353 → 0.3151
```

Natural — Filtered：

| 指标 | 值 |
|---|---:|
| HR@5 | **0.6763** |
| HR@10 | 0.7167 |
| NDCG@5 | 0.6198 |
| NDCG@10 | 0.6329 |
| MRR | 0.6147 |

分类型 / 切片（HR@5）：Video **0.4832**，Problem **0.7024**；
VV 0.4660，VP 0.6722，PV 0.5660，PP 0.7028。

---

## 4. SASRec

配置：

```
d 64 | layers 2 | heads 4 | max_len 50 | epochs 1 | batch 256 | lr 1e-3
train records 300,000（从 1,248,781 中抽样）| device cpu | seed 2026
loss 0.2238 | elapsed 836s
```

Natural — Filtered：

| 指标 | 值 |
|---|---:|
| HR@5 | **0.7419** |
| HR@10 | 0.8072 |
| NDCG@5 | 0.6325 |
| NDCG@10 | 0.6539 |
| MRR | 0.6113 |

分类型 / 切片（HR@5）：Video **0.8266**，Problem **0.7304**；
VV **0.9055**，VP 0.4840，PV 0.4474，PP 0.7334。

- 统一序列 + item/type embedding + causal self-attention；
- 由于统一序列混合两类资源，包含 type embedding（作为 SASRec-type 变体记录）；
- 候选分数 = 最后有效 hidden · (item_emb + type_emb) + item_bias。

---

## 5. Dual-stream

配置同 SASRec（300k train records，1 epoch，cpu，seed 2026），loss 0.2941，耗时 1057s。

Natural — Filtered：

| 指标 | 值 |
|---|---:|
| HR@5 | **0.5910** |
| HR@10 | 0.6932 |
| NDCG@5 | 0.4528 |
| NDCG@10 | 0.4860 |
| MRR | 0.4307 |

分类型 / 切片（HR@5）：Video **0.4635**，Problem **0.6083**；
VV 0.4492，VP 0.5912，PV 0.5325，PP 0.6085。

- Video / Problem 两条历史**独立编码**；
- 两个 causal Transformer encoder，分别取最后有效 hidden；
- 融合 `MLP(concat(h_V, h_P))`；
- 候选与融合表示通过 MLP 打分；
- **不使用 candidate-aware multi-query**，作为双流结构对照。

---

## 6. 汇总对比（Natural）

### Filtered（主，n=312,760）

| model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| popularity | 0.3288 | 0.4668 | 0.2202 | 0.2646 | 0.2223 |
| same_as_previous | 0.4060 | 0.5383 | 0.2855 | 0.3282 | 0.2808 |
| type_prior | 0.3422 | 0.4815 | 0.2298 | 0.2747 | 0.2307 |
| mf_v1 | 0.6741 | 0.7147 | 0.6199 | 0.6330 | 0.6155 |
| **mf_v2** | **0.6763** | **0.7167** | **0.6198** | **0.6329** | **0.6147** |
| **sasrec** | **0.7419** | **0.8072** | **0.6325** | **0.6539** | **0.6113** |
| **dualstream** | **0.5910** | **0.6932** | **0.4528** | **0.4860** | **0.4307** |

### Full（补充，n=320,310）

| model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| mf_v2 | 0.6603 | 0.6998 | 0.6052 | 0.6179 | 0.6002 |
| sasrec | **0.7244** | **0.7882** | **0.6176** | **0.6385** | **0.5969** |
| dualstream | 0.5771 | 0.6768 | 0.4421 | 0.4745 | 0.4205 |

Type-balanced — Filtered：

| model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| mf_v2 | 0.6565 | 0.7028 | 0.5959 | 0.6109 | 0.5906 |
| sasrec | **0.7037** | **0.7734** | **0.5986** | **0.6212** | **0.5815** |
| dualstream | 0.5324 | 0.6230 | 0.4036 | 0.4331 | 0.3848 |

---

## 7. 观察

1. **SASRec 是当前最强统一序列 baseline**（Filtered HR@5 0.7419），
   且 Video HR@5 0.8266 / VV 0.9055 很高；
2. **MF v2 与 v1 接近**（0.6763 vs 0.6741），说明审计修正未改变整体结论；
3. **Dual-stream 低于 MF/SASRec**：
   - 它保留双流但只用简单融合 + MLP 打分；
   - 没有 candidate-aware multi-query，符合“结构对照”定位；
   - 说明“仅保留双流结构”不足以超过统一序列或 MF；
4. 跨类型切片（VP/PV）普遍低于同类型切片：
   - SASRec VP 0.4840、PV 0.4474；
   - MF v2 VP 0.6722、PV 0.5660；
   - 类型切换仍是难点；
5. 所有模型在 Type-balanced 下整体下降，说明 Natural 下仍受益于类型比例。

---

## 8. 指标与有效性验证

- 所有模型使用 `src/evaluation_v3/evaluate.py` 的同一套 rank/metric 计算；
- Phase 4 指标验证已通过（synthetic、inf、actual popularity、random sanity）；
- 修复后对 SASRec / Dual-stream 抽样检查：**NaN scores = 0 / 200**；
- 旧 NaN 结果保留为 `results_*_leftpad_nan.json`，明确不作为有效结果；
- 训练 seed 固定 2026；评估样本固定；
- SASRec / Dual-stream 训练使用 300k 子集（从 1,248,781 抽样），评估使用完整固定样本。

---

## 9. OpenSpec 进度

```
5.1 score_candidates 接口          [x]
5.2 heuristic baselines             [x]
5.3 Video-only / Problem-only       [x]
5.3b MF                            [x]
5.4 SASRec                          [x]
5.5 Dual-stream                     [x]

总进度：23/43
```

---

## 9.1 全量收敛审计

全量 1,248,781 records、2 epochs、validation checkpoint 的结果见
`docs/V3_phase5_supplement.md` §4：SASRec 0.8565、Dual-stream 0.7871。

## 10. 说明与边界

1. **1:99 sampled ranking**，不是 full-catalog ranking。
2. **Filtered 主 / Full 补充**；两者使用相同分数与负例。
3. **Natural 主 / Type-balanced 敏感性**。
4. SASRec / Dual-stream 训练使用 300k 训练 records；这是计算预算，
   不改变数据切分与评估样本。
5. Dual-stream 是结构对照，不含 candidate-aware multi-query；
   UniEduRec 核心模型仍未实现。
6. Phase 2/3 冻结产物未删除、未覆盖。
7. v1 MF 与 NaN 版本结果均保留作对照。
