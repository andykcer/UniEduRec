# UniEduRec V3 — Phase 6 核心模型（首轮）

状态：**全量训练完成（2026-11-29）**；完整报告见 `docs/V3_phase6_full_report.md`，Video 诊断见 `docs/V3_phase6_diagnostics.md`
输出目录：`data/processed/v3\phase6`
OpenSpec：tasks 6.1–6.3、7.1–7.3、8.2–8.3 完成

---

## 1. 模型结构

```
Video history  ── Encoder_V ──→ H_V  (B,L,d)
Problem history ─ Encoder_P ──→ H_P  (B,L,d)

candidate r:  e_r = item_emb(V:/P:) + type_emb
              q_r = W_q e_r

h_V^r = Attention(q_r, H_V)
h_P^r = Attention(q_r, H_P)      ← 每个候选都同时查询两类历史

z_r = MLP([e_r, z_u, h_V^r, h_P^r])
s(u,r) = MLP(z_r)                 ← 单一评分头，两类资源共用
```

关键点：

- Video / Problem 使用**类型限定全局 ID**`V:<ccid>` / `P:<problem_id>`；
- 双流独立 Transformer Encoder（轻量：2 层、4 heads、d=64）；
- 候选感知多查询：`q_r` 对两条历史分别做 stable softmax attention；
- 空历史 / padding / last-valid 处理；
- 没有 Video 专属头或 Problem 专属头。

代码：`src/model_v3/uniedurec.py`。

---

## 2. 单元测试

`tests/test_uniedurec_v3.py` → **4 passed**

1. 空序列 + padding forward 无 NaN / Inf；
2. candidate-aware：改变候选后分数变化；
3. 双历史：移除 Problem 历史或 Video 历史都会改变分数；
4. 单一 `score_head`，无类型专属头；
5. BPR loss 有限，且零分差时等于 log(2)。

---

## 3. 小规模正确性验证（20k records）

配置：20k records，2 epochs，batch 128，BPR。

```
epoch 1 mean_bpr 0.5886
epoch 2 mean_bpr 0.0401   ← 明显过拟合
Natural Filtered HR@5 0.3252
```

结论：**模型信息流正确、可训练、无 NaN**；但 20k records 对 140 万 item embedding
严重不足，BPR 迅速降到 0.04，指标不可用于比较。已保留为
`results_uniedurec_20k.json` / `uniedurec_20k.pt`。

---

## 4. 300k 公平预算首轮

与 SASRec / Dual-stream 相同训练预算（300k records，1 epoch）。

配置：

```
d 64 | layers 2 | heads 4 | max_len 50 | epochs 1
batch 128 | lr 1e-3 | seed 2026 | cpu
BPR over 1 positive + 4 negatives
train BPR 0.2345 | elapsed 1654s
```

### Natural — Filtered（n=312,760）

| model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| popularity | 0.3288 | 0.4668 | 0.2202 | 0.2646 | 0.2223 |
| same_as_previous | 0.4060 | 0.5383 | 0.2855 | 0.3282 | 0.2808 |
| mf_v2 | 0.6763 | 0.7167 | 0.6198 | 0.6329 | 0.6147 |
| **sasrec** | **0.7419** | **0.8072** | **0.6325** | **0.6539** | **0.6113** |
| dualstream | 0.5910 | 0.6932 | 0.4528 | 0.4860 | 0.4307 |
| **uniedurec** | **0.6865** | **0.7689** | **0.5550** | **0.5818** | **0.5301** |

### Natural — Full（n=320,310）

| model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| mf_v2 | 0.6603 | 0.6998 | 0.6052 | 0.6179 | 0.6002 |
| sasrec | **0.7244** | **0.7882** | **0.6176** | **0.6385** | **0.5969** |
| dualstream | 0.5771 | 0.6768 | 0.4421 | 0.4745 | 0.4205 |
| uniedurec | 0.6704 | 0.7508 | 0.5419 | 0.5681 | 0.5176 |

### Type-balanced — Filtered

| model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| mf_v2 | 0.6565 | 0.7028 | 0.5959 | 0.6109 | 0.5906 |
| sasrec | **0.7037** | **0.7734** | **0.5986** | **0.6212** | **0.5815** |
| dualstream | 0.5324 | 0.6230 | 0.4036 | 0.4331 | 0.3848 |
| uniedurec | 0.6609 | 0.7334 | 0.5475 | 0.5710 | 0.5287 |

---

## 5. 分类型 / 切片（Natural — Filtered，HR@5）

| model | Video | Problem | VV | VP | PV | PP |
|---|---:|---:|---:|---:|---:|---:|
| mf_v2 | 0.4832 | 0.7024 | 0.4660 | **0.6722** | **0.5660** | 0.7028 |
| sasrec | **0.8266** | **0.7304** | **0.9055** | 0.4840 | 0.4474 | **0.7334** |
| dualstream | 0.4635 | 0.6083 | 0.4492 | 0.5912 | 0.5325 | 0.6085 |
| uniedurec | 0.5241 | 0.7085 | 0.5213 | 0.5994 | 0.5374 | 0.7099 |

Type-balanced — Filtered 下 UniEduRec：

```
Video 0.3217 | Problem 0.7068
VV 0.3073 | VP 0.4979 | PV 0.3910 | PP 0.7093
```

---

### 5.1 与全量收敛 baseline 的对比（预算不同，不可直接比较）

Phase 5 的全量收敛审计（1,248,781 records，2 epochs）显著提升了 SASRec / Dual：

| model | training data | epochs | Natural Filtered HR@5 |
|---|---|---:|---:|
| SASRec | 300k | 1 | 0.7419 |
| **SASRec** | **1,248,781** | **2** | **0.8565** |
| Dual-stream | 300k | 1 | 0.5910 |
| **Dual-stream** | **1,248,781** | **2** | **0.7871** |
| UniEduRec | 300k | 1 | 0.6865 |
| UniEduRec | 20k | 2 | 0.3252（正确性验证，过拟合） |

全量 SASRec 的跨类型切片：VP 0.6976、PV 0.6280；
UniEduRec（300k）为 VP 0.5994、PV 0.5374。

**结论**：当前 UniEduRec 与全量 SASRec 的差距主要来自训练预算，不是模型结构；
必须用全量数据 + 多 epoch 训练 UniEduRec 后才能做公平比较。

### 5.2 SASRec Validation / Test 差距核查（2026-11-29）

Phase 5 的 SASRec/Dual 收敛脚本在 checkpoint selection 时只使用了 `samples_natural_valid` 的**前 20k target**；
UniEduRec 全量训练使用完整 validation。用同一 SASRec best checkpoint 在全量 validation / test 上重新评估：

| split | n (Filtered) | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|
| Validation (full) | 315,815 | **0.8656** | 0.8898 | 0.8129 | 0.8207 | 0.8016 |
| Test | 312,760 | **0.8565** | 0.8845 | 0.7981 | 0.8072 | 0.7857 |

差距 **-0.92pp**（test 略低），不是此前看到的 -5.67pp。
原因：此前的 0.7998 是 20k validation 子集，不代表全量 validation。

分布对比：

| 项 | Validation | Test |
|---|---:|---:|
| Video targets | 26,459 (8.3%) | 42,366 (13.2%) |
| Problem targets | 293,851 | 277,944 |
| VV / VP / PV / PP | 20,171 / 4,794 / 6,288 / 289,057 | 35,349 / 3,387 / 7,017 / 274,557 |
| Repeat | 1,043 (0.33%) | 1,920 (0.60%) |
| Ineligible | 3,482 (1.09%) | 5,731 (1.79%) |
| Cold-start (non-repeat) | 3,452 | 5,630 |
| History length P50/P90/P99 | 133 / 483 / 1,339 | 138 / 488 / 1,344 |
| History Video P50/P90/P99 | 8 / 24 / 60 | 8 / 25 / 61 |
| History Problem P50/P90/P99 | 122 / 464 / 1,318 | 126 / 468 / 1,323 |
| Candidate pool size P50 | 1,417,676 | 1,417,671 |
| Negatives per target | 99 | 99 |

协议核查：

- 同一 best checkpoint；
- 同一 Phase 3 Natural 99 negatives；
- 同一 `src/evaluation_v3/evaluate.py`；
- Filtered 定义一致（`positive_eligible & ~is_repeat_target`）。

结论：差异**不是评估协议或泄漏问题**；主要来自 validation 子集不代表全量，
以及 test 与 validation 的真实分布差异（test 视频 target 更多、repeat/ineligible 略高、popularity 略低）。

---

### 5.3 全量 UniEduRec 训练结果（1,248,781 records）

配置：`UniEduRecConfig(epochs=2, batch_size=128, max_train_records=None)`；
第 2 epoch 后 validation 继续提升 >0.005，因此按规则加训第 3 epoch。

| epoch | train BPR | val HR@5 | val HR@10 | val MRR | 秒 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.1226 | 0.8125 | 0.8624 | 0.6844 | 6956 |
| 2 | 0.0116 | 0.8287 | 0.8724 | 0.7125 | 7209 |
| 3 | **0.0019** | **0.8293** | 0.8699 | 0.7174 | 7304 |

最佳 checkpoint：**epoch 3**（validation HR@5 0.8293）。
稳定性：每个 epoch loss/params/gradients/scores 均 finite；grad_checks 20/epoch，score check 25,600 个分数，NaN/Inf = 0。

Test（Natural — Filtered，n=312,760）：

| split | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| Validation | 0.8293 | 0.8699 | 0.7383 | 0.7515 | 0.7174 |
| Test | **0.7997** | 0.8467 | 0.7069 | 0.7222 | 0.6871 |

Test 分类型 / 切片（HR@5）：Video **0.5883**，Problem **0.8283**；
VV 0.5830，VP **0.7323**，PV 0.6140，PP 0.8295。

Test Type-balanced Filtered：HR@5 **0.7780**；Video 0.4190，Problem 0.8266；
VV 0.4018，VP 0.6553，PV 0.5019，PP 0.8287。

**Overfitting 观察**：train BPR 从 0.1226 降到 0.0019，epoch2→3 validation 仅 +0.0006；
继续训练收益已很小，不建议第 4 epoch。

全量对比（Natural Filtered Test）：

| model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| MF v2 | 0.6763 | 0.7167 | 0.6198 | 0.6329 | 0.6147 |
| Dual-stream (full) | 0.7871 | 0.8342 | 0.6890 | 0.7044 | 0.6678 |
| **UniEduRec (full)** | **0.7997** | **0.8467** | **0.7069** | **0.7222** | **0.6871** |
| **SASRec (full)** | **0.8565** | **0.8845** | **0.7981** | **0.8072** | **0.7857** |

UniEduRec 全量高于 MF v2 / Dual-stream，但仍低于 SASRec；
Video 侧差距最大（0.5883 vs 0.8445），Problem 侧接近（0.8283 vs 0.8581）。

---

## 6. 消融状态

| 版本 | 实现 | 结果 |
|---|---|---|
| A SASRec | 统一序列 + causal self-attention | full test HR@5 **0.8565**（300k: 0.7419） |
| B Dual-stream | 双流 + 简单融合，无 candidate query | full test **0.7871**（300k: 0.5910） |
| C Dual-stream + Candidate-aware Multi-Query | = UniEduRec 当前实现 | full test **0.7997**（300k: 0.6865） |
| D Full UniEduRec | 当前无额外模块，**C = D** | full test **0.7997** |

按用户要求，没有为凑消融人为增加模块；C 与 D 保持一致。

---

## 7. 观察与剩余问题

1. **SASRec 仍是整体最强 baseline**（full 0.8565）；UniEduRec full 0.7997，高于 MF v2/Dual，但低于 SASRec。
2. **UniEduRec 的跨类型切片优于 SASRec**：
   - VP 0.5994 vs 0.4840；PV 0.5374 vs 0.4474；
   - 但仍低于 MF v2 的 VP 0.6722 / PV 0.5660。
3. **Video 侧**：SASRec 0.8266 明显最高；UniEduRec 0.5241。
4. **Type-balanced 下 Video 掉到 0.3217**，需要专门分析类型平衡下的候选查询行为。
5. **max_len=50 截断 73.96% 的历史**；长度敏感性未做。
6. 全量训练已完成（1,248,781 records，3 epochs）；300k 结果仅作历史对照。
7. candidate-aware 的开关消融（global / single-query / multi-query）尚未实现（task 7.4）。
8. 未做 3–5 seed 方差（task 8.4）。
9. 训练循环为自定义 AdamW，未复用 V1 optimizer/trainer（task 8.1）。

---

## 8. 结论

- 核心模型的**信息流、双流编码、candidate-aware 多查询、统一评分**已正确实现并通过单元测试；
- 全量结果证明模型可用，但尚未超过 SASRec；
- 下一阶段应优先：
  1. 分析 Video 侧差距与 max_len 截断；
  2. 实现 candidate-aware 开关消融；
  3. 做 max_len 50/100/200 敏感性；
  4. 分析 Type-balanced 下 Video 性能下降；
  5. 3–5 seeds。

---

## 9. OpenSpec 进度

```
6.1–6.3   [x]
7.1–7.3   [x]
7.4       [ ] 开关消融
8.1       [ ] 复用基础设施
8.2–8.3   [x]
8.4       [ ] 多种子

总进度：31/43
```
