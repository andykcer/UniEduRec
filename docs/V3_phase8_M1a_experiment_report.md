# UniEduRec V3 — Phase 8B M1a 实验报告

日期：2026-12-02
状态：**M1a 已实现、训练、评估；未进入 M1b/M2/M3/M4**
约束：未修改冻结数据、候选池、负采样、1:99 评估协议。

---

## 0. 结论摘要

1. M1a 在冻结协议下 **Natural Test HR@5 = 0.931846**，M0 Baseline = 0.798171；
   总体 +13.37pp。Video +30.88pp，Problem +11.00pp。
2. **但这不是一个可以直接归因于“序列建模改进”的结果**。只读消融显示：
   - 去掉 age（保留 Course/Exercise）：HR@5 从 **0.931846 → 0.868353**（-6.35pp）；
   - 去掉 Course/Exercise（保留 age）：**0.598056**；
   - 两者都去掉：**0.598056**。
   M1a 的收益主要来自 **candidate 的 Course/Exercise 静态 side info**，time-gap 有正贡献
   但 side path 是主导。该模式在 Natural 随机负样本下构成明显的 **side-info shortcut**。
3. 未发现 target outcome 泄漏：
   - 未使用 watched_union_s / n_segments / is_correct / attempts / score / watch ratio /
     Problem Concept / Problem Course / context_id-as-Concept；
   - Course/Exercise 是候选资源的静态元数据；age 只用 target 之前的历史时间戳。
4. 因此：**M1a 实验有效，但不建议直接进入 M2**。M2 的 feature interaction 会进一步放大
   side shortcut。应先做 side-matched negative / 重新训练 no-side 诊断，再决定是否升级。
5. **Time-gap 正常工作**：按已确认边界实现，age=0 是有效桶，首历史事件不强制设为0；
   age 消融下降 6.35pp，说明有实际作用，但不是主导因素。

---

## 1. 实现与验证

### 代码

```
src/model_v3/phase8/
  side_features.py   # Course/Exercise maps, target-relative-age buckets
  data.py            # M1a training arrays
  m1a_model.py       # Course+Exercise+age model
  m1a_scorer.py      # scorer with age/side
scripts/
  phase8_m1a_benchmark.py
  phase8_m1a_train.py
  phase8_m1a_eval.py
  phase8_m1a_ablate.py
  phase8_m1a_agecheck.py
configs/phase8/m1a.yaml
tests/test_phase8_m1a.py
```

保留原 Baseline 代码和 Checkpoint；未覆盖。

### 时间边界实现

`age_seconds = target_ts_epoch - history_event_ts_epoch`，只使用 `event_idx < target` 的历史；
每条历史事件按当前 target 时间独立计算。桶：

```
0 padding/invalid
1 age=0
2 (0,60]
3 (60,300]
4 (300,1800]
5 (1800,7200]
6 (7200,21600]
7 (21600,86400]
8 (86400,604800]
9 (604800,+∞)
```

首历史事件使用真实 age；age=0 进入 bucket 1；padding 才是 bucket 0；
同 timestamp 沿用既有 `(ts,type,item)` tie-break。

### 单元测试

`pytest tests/test_phase8_m1a.py`：**6 passed**。

覆盖：
Course/Exercise 映射、Unknown、双流、age=0 vs padding、首历史真实 age、
时间桶边界、双历史均参与、统一 score head、Baseline 公共参数完全一致。

---

## 2. 初始化与公平性

- Baseline/M1a 使用同一 seed（2026）。
- 公共 63 个 state keys 显式复制到 M1a。
- 新 Course/Exercise/age embedding 在复制后创建，不消耗公共 RNG。
- **init_max_abs_diff = 0.0**。
- M1a 参数：106,650,113；Baseline checkpoint：95,075,201（+11,574,912，+12.17%）。
- 未覆盖原 Baseline checkpoint。

初始化审计：`phase8_experiments/m1a_initialization_audit.json`。

---

## 3. GPU Benchmark（GTX 1650 4GB，Batch 128）

| 指标 | Baseline | M1a |
|---|---:|---:|
| params | 95.18M | 106.65M |
| GPU step | 0.1502s | 0.1468s |
| peak allocated | 2,086 MiB | 2,075 MiB |
| peak reserved | 2,302 MiB | 2,188 MiB |
| OOM | 否 | 否 |

M1a 训练实际峰值 allocated **2,272 MiB**，训练时 free≈536 MiB；
没有 OOM，没有降低 batch，没有改协议。

Benchmark 文件：`phase8_experiments/m1a_benchmark.json`。

---

## 4. 训练

配置：seed 2026，3 epochs，batch 128，AdamW，lr 1e-3，BPR，
1 positive + 4 training negatives（与 Phase6.6 相同），max_len 50。

| Epoch | train loss | Val HR@5 | Video HR@5 | Problem HR@5 | 秒 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.0580 | **0.938996** | 0.928605 | 0.939835 | 1,860 |
| 2 | 0.0041 | 0.935564 | 0.920342 | 0.936793 | 1,730 |
| 3 | 0.0008 | 0.925100 | 0.888900 | 0.928100 | 1,731 |

最佳 epoch = 1（完整 Validation HR@5 0.938996）。
总训练时间 **5,321s ≈ 1.48h**；Baseline seed2026 为 4,908s（+8.4%）。

Checkpoint：`m1a_best.pt`、`m1a_last.pt`；未覆盖 Baseline。

---

## 5. Test 结果（Natural，Filtered 主口径）

| 指标 | M0 Baseline | M1a | Δ |
|---|---:|---:|---:|
| HR@5 | 0.798171 | **0.931846** | +0.133674 |
| HR@10 | 0.847944 | 0.955525 | +0.107581 |
| NDCG@5 | 0.701173 | 0.876863 | +0.175690 |
| NDCG@10 | 0.717367 | 0.884591 | +0.167224 |
| MRR | 0.680425 | 0.863637 | +0.183212 |
| Video HR@5 | 0.615921 | **0.924767** | +0.308846 |
| Problem HR@5 | 0.822838 | **0.932804** | +0.109966 |

Transition：

| Transition | M0 HR@5 | M1a HR@5 |
|---|---:|---:|
| VV | 0.612371 | 0.949193 |
| VP | 0.711480 | 0.732628 |
| PV | 0.632980 | 0.807381 |
| PP | 0.824192 | 0.935238 |

- Validation 0.938996 → Test 0.931846，下降约 0.72pp；没有明显过拟合。
- **VP 只提升约 2.1pp；VV/PV/PP 提升更大**，与 side-info 主要帮助同类型/同容器候选一致。
- Test checkpoint 固定为完整 Validation 选出的 epoch 1；Test 没有参与选模。

---

## 6. 流行度与冷启动

Video target 按训练集流行度（per-target HR@5）：

| target_popularity | M0 | M1a |
|---|---:|---:|
| 1 | 0.2430 | 0.8092 |
| 2–5 | 0.3213 | 0.8565 |
| 6–20 | 0.5091 | 0.9010 |
| 21–100 | 0.6829 | 0.9478 |
| 101–1000 | 0.8633 | 0.9832 |
| >1000 | 0.9707 | 0.9987 |

按训练正样本数：

| train_pos_count | M0 | M1a |
|---|---:|---:|
| 0 | 0.1872 | 0.8066 |
| 1 | 0.4453 | 0.9012 |
| 2–5 | 0.6521 | 0.9446 |
| 6–20 | 0.8467 | 0.9780 |
| 21–100 | 0.9469 | 0.9974 |
| >100 | 0.9736 | 0.9989 |

**冷启动组（train_pos=0）M1a 0.8066 vs Baseline 0.1872**：
side info 对冷启目标帮助极大，但这也是 shortcut 的直接证据。

---

## 7. Course / Exercise 覆盖率与实际使用

### 7.1 候选资源

| 资源 | 覆盖 | 比例 |
|---|---:|---:|
| Candidate Video with Course | 61,506 / 68,766 | 89.44% |
| Candidate Problem with Exercise | 971,119 / 1,349,042 | 71.99% |

### 7.2 Test target（模型实际 item_idx 口径）

| 资源 | 覆盖 | 比例 |
|---|---:|---:|
| Test Video target with Course | 16,089 / 20,043 | **80.27%** |
| Test Problem target with Exercise | 63,393 / 78,706 | **80.55%** |

注意：

- 原始 ccid 级审计给的是 Video target **93.44%**；但部分 target ccid 不在
  `id_map_items` 中（2,873 个 unique target 无 item_idx），模型实际可用 Course 覆盖只有
  **80.27%**。这是“审计覆盖率”和“模型实际使用率”的差异。
- Problem Exercise 实际覆盖 80.55%，略低于原始 81.59%。
- 缺失走 **Unknown index 0**；没有猜测、没有取第一条映射。
- n_courses = 3,299；n_exercises = 358,267；video items with course = 61,506；
  problem items with exercise = 971,119。

### 7.3 Unknown / 冷启动

- Video 约 19.7% test target Course 不可用；Problem 约 19.45% Exercise 不可用。
- 未出现 NaN/崩溃；Unknown 行不映射普通资源。
- train_pos=0 组仍然很高，说明模型主要依赖可见 side info，而不是历史行为本身。

---

## 8. 机制消融（只读，不训练）

| 输入 | HR@5 | Video HR@5 | Problem HR@5 |
|---|---:|---:|---:|
| full（Course+Exercise+age） | **0.931846** | 0.924767 | 0.932804 |
| no_age（只保留 side） | 0.868353 | 0.841407 | 0.872000 |
| no_side（只保留 age） | 0.598056 | 0.797259 | 0.571095 |
| neither | 0.598056 | 0.797259 | 0.571095 |
| M0 Baseline | 0.798171 | 0.615921 | 0.822838 |

解释：

- **side 是主导**：去掉 age 仍保留 0.8684；说明 M1a 的收益大部分来自 Course/Exercise。
- **age 有正贡献**：full 比 no_age 高 **6.35pp**；time-gap 不是装饰。
- **no_side / neither 低于 M0**：这是“从 side-trained 模型推理时强行去掉 side”得到的
  破坏性结果，不是重新训练的 ID-only 模型；不能把它当作 side 的真实无 side 对照。
- **side shortcut 风险**：Natural 负样本随机，Course/Exercise 可以强烈地区分正负样本；
  这不是 target outcome 泄漏，但会夸大“序列建模”的收益。
- 结果为 **post-hoc feature removal**，不改变 checkpoint、不改变评估协议。

---

## 9. Time-gap 是否正常发挥作用

正常实现，且消融有正作用：

- full 0.931846 → no_age 0.868353，**-6.35pp**；
- Video：0.924767 → 0.841407；
- Problem：0.932804 → 0.872000。

边界实现符合冻结定义：

- age=0 是有效 bucket 1；
- 首历史事件使用真实 age，不强制 0；
- padding 才是 bucket 0；
- 只用 target 之前的历史；
- 同 timestamp 沿用既有 tie-break；
- 空历史/缺失时间戳进入 0，不参与有效时间编码。

注意：age 是相对 target 时间，不是 target 行为结果；未使用 watched/is_correct/attempts。

---

## 10. 显存、性能与代价

| 项目 | Baseline | M1a |
|---|---:|---:|
| params | 95.08–95.18M | 106.65M |
| GPU step | 0.1502s | 0.1468s |
| peak allocated | 2,086 MiB | 2,075 MiB |
| peak reserved | 2,302 MiB | 2,188 MiB |
| 训练 3 epochs | 4,908s | 5,321s |
| Test scorer wall time（约） | 111s | 193s |

- M1a 训练显存与 Baseline 接近，4GB 卡未 OOM。
- 训练时间 +8.4%；Test scorer 因 age/feature 构造约 1.7× 慢，但仍在分钟级。
- 参数增加 11.57M，主要来自 Exercise table（11.46M）；
  Course 0.106M；age 0.00064M。

---

## 11. 结论与建议

### 是否值得继续进入 M2

**暂不建议。**

M1a 在冻结协议下提升了 13.37pp HR@5，但消融显示：

- side-only 0.8684；
- side 移除后 0.5981（破坏性，非公平重训）；
- age-only 加回约 +6.35pp。

也就是说，**大部分收益来自 candidate 的 Course/Exercise 静态信息**，而不是序列建模本身。
继续进入 M2（feature interaction / candidate-aware query）会把 side shortcut 进一步放大，
无法回答“用户行为序列建模是否真的改进”。

### 建议的下一步（等待 review）

1. **side-matched negative 诊断**：负样本按 Course/Exercise 匹配，衡量 side 的真实判别力；
2. **重新训练 no-side / side-only / age-only**（需要新实验授权），而不是 post-hoc 去掉 side；
3. 若仍要进入 M2，先冻结 M1a 结论，并把 M2 的收益与 side-matched 结果一起报告；
4. 不修改候选池、负采样、评估协议。

---

## 12. 产物

代码：

```
src/model_v3/phase8/side_features.py
src/model_v3/phase8/data.py
src/model_v3/phase8/m1a_model.py
src/model_v3/phase8/m1a_scorer.py
scripts/phase8_m1a_benchmark.py
scripts/phase8_m1a_train.py
scripts/phase8_m1a_eval.py
scripts/phase8_m1a_ablate.py
scripts/phase8_m1a_agecheck.py
configs/phase8/m1a.yaml
tests/test_phase8_m1a.py
```

实验：

```
data/processed/v3\phase8_experiments\
  m1a_best.pt
  m1a_last.pt
  m1a_training_log.json
  m1a_initialization_audit.json
  m1a_benchmark.json
  m1a_results.json
  m1a_results.csv
  m1a_ablation.json
  m1a_no_age.json
```

日志：

```
.\logs\phase8_m1a\
```

**Phase 8B 到此停止；不自动进入 M1b/M2/M3/M4。**
