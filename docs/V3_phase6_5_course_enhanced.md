# UniEduRec V3 — Phase 6.5 Course-enhanced 最小消融

日期：2026-11-30
实验：Baseline UniEduRec vs UniEduRec + Course embedding
Checkpoint：`phase6_5_course_enhanced/uniedurec_course_best.pt`（不覆盖原 checkpoint）
数据：Phase 5 冻结 `training_pairs.parquet`（1,248,781）、Phase 3 Natural–Filtered Test（312,760）

---

## 0. 结论摘要

1. **Course embedding 改善了 Video 整体排序：**
   - Video HR@5 **0.5883 → 0.6570（+6.87pp）**；
   - Video NDCG@5 **0.4537 → 0.5261（+7.24pp）**；
   - Video per-target AUC **0.7572 → 0.7828**。
2. **长尾明显改善：**
   - pop=1 HR@5 **0.1979 → 0.2530（+5.51pp）**；
   - pop=2-5 **0.2808 → 0.3464（+6.55pp）**；
   - pop=6-20/21-100 分别 +8.60/+9.16pp。
3. **无正例训练 Video 改善：**
   - train pos=0 HR@5 **0.1306 → 0.1982（+6.76pp）**；
   - train pos=1 **0.4017 → 0.4922（+9.05pp）**。
4. **Overall 小幅改善，但 Problem 轻微退化：**
   - Overall HR@5 **0.7997 → 0.8052（+0.55pp）**；
   - Problem HR@5 **0.8283 → 0.8252（-0.31pp）**；
   - VP（history Video → target Problem）HR@5 **0.7323 → 0.7160（-1.63pp）**。
5. **matched AUC 改善：** 0.6100 → **0.6453（+3.53pp）**，但长尾 matched AUC 仍低。
6. **收益与 Course 信号强度的关系是“部分支持”：**
   - Course 信号 6-20/21-100/>100 组 +5.9/+7.3/+7.4pp；
   - 1/2-5 弱信号组几乎无改善（+0.4/+0.2pp），AUC 甚至下降；
   - **但 unused（fallback）组也 +4.81pp**，说明存在重训/训练动态混杂，不能把所有提升都归因于 Course。

---

## 1. 实现

只改 Video item representation：

```
e_v = e_v_ID + 0.1 * e_course(v)
```

- `UniEduRecModel.item_representation()` hook：默认返回 ID embedding；
- `UniEduRecCourseModel` 覆盖该 hook，只在 `type==Video` 且 `course_idx>0` 时加 Course；
- 历史编码与候选表示都走同一个 `item_representation()`，不会出现“只改候选、不改历史”；
- Problem 的 `course_idx` 全为 0，Problem embedding / 结构不变；
- Course embedding 维度 64，零初始化，`padding_idx=0`；
- α=0.1 固定；
- Course embedding 只由训练 BPR 更新，不使用 Validation/Test。

Course 映射：独立稳定映射，索引 1..1,606，0=fallback。

---

## 2. Course 映射与使用统计

与 Phase 6.4 对齐：

```
候选 Video                 68,766
Course 映射                61,506
无映射                     7,260
候选 ccid 多 Course        0
Course 总数                2,329
零信号 Course              694
singleton Course           150
有效 Course（>=2 Video 且有正例） 1,606
使用 Course embedding 的 Video 55,087 / 68,766 = 80.11%
cold Video                 42,007
cold 使用 Course embedding 30,301 / 42,007 = 72.13%
```

有效 Course 的正例桶：

```
1: 153 | 2-5: 440 | 6-20: 525 | 21-100: 353 | >100: 135
```

审计结果：

- `problem_course_idx_max = 0`；
- `course_videos = 55,087`；
- `course_problems = 0`；
- 单元测试：**9 passed**（空历史/padding、候选与历史双路径、Problem 不变、fallback、Course 梯度）。

---

## 3. 训练

配置与 Phase 6 full 一致：

```
records 1,248,781 | epochs 3 | batch 128 | d 64 | layers 2 | heads 4 | max_len 50
AdamW lr 1e-3 wd 1e-6 | BPR 1+4 | seed 2026 | alpha 0.1
```

| epoch | train BPR | val HR@5 | val Video HR@5 | val Problem HR@5 |
|---:|---:|---:|---:|---:|
| 1 | 0.1215 | 0.8177 | 0.6948 | 0.8276 |
| 2 | 0.0106 | **0.8312** | **0.7229** | 0.8399 |
| 3 | 0.0016 | 0.8298 | 0.7030 | 0.8401 |

- best checkpoint：**epoch 2**（Validation Filtered HR@5 0.8312）；
- 训练稳定性：
  - loss / params / gradients / scores 全部 finite；
  - Course embedding 非零行：**1,606**；
  - Course 梯度非零行：**138–147**；
  - Video ID grad rows 1,285–1,428；Problem ID grad rows 5,805–5,862；
  - score check 25,600 个分数，NaN/Inf=0。

---

## 4. 评估：Overall / Video / Problem

Natural–Filtered Test，n=312,760。

| 指标 | Baseline | Course | 差值 |
|---|---:|---:|---:|
| Overall HR@5 | 0.7997 | **0.8052** | **+0.55pp** |
| Overall HR@10 | 0.8467 | 0.8504 | +0.37pp |
| Overall NDCG@5 | 0.7069 | 0.7098 | +0.29pp |
| Overall NDCG@10 | 0.7222 | 0.7246 | +0.24pp |
| Overall MRR | 0.6871 | 0.6887 | +0.16pp |
| **Video HR@5** | 0.5883 | **0.6570** | **+6.87pp** |
| Video HR@10 | 0.7182 | 0.7644 | +4.62pp |
| Video NDCG@5 | 0.4537 | 0.5261 | +7.24pp |
| Video NDCG@10 | 0.4959 | 0.5610 | +6.51pp |
| Video MRR | 0.4376 | 0.5057 | +6.81pp |
| Video per-target AUC | 0.7572 | 0.7828 | +2.56pp |
| **Problem HR@5** | 0.8283 | 0.8252 | **-0.31pp** |
| Problem NDCG@5 | 0.7412 | 0.7347 | -0.65pp |
| Problem MRR | 0.7209 | 0.7135 | -0.74pp |

Transition：

| slice | Baseline | Course | 差值 |
|---|---:|---:|---:|
| VV | 0.5830 | 0.6560 | **+7.30pp** |
| VP | 0.7323 | 0.7160 | **-1.63pp** |
| PV | 0.6140 | 0.6618 | +4.78pp |
| PP | 0.8295 | 0.8265 | -0.30pp |

- Video 收益主要来自 VV 和 PV（Video target）；
- VP（Video 历史 → Problem target）出现 -1.63pp，需要关注；
- Problem 整体轻微退化，但未出现灾难性下降。

Validation 复算：

| model | Val HR@5 | Val Video HR@5 | Val Problem HR@5 |
|---|---:|---:|---:|
| Baseline | 0.8293 | 0.6557 | 0.8433 |
| Course | 0.8312 | 0.7229 | 0.8399 |

---

## 5. Popularity 分组（Video, Natural Filtered）

| bucket | n | Baseline HR@5 | Course HR@5 | ΔHR@5 | Baseline AUC | Course AUC |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2,395 | 0.1979 | **0.2530** | **+5.51pp** | 0.4251 | 0.4447 |
| 2-5 | 5,936 | 0.2808 | **0.3464** | **+6.55pp** | 0.5327 | 0.5566 |
| 6-20 | 8,638 | 0.4745 | 0.5605 | +8.60pp | 0.6953 | 0.7299 |
| 21-100 | 9,480 | 0.6574 | 0.7489 | +9.16pp | 0.8263 | 0.8580 |
| 101-1000 | 8,517 | 0.8447 | 0.8927 | +4.80pp | 0.9292 | 0.9478 |
| >1000 | 2,318 | 0.9789 | 0.9875 | +0.86pp | 0.9924 | 0.9952 |

- 长尾 pop=1/2-5 明确改善；
- 中段 6-20/21-100 提升最大；
- 热门 >1000 接近饱和，提升小。

---

## 6. Train positive count 分组（Video）

| train pos | n | Baseline HR@5 | Course HR@5 | Δ | Baseline AUC | Course AUC |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 8,093 | 0.1306 | **0.1982** | **+6.76pp** | 0.3980 | 0.4322 |
| 1 | 5,524 | 0.4017 | **0.4922** | **+9.05pp** | 0.6774 | 0.7089 |
| 2-5 | 9,354 | 0.6219 | 0.7279 | +10.61pp | 0.8129 | 0.8494 |
| 6-20 | 7,367 | 0.8359 | 0.8915 | +5.57pp | 0.9268 | 0.9432 |
| 21-100 | 4,178 | 0.9505 | 0.9718 | +2.13pp | 0.9785 | 0.9855 |
| >100 | 2,768 | 0.9801 | 0.9884 | +0.83pp | 0.9931 | 0.9969 |

最关键的 cold-start 组（train pos=0/1）分别 +6.76pp / +9.05pp；
但所有组都有提升，且 2-5 组提升最大，不是“只管 cold”。

---

## 7. Course 信号分组（Video）

只统计 `course_used=1` 的 target，按 Course 训练正例数分组：

| Course pos | n | Baseline HR@5 | Course HR@5 | Δ | Baseline AUC | Course AUC |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 228 | 0.1272 | 0.1316 | +0.44pp | 0.4164 | 0.4043 |
| 2-5 | 886 | 0.1309 | 0.1332 | +0.23pp | 0.4381 | 0.3911 |
| 6-20 | 2,804 | 0.2133 | 0.2725 | +5.92pp | 0.5109 | 0.5115 |
| 21-100 | 8,297 | 0.3631 | 0.4364 | +7.33pp | 0.6187 | 0.6563 |
| >100 | 22,286 | 0.7484 | 0.8224 | +7.40pp | 0.8612 | 0.8908 |
| unused/fallback | 2,783 | 0.5390 | 0.5871 | +4.81pp | 0.7147 | 0.7232 |

解释：

- Course 信号 1/2-5 的弱 Course 基本没有收益，AUC 甚至下降；
- 6-20 以上才有明确收益，且 21-100/>100 收益约 7pp；
- **unused 组也提升 4.81pp**，说明重训/训练动态/共享模型变化有贡献，不能把全部提升归因于 Course embedding；
- “Course 信号越强收益越大”只得到部分支持：弱信号无收益，强信号有收益，但 unused 也提升。

---

## 8. Matched AUC

同一 popularity 桶的 Video negatives：

| model | matched targets | coverage | matched negatives | matched AUC |
|---|---:|---:|---:|---:|
| Baseline | 16,746 | 44.91% | 27,970 | 0.6100 |
| Course | 16,746 | 44.91% | 27,970 | **0.6453** |
| Δ | — | — | — | **+3.53pp** |

- matched AUC 改善，但 0.645 仍远低于 natural AUC（0.7828）；
- 长尾 Video 的类内区分仍然困难。

---

## 9. 最终回答

### 1. Course embedding 是否改善 Video 整体排序？

**是。**
Video HR@5 +6.87pp，NDCG@5 +7.24pp，per-target AUC +2.56pp。

### 2. 是否改善 popularity=1、2-5 的长尾 Video？

**是。**
pop=1 +5.51pp，pop=2-5 +6.55pp；matched AUC +3.53pp。
但 pop=1 matched AUC 仍只有 0.4447，长尾没有解决。

### 3. 是否改善 train positive count=0 的 Video？

**是。**
train pos=0 HR@5 +6.76pp（AUC +3.42pp）；
train pos=1 +9.05pp。

### 4. Course 训练信号越强，收益是否越明显？

**部分支持，但有混杂。**
1/2-5 弱信号组几乎无收益；6-20/21-100/>100 组 +5.9/+7.3/+7.4pp。
但 unused/fallback 组也 +4.81pp，说明存在重训/训练动态贡献，不能过度归因。

### 5. 是否牺牲 Problem 推荐性能？

**有轻微退化。**
Problem HR@5 -0.31pp，NDCG@5 -0.65pp；
VP slice -1.63pp，是需要继续监控的主要副作用。
Overall 仍因 Video 提升而 +0.55pp。

### 6. 是否值得进入 3–5 seeds 正式实验？

**值得，但必须是配对多 seed，并包含副作用监控。**

原因：

- Video、长尾、cold-start 都有明确正向；
- matched AUC 改善；
- 但 Problem 轻微退化、unused 组也提升，存在训练动态混杂；
- 需要用同 seed 的 Baseline/Course 配对确认稳定性，并报告 Problem/VP 是否稳定退化。

建议：

- 3–5 个 seed，配对训练 Baseline 和 Course；
- 报告 mean ± std、paired difference；
- 重点监控 Video pop1/2-5、train pos=0/1、Problem HR@5、VP slice、matched AUC；
- 不根据 Test 调 α；α 固定 0.1。

---

## 10. 产物

```
data/processed/v3\phase6_5_course_enhanced\
  uniedurec_course_best.pt
  uniedurec_course_last.pt
  course_mapping_stats.json
  training_log.json
  training_audit.json
  validation_metrics.json
  test_metrics.json
  test_metrics_baseline.json
  test_metrics_course.json
  comparison_results.csv
  comparison_results.json
```

日志：

```
.\logs\phase6_5_course_enhanced\full_train.log
.\logs\phase6_5_course_enhanced\eval.log
```

未覆盖 `phase6_full/uniedurec_best.pt`；未修改冻结数据/负采样/候选池；所有产物在 E 盘。
