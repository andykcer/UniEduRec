# UniEduRec V3 — Phase 6.7 Top-K 排序机制诊断

日期：2026-12-01
模型：Phase 6.6 三 Seed 的 Baseline / Course best checkpoints
数据：Natural–Filtered Test，n=312,760（1 positive + 99 fixed negatives）
输出：`data/processed/v3\phase6_7_topk_diagnostics\`

约束：仅离线诊断；不训练、不修改 checkpoint/候选池/负采样/评估协议。

---

## 0. 结论摘要

1. **Course 模型确实提高了 Video 的 pairwise margin / AUC，但 Top-5 边界上的 gained 与 lost 基本抵消。**
   - overall Gained / Lost：
     - 2026：14,241 / 13,562（net +679）
     - 2027：20,844 / 11,831（net +9,013）
     - 2028：14,809 / 15,150（**net -341**）
   - Video Gained / Lost：
     - 2026：3,159 / 3,671（net -512）
     - 2027：7,291 / 1,589（net +5,702）
     - 2028：3,596 / 3,754（net -158）
2. **变化主要发生在 Top-5 边界附近**：
   - overall near5-gained/lost：7,980/7,061、11,012/6,474、8,364/8,383；
   - 但仍有大量 Top-5 正例掉到 rank>10，抵消了 near5 的净收益。
3. **Course 提高了 Video 的 per-target margin**：
   - Video margin（positive − mean negative）：
     6.45→9.56、4.93→6.09、4.94→6.94（3/3 提升）；
   - Problem margin 混合（13.29→12.59、11.39→9.38、9.43→11.41），不稳定。
4. **Top-5 的类型构成发生系统性但非一致的变化**：
   - Video target 的 Top-5 中 Video 占比：
     - 2026：31.5% → 21.2%（更多 Problem 进入 Top-5）
     - 2027：26.3% → 34.5%（更多 Video 进入 Top-5）
     - 2028：32.2% → 25.5%
   - 2027 的增益不是“Problem 更容易进入”，而是 Video 挤压减少；2026/2028 相反。
5. **同 Course 竞争极少，无法解释总体差距**：
   - 37,284 个 Video target 中仅 **162 个**有同 Course Video negative（0.43%）；
   - 同 Course negative slots 163；Course 模型 Top-5 中同 Course 负例率 59.5%/66.3%/54.6%，
     baseline 55.2%/49.7%/57.1%；样本太小，只能作为弱证据。
6. **困难 Video negative 的构成没有稳定向“更易”方向改变**：
   - Top-5 Video negative 中 course_signal=yes 约 83–86%，unmapped 约 9.5–10.7%，
     train positive=0 约 27–39%，pop=1/2-5 仍占较大比例；
   - Course 模型在 2026/2028 减少了 Top-5 Video slots，2027 反而增加；
   - 没有稳定的“高 popularity Video 被系统性压低”的证据。

---

## 1. Positive Rank Migration

排名规则与评估器一致：`rank = 1 + #(negative score > positive score)`；ties favor positive。
Top-K 内部排序使用 score desc + 原始候选顺序，两个模型一致。

### 1.1 Overall / Video / Problem

| Group | Seed | Both Hit | Gained | Lost | Both Miss | Net | ΔHR@5 | Δrank mean | near5 gained/lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Overall | 2026 | 236,074 | 14,241 | 13,562 | 48,883 | +679 | +0.22pp | +0.436 | 7,980 / 7,061 |
| Overall | 2027 | 231,829 | 20,844 | 11,831 | 48,256 | +9,013 | +2.88pp | -0.696 | 11,012 / 6,474 |
| Overall | 2028 | 234,257 | 14,809 | 15,150 | 48,544 | -341 | -0.11pp | +0.205 | 8,364 / 8,383 |
| Video | 2026 | 19,293 | 3,159 | 3,671 | 11,161 | -512 | -1.37pp | +3.521 | 1,970 / 1,847 |
| Video | 2027 | 19,063 | 7,291 | 1,589 | 9,341 | +5,702 | +15.29pp | -6.064 | 3,349 / 992 |
| Video | 2028 | 19,183 | 3,596 | 3,754 | 10,751 | -158 | -0.42pp | +0.554 | 2,090 / 2,145 |
| Problem | 2026 | 216,781 | 11,082 | 9,891 | 37,722 | +1,191 | +0.43pp | +0.018 | 6,010 / 5,214 |
| Problem | 2027 | 212,766 | 13,553 | 10,242 | 38,915 | +3,311 | +1.20pp | +0.031 | 7,663 / 5,482 |
| Problem | 2028 | 215,074 | 11,213 | 11,396 | 37,793 | -183 | -0.07pp | +0.158 | 6,274 / 6,238 |

直接观察：

- Video 的 Top-5 变化在 2026/2028 是负净；2027 强正净；
- 2026/2028 的 near5-gained 略高于 near5-lost，但更远排名的 lost 抵消了它；
- 2027 的 near5 net 大幅正，且整体 rank mean 改善。

### 1.2 分组

| Group | Seed | ΔHR@5 | Net Gained | Δrank mean |
|---|---:|---:|---:|---:|
| pop=1 | 2026 | -4.55pp | -109 | +11.692 |
| pop=1 | 2027 | +14.45pp | +346 | -8.400 |
| pop=1 | 2028 | -2.05pp | -49 | +1.491 |
| pop=2-5 | 2026 | -4.14pp | -246 | +9.563 |
| pop=2-5 | 2027 | +14.91pp | +885 | -8.183 |
| pop=2-5 | 2028 | -2.46pp | -146 | +1.706 |
| train pos=0 | 2026 | -5.21pp | -422 | +13.659 |
| train pos=0 | 2027 | +12.60pp | +1,020 | -8.817 |
| train pos=0 | 2028 | -1.63pp | -132 | +2.041 |
| train pos=1 | 2026 | -2.90pp | -160 | +3.957 |
| train pos=1 | 2027 | +22.03pp | +1,217 | -8.863 |
| train pos=1 | 2028 | 0.00pp | 0 | -0.072 |
| Course >100 | 2026 | +0.86pp | +191 | +0.365 |
| Course >100 | 2027 | +14.92pp | +3,326 | -4.324 |
| Course >100 | 2028 | +0.85pp | +189 | -0.085 |
| VV | 2026 | -1.37pp | -424 | +3.496 |
| VV | 2027 | +15.41pp | +4,755 | -6.016 |
| VV | 2028 | -0.26pp | -81 | +0.466 |
| VP | 2026 | +1.18pp | +39 | +0.094 |
| VP | 2027 | +2.02pp | +67 | +0.302 |
| VP | 2028 | +0.69pp | +23 | +0.317 |
| PV | 2026 | -1.37pp | -88 | +3.637 |
| PV | 2027 | +14.75pp | +947 | -6.294 |
| PV | 2028 | -1.20pp | -77 | +0.978 |
| PP | 2026 | +0.42pp | +1,152 | +0.018 |
| PP | 2027 | +1.19pp | +3,244 | +0.028 |
| PP | 2028 | -0.08pp | -206 | +0.156 |

### 1.3 Top-5 边界观察

- Overall near5-gained / lost 约 8–11k / 6.5–8.4k；Top-5 边界交换量很大；
- Video 2026：near5 net +123，但总 net -512；
- Video 2027：near5 net +2,357，总 net +5,702；
- Video 2028：near5 net -55，总 net -158。

结论：**Course 不是简单“把正例推到 Top-5”**。它在边界附近大量交换，方向由 Seed 的训练波动决定。

---

## 2. Top-K Hard Negative

Top-5 负例中的属性（Video target；分母为 Top-5 中 Video 槽数）：

| Seed | Model | Video Top5 slots | course_signal=yes | unmapped | train pos=0 | train pos=1 | pop=1 | pop=2-5 | pop>1000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026 | Baseline | 58,683 | 85.1% | 9.5% | 38.5% | 29.7% | 21.1% | 33.3% | 0.42% |
| 2026 | Course | 39,438 | 86.2% | 9.6% | 26.9% | 31.3% | 16.8% | 30.2% | 0.71% |
| 2027 | Baseline | 49,097 | 85.3% | 9.5% | 37.9% | 29.4% | 20.8% | 32.9% | 0.43% |
| 2027 | Course | 64,297 | 83.7% | 10.2% | 38.7% | 29.3% | 21.6% | 32.6% | 0.44% |
| 2028 | Baseline | 60,019 | 84.3% | 9.9% | 40.8% | 28.7% | 21.4% | 33.9% | 0.39% |
| 2028 | Course | 47,552 | 83.2% | 10.7% | 38.1% | 28.7% | 19.9% | 32.2% | 0.43% |

观察：

- Course 模型在 2026/2028 **减少了 Video 在 Top-5 的出现**（更多 Problem 候选进入），
  2027 反而增加；这不是一致的“Problem 更容易”效应。
- 高 popularity（>1000）Video 在 hard negative 中始终 **<1%**；
  hard negative 主要仍是 pop=1/2-5、有 Course 信号、train pos=0/1 的 Video。
- unmapped 约 9.5–10.7%，没有明显变化。
- 同 Course 的 hard negative 极少（见 §3）。

关于“Course 是否减少高 popularity Video 挤压”：

- 没有稳定证据。pop=1/2-5 的 Top-5 份额在 2026/2028 略降，在 2027 基本不变/略升；
- >1000 的份额始终极小；
- 主要变化是 Video Top-5 槽位数量本身（由统一排序空间中的竞争决定），
  而不是高 popularity negative 被系统性压低。

---

## 3. Same-Course Competition

Video target 中同 Course negative：

```
n_video_targets = 37,284
targets_with_same_course_negative = 162 (0.43%)
same_course_negative_slots = 163
```

| Seed | Model | same-course Top5 slots | Top5 rate given same-course | mean same-course negatives/target |
|---|---:|---:|---:|---:|
| 2026 | Baseline | 90 | 55.2% | 0.00437 |
| 2026 | Course | 97 | 59.5% | 0.00437 |
| 2027 | Baseline | 81 | 49.7% | 0.00437 |
| 2027 | Course | 108 | 66.3% | 0.00437 |
| 2028 | Baseline | 93 | 57.1% | 0.00437 |
| 2028 | Course | 89 | 54.6% | 0.00437 |

- 同 Course 负例只有 163 个，覆盖率 0.43%；**分析能力有限**；
- Course 模型在 2026/2027 提高同 Course Top-5 rate，2028 基本不变/略降；
- 不能据此得出“Course 缓解/加剧同课程竞争”的强结论。

---

## 4. Score Distribution

Absolute scores不可跨模型直接比较（Course 在 2026/2027 的整体分数尺度明显下移）。
更有意义的是 per-target margin：

| Seed | Model | Video pos mean | Video neg mean | Video margin |
|---|---:|---:|---:|---:|
| 2026 | Baseline | -3.99 | -10.44 | 6.45 |
| 2026 | Course | -59.82 | -69.38 | **9.56** |
| 2027 | Baseline | 2.62 | -2.31 | 4.93 |
| 2027 | Course | -15.33 | -21.43 | **6.09** |
| 2028 | Baseline | 7.00 | 2.07 | 4.94 |
| 2028 | Course | 11.68 | 4.74 | **6.94** |

- Video margin 3/3 提升：Course 确实把正例与 Video negatives 的整体间隔拉大；
- Problem margin 混合：13.29→12.59、11.39→9.38、9.43→11.41；
- 因此“AUC 提升但 HR 不升”不是因为没有改善 margin，而是 margin 改善没有稳定超过 Top-5 的竞争阈值。

Top-5 类型构成（Video target 的 5 个槽位）：

| Seed | Baseline Video share | Course Video share |
|---|---:|---:|
| 2026 | 31.5% | 21.2% |
| 2027 | 26.3% | 34.5% |
| 2028 | 32.2% | 25.5% |

Problem target 的 Top-5 中 Problem 占比也大多上升（2026/2027/2028 均上升），
说明统一评分空间的类型竞争发生了变化，但不能直接归因于 Problem embedding（Course 只作用于 Video）。

---

## 5. 机制解释

**直接观察：**

1. Course 提高了 Video per-target margin / pairwise AUC（3/3）。
2. 但 Top-5 gained/lost 在 2/3 Seed 接近抵消，Video net 为负（2026/2028）。
3. Top-5 变化大量发生在边界；near5 的净收益不足以抵消落到 rank>10 的损失。
4. Top-5 类型构成变化方向随 Seed 反转，并非系统性改善。
5. 高 popularity Video 在 hard negative 中占比极低；困难负例主要是冷门/中低 popularity 且有 Course 信号的 Video。
6. 同 Course 负例极少（0.43%），不是总体机制。

**机制假设（需要更多实验验证）：**

- Course embedding 改善了 Video **局部 pairwise 排序**，但没有系统性降低
  “Top-5 内最难 Video negative”的分数；
- 统一评分空间的类型竞争被改变，2026/2028 更多 Problem 进入 Top-5，
  2027 更多 Video 进入 Top-5；这由训练轨迹/Seed 差异主导；
- 绝对 score scale 变化很大，Top-5 阈值附近的 tie/竞争关系对训练波动非常敏感；
- Seed2027 的基线 Video HR 本身异常低（0.5539），其+15.29pp 更像一次全局训练波动，
  而不是可传播的 Course 机制。

---

## 6. 三 Seed 汇总

| Metric | 2026 | 2027 | 2028 | Mean | Std | 正方向 |
|---|---:|---:|---:|---:|---:|---:|
| overall ΔHR@5 | +0.22pp | +2.88pp | -0.11pp | +1.00pp | 1.64pp | 2/3 |
| Video ΔHR@5 | -1.37pp | +15.29pp | -0.42pp | +4.50pp | 9.36pp | 1/3 |
| Video Δrank mean | +3.521 | -6.064 | +0.554 | -0.663 | 4.907 | 1/3 改善（越低越好） |
| overall Gained/Lost net | +679 | +9,013 | -341 | +3,117 | 5,131 | 2/3 |
| Video near5 gained | 1,970 | 3,349 | 2,090 | 2,470 | 764 | 3/3 |
| Video near5 lost | 1,847 | 992 | 2,145 | 1,661 | 599 | — |

（Video Δrank mean 的 2/3 正方向表示 2026/2028 变差、2027 改善；方向并非一致。）

---

## 7. 最终回答

### 1. Course 为什么 AUC 上升但 Top-5 不稳定？

Course 拉大了正例与 Video negatives 的 **per-target margin**（3/3），
但 Top-5 边界的 gained/lost 大量抵消；2026/2028 Video net 为负，2027 才大幅正。

### 2. Course 是否减少高 popularity Video 的挤压？

**没有稳定证据。**
hard negative 中 >1000 popularity 始终 <1%；pop=1/2-5 的 Top-5 份额变化方向不一致。

### 3. 是否减少同 Course 错误竞争？

**无法下结论。** 同 Course 负例仅 163 个、覆盖 0.43%；Top-5 率 49.7–66.3%，样本太小。

### 4. 是否让 Problem 候选更容易进入 Top-5？

**方向不一致。**
Video target 的 Top-5 Video 占比：2026/2028 下降（Problem 更多），2027 上升；
不能归因于 Problem 表示变化（Course 只作用于 Video）。

### 5. 是否只是重排负例，没有改善正例 Top-5？

**大量是重排。**
Gained/Lost 数量很大（overall 14–21k / 12–15k），near5 交换 6.5–11k；
净收益只在 2027 明显，2026/2028 基本抵消或为负。

### 6. Top-5 hard negative 类型构成是否系统性变化？

**没有稳定的系统性变化。**
Course 改变了 Video/Problem 槽位数量和训练轨迹，但 hard negative 仍以
冷门/中低 popularity、有 Course 信号、train pos=0/1 的 Video 为主。

---

## 8. 文件

```
rank_migration.csv
rank_migration_summary.csv
hard_negative_analysis.csv
hard_negative_changes.csv
topk_type_composition.csv
score_distribution.csv
same_course_competition.csv
per_seed_summary.csv
paired_summary.csv
diagnostics_manifest.json
per_target_{seed}_{model}.parquet
```

日志：`.\logs\phase6_7_topk_diagnostics\topk.log`

---

## 9. 限制

- 3 Seeds，不能把 3×312,760 条 target 拼接当独立样本做显著性；
- Top-K 变化包含大量训练轨迹/Seed 波动；
- 同 Course 负例样本仅 163，不能做强推断；
- Score 绝对值跨模型不可比，只使用 per-target margin/rank；
- 本阶段只诊断，不训练、不改 checkpoint。
