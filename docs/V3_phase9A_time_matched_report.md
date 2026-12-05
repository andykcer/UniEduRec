# UniEduRec V3 — Phase 9A Time-matched Negative 诊断报告

日期：2026-12-03
状态：**诊断完成；未训练、未修改冻结数据/模型/主评估协议**
Seeds：2026 / 2027 / 2028

---

## 0. 结论摘要

1. 严格 time-matched negatives 覆盖率足够：
   - Video full_A **30,439/37,284 = 81.64%**；full_B **31,937 = 85.66%**；
   - Problem full_A **240,972/275,476 = 87.47%**；full_B **251,098 = 91.15%**。
2. **Time-only 相对 M0 的整体优势没有完全消失，但明显缩小且分型**：
   - 严格 A：**+2.48pp HR@5**（0.7475 → 0.7723），3/3 seeds 正；
   - 严格 B：**+3.43pp HR@5**（0.6960 → 0.7303），3/3 seeds 正。
3. **Video 与 Problem 结论相反**：
   - Video A：M0 0.2637 → M1a-T 0.2519，**−1.18pp**，0/3 seeds 正；
   - Video B：0.2308 → 0.2216，**−0.93pp**，0/3 正；
   - Problem A：0.8086 → 0.8380，**+2.94pp**，3/3 正；
   - Problem B：0.7552 → 0.7950，**+3.98pp**，3/3 正。
4. **Cold-start Video 收益没有保留**：
   - A：M0 1.57% → M1a-T 0.29%；
   - B：M0 1.80% → M1a-T 0.36%。
5. **因此不能把 Phase 8D 的 +4.74pp 当作统一的 Time-gap 收益**。
   严格匹配下，Video 的自然优势消失并反向，Problem 的收益保留；总体正值由 Problem 样本量主导。
6. 匹配后的资源流行度明显变化（尤其 Video），说明仍存在时间属性之外的混杂；
   本实验只能控制 **training first interaction time**，不能证明 Time-gap 的因果效应。

---

## 1. 时间字段审计

详见：

`docs/V3_phase9A_time_feature_audit.md`

关键事实：

- `catalog_video` / `catalog_problem` **没有创建/发布时间字段**；
- 可用时间代理只能是 **training split 的资源首次/最近交互时间**；
- Video candidate 覆盖率 **87.72%**；Problem **56.34%**；
- 目标正例覆盖率 Video 97.33%、Problem 96.20%；
- Video 有 3,716 个、Problem 有 11,947 个 target 的正例 first training interaction **晚于 target time**；
  这些不能作为 target 时刻已知属性，已排除；
- 不使用 valid/test 交互构造时间属性；
- 不使用 target 后的资源时间；
- `last interaction` 不作为主匹配属性（更容易含未来信息）。

---

## 2. 匹配策略

### 主属性

```
resource_time = first training interaction timestamp
valid only if resource_time <= target_ts
```

`catalog` 无发布时间，因此不称为发布时间；只称为 training-time proxy。

### A：时间分桶

- calendar quarter of first training interaction；
- 正负同 quarter；
- 排除正样本、已消费、候选池外、时间缺失/异常；
- strict full99：同 quarter 合法 negatives ≥99，无放回抽样 99；
- 没有 relaxed 主结果；full 不足的 target 不进入严格评估。

### B：时间距离

- 同类型候选按 `|first_neg - first_pos|` 最近；
- 严格条件：最近 99 个且最大距离 ≤ **30 天**；
- 最近邻扫描上限 100 个位置；超过上限仍不足 99 的 target 标记为未覆盖；
- 不由 Test HR 调整阈值；30 天为审计后事前阈值。

### 目标/负例约束

- 类型一致；
- 排除正样本；
- 排除 target 前已消费；
- 候选池外排除；
- 无放回；
- 无重复；
- 不静默删除 target，全部计数。

---

## 3. 匹配质量

### 3.1 覆盖

| Resource | targets | ok | unknown time | first > target | full_A | full_B |
|---|---:|---:|---:|---:|---:|---:|
| Video | 37,284 | 32,281 | 1,287 | 3,716 | **30,439 (81.64%)** | **31,937 (85.66%)** |
| Problem | 275,476 | 253,071 | 10,458 | 11,947 | **240,972 (87.47%)** | **251,098 (91.15%)** |

- `ok` = 正例时间有效、至少能构造匹配；full 覆盖率以全部原始 target 为分母；
- Unknown/after-target 不进入正式评估；
- A/B 的 target 集合不同，不能把 A/B 指标直接混在一个 target 集合上。

### 3.2 时间距离（天）

| Resource | before Natural | after A | after B |
|---|---:|---:|---:|
| Video | 48.41 | **11.92** | **0.49** |
| Problem | 67.21 | **19.54** | **0.008** |

严格匹配显著压缩正负资源时间距离；B 比 A 更严格。

### 3.3 流行度

| Resource | before | after A | after B |
|---|---:|---:|---:|
| Video | 18.06 | **129.42** | **151.68** |
| Problem | 136.73 | 133.89 | **188.65** |

**重要混杂**：严格时间匹配导致 Video negatives 流行度大幅上移；Problem B 也上移。
因此 matched 结果不是“只改变了时间距离”的纯净实验。

### 3.4 类型比例

Natural negatives 混合 Video/Problem；匹配后全部同 target 类型，这是设计使然。
Video target 的 negatives 全为 Video；Problem target 全为 Problem。

### 3.5 完整性

- 正样本未进入 negatives；
- 没有放回采样；
- 没有重复 negative；
- 没有从候选池外采样；
- matched 文件存在：
  `video_matched_negatives.parquet`、`problem_matched_negatives.parquet`。

---

## 4. M0 / M1a-T 评估

使用 Phase 8D 已有 checkpoint，不重新训练：

- M0 seeds 2026/2027/2028；
- M1a-T seeds 2026/2027/2028；
- M0/T 使用相同 target、相同正样本、相同 matched negatives；
- 同一协议内相同排序规则。

### 4.1 Overall（按实际 target 数加权）

| Protocol | M0 HR@5 | M1a-T HR@5 | Δ | 方向 |
|---|---:|---:|---:|---:|
| A strict | 0.7475 | **0.7723** | **+2.48pp** | 3/3 |
| B strict | 0.6960 | **0.7303** | **+3.43pp** | 3/3 |

Per-seed：

| Protocol | Seed | M0 | M1a-T | Δ |
|---|---:|---:|---:|---:|
| A | 2026 | 0.7572 | 0.7681 | +1.09pp |
| A | 2027 | 0.7332 | 0.7737 | +4.05pp |
| A | 2028 | 0.7520 | 0.7750 | +2.30pp |
| B | 2026 | 0.7084 | 0.7244 | +1.60pp |
| B | 2027 | 0.6819 | 0.7323 | +5.04pp |
| B | 2028 | 0.6979 | 0.7343 | +3.65pp |

### 4.2 Video

| Protocol | M0 HR@5 | M1a-T HR@5 | Δ | seeds positive |
|---|---:|---:|---:|---:|
| A | 0.2637 | 0.2519 | **−1.18pp** | **0/3** |
| B | 0.2308 | 0.2216 | **−0.93pp** | **0/3** |

### 4.3 Problem

| Protocol | M0 HR@5 | M1a-T HR@5 | Δ | seeds positive |
|---|---:|---:|---:|---:|
| A | 0.8086 | 0.8380 | **+2.94pp** | **3/3** |
| B | 0.7552 | 0.7950 | **+3.98pp** | **3/3** |

### 4.4 与 Natural–Filtered 对照

| 评估 | Video Δ | Problem Δ | Overall Δ |
|---|---:|---:|---:|
| Phase 8D Natural random | +25.4pp | +1.9pp | +4.74pp |
| Phase 9A Time-matched A | **−1.18pp** | **+2.94pp** | **+2.48pp** |
| Phase 9A Time-matched B | **−0.93pp** | **+3.98pp** | **+3.43pp** |

不能把不同协议的绝对 HR 直接比较；这里比较的是同一协议内 M1a-T−M0。

---

## 5. 转移与时间桶

### 5.1 Transitions（严格 A）

| Model | VV | VP | PV | PP |
|---|---:|---:|---:|---:|
| M0 | 0.2566 | 0.2954 | 0.6799 | 0.8101 |
| M1a-T | 0.2413 | 0.2997 | **0.7746** | **0.8387** |

- Video VV 变差（−1.53pp）；
- Problem PV/PP 改善（+9.47pp / +2.86pp）；
- VP 小幅改善。

严格 B 方向一致：VV −1.31pp，PV +10.24pp，PP +3.91pp。

### 5.2 按 first-interaction quarter（A）

| Resource | Quarter | M0 HR@5 | M1a-T HR@5 | Δ |
|---|---|---:|---:|---:|
| Video | 2020Q1 | 0.1033 | 0.0891 | −1.42pp |
| Video | 2020Q3 | 0.2799 | 0.2670 | −1.29pp |
| Video | 2020Q4 | 0.3291 | 0.3354 | +0.63pp |
| Problem | 2020Q2 | 0.8739 | 0.8963 | +2.24pp |
| Problem | 2020Q3 | 0.8043 | 0.8415 | +3.71pp |
| Problem | 2020Q4 | 0.7974 | 0.8191 | +2.17pp |

Video 的时间桶大多为负，只有 2020Q4 略正；Problem 三个桶全部正。

### 5.3 Cold-start Video

| Protocol | M0 cold HR@5 | M1a-T cold HR@5 |
|---|---:|---:|
| A | 0.0157 | **0.0029** |
| B | 0.0180 | **0.0036** |

**M1a-T 在冷启 Video 上明显更差**；自然随机下的 cold-start 大幅提升没有保留。

---

## 6. 解释

### 6.1 哪些结果稳健

- Problem 的 Time-only 收益在 A/B 两个严格匹配协议中均 3/3 seeds 正向；
- Video 的 Natural 优势在 A/B 中均 0/3，并转为负值；
- 总体正收益主要由 Problem 的样本量与增益驱动，不是统一效应。

### 6.2 时间匹配改变了流行度

- Video negatives 平均 popularity 18→129（A）/152（B）；
- Problem B 137→189；
- 严格匹配同时改变了资源时间与资源流行度，因此不能把剩余收益全部归因于 Time-gap；
- 也不能把 Time-only 的收益表述为因果效应。

### 6.3 对 Phase 8D 的重新解释

- Phase 8D Natural +4.74pp 总体：匹配后缩小到 +2.48pp（A）/ +3.43pp（B），**没有完全消失**；
- 但该总体正值是 Video 负、Problem 正的混合；
- Video 的自然提升（+25.4pp）是**时间相关 shortcut 的强候选**；
- Problem 的收益在此次时间控制下仍存在，但可能仍混有流行度/资源时间分布因素。

---

## 7. 最终回答

### 1. Time-only 在严格时间匹配下是否仍优于 M0？

**总体是，但不是统一类型效应。**
- Overall A +2.48pp，B +3.43pp，3/3 seeds；
- Video **−1.18pp / −0.93pp**；
- Problem **+2.94pp / +3.98pp**。

### 2. 三个 Seed 是否保持正向？

- Overall：A 3/3，B 3/3；
- Problem：3/3；
- Video：**0/3**。

### 3. Video 与 Problem 是否有明显差异？

**是，方向相反。** Time-only 帮助 Problem，伤害 Video。

### 4. Time-gap 是否主要帮助 VV、PV 等 Video 目标？

- **VV 没有**，反而变差；
- **PV/PP 明显改善**；
- Video target 的总体收益为负；
- 因此不是“帮助 Video 目标”，而是帮助 Problem 侧（PV/PP）。

### 5. Cold-start Video 收益是否仍存在？

**不存在。** A：1.57%→0.29%；B：1.80%→0.36%。

### 6. 收益来自资源时间分布、用户近期兴趣还是序列时序？

只能给出证据支持的解释：

- 严格时间匹配压缩了资源时间距离，Problem 的收益仍存在；
- 匹配后流行度上移，说明资源流行度/时间分布仍是混杂；
- Video 在 Natural 的优势消失并反向，支持“自然随机负样本下的时间 shortcut”解释；
- 不能仅凭 HR@5 断言深层序列时序机制，也不能声称因果。

---

## 8. 局限

1. catalog 没有发布时间；first training interaction 是代理。
2. Video/Problem candidate 时间覆盖分别 87.72%/56.34%。
3. 正例 first > target 的 target 被排除（Video 3,716；Problem 11,947）。
4. A 与 B 的 target 集合不同；未评估 Variable-size。
5. B 的最近邻扫描上限 100 个位置，可能使少量 target 无法 full_B。
6. 严格匹配改变流行度（尤其 Video），存在资源流行度混杂。
7. 仅 3 个 seeds；不做强显著性/因果结论。
8. 该实验只控制 **training first interaction time**，不能控制所有时间相关混杂。

---

## 9. 产物

数据：

```
data/processed/v3\phase9a_time_matched\
  video_matched_negatives.parquet
  problem_matched_negatives.parquet
  match_quality.json
  matched_metrics.json
  matched_metrics.csv
  summary_derived.json
  resource_time.npz
  audit/time_feature_audit.json
```

日志：

```
.\logs\phase9a_time_matched\
  audit.log
  match.log
  eval.log
```

报告：

```
docs/V3_phase9A_time_feature_audit.md
docs/V3_phase9A_time_matched_report.md
```

**Phase 9A 到此停止，等待 review；不进入 M2/M1b/M3/M4。**
