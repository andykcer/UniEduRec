# UniEduRec V3 — Phase 8A Side Information 审计

日期：2026-12-01
数据：MOOCCubeX raw zip + Phase 2/3 冻结数据
输出：`data/processed/v3\phase8_sideinfo_audit\`
日志：`.\logs\phase8_sideinfo_audit\`
约束：只审计；未训练、未修改模型/冻结数据。

---

## 0. 结论摘要

1. **Video Course 可用**：候选覆盖 89.44%，val/test 目标覆盖 92.97%/93.44%；
   全部 ccid 覆盖 68.68%（全部 ccid 包含大量无交互/非候选资源）。
2. **Video Concept 覆盖率有限**：候选仅 **30.52%**，val/test 42.51%/39.30%；
   有映射的视频平均 18.79 个 Concept；适合“条件加入”，不宜作为唯一基础特征。
3. **Problem Exercise 可用**：候选覆盖 **71.99%**，val/test 82.26%/81.59%；
   Exercise 下平均 6.94 个 Problem；覆盖不足者需 unknown。
4. **Problem Concept 不可用**：候选覆盖 **0.16%**，val/test 0.14%/0.12%。
5. **Problem Course 不可用**：候选 **6.19%**，val/test 8.28%/8.03%。
6. **Problem is_correct/attempts 是汇总字段**：原始 user-problem 每个 pair 只有一行，
   attempts 为聚合尝试次数，无逐次 attempt 日志；**M1a 不使用**。
   score 缺失 72.7%，同样不进入 M1a。
7. **Video watched_union_s/n_segments 是 entry 内聚合**：entry 时间戳取最早 segment，
   后续 segment 可能更晚；**M1a 不使用**；watch ratio 也不可靠（无总时长）。
   若需行为特征，必须构建 strict segment-level cache。
8. **Time-gap 可用但流间差异大**：Video gap P50=806s、P90=172k s；
   Problem gap P50=11s、P90=132s；跨流 gap P50≈1.01M s，噪声高，低优先。
9. **`context_id` 不是 Concept**：exercise 级变长数值 leaf vector，长度均值6.5、max318；
   不能当 Concept ID 使用。

---

## 1. 资源关联覆盖率

分母明确：

- **全部资源**：Video 用 catalog video 的唯一 ccid（230,264）；
  Problem 用 catalog problem 的唯一 problem_id（2,454,422）。
- **候选资源**：Phase3 candidate pool（Video 68,766；Problem 1,349,042）。
- **验证/测试目标**：Natural valid/test 中唯一 target resource
  （Video 14,268/20,043；Problem 87,274/78,706）。

| 特征 | 全部资源 | 候选池 | Valid 唯一目标 | Test 唯一目标 |
|---|---:|---:|---:|---:|
| Video → Course | 158,153/230,264 = 68.68% | **61,506/68,766 = 89.44%** | **13,265/14,268 = 92.97%** | **18,729/20,043 = 93.44%** |
| Video → Concept | 34,101/230,264 = 14.81% | **20,988/68,766 = 30.52%** | **6,065/14,268 = 42.51%** | **7,877/20,043 = 39.30%** |
| Problem → Exercise | 2,454,422/2,454,422 = 100% | **971,119/1,349,042 = 71.99%** | **71,789/87,274 = 82.26%** | **64,213/78,706 = 81.59%** |
| Problem → Concept | 16,853/2,454,422 = 0.69% | **2,207/1,349,042 = 0.16%** | 119/87,274 = 0.14% | 97/78,706 = 0.12% |
| Problem → Course | 272,790/2,454,422 = 11.11% | **83,456/1,349,042 = 6.19%** | 7,222/87,274 = 8.28% | 6,319/78,706 = 8.03% |

结论：

- Video Course 覆盖高，且 val/test 更高；适合第一轮。
- Video Concept 只有约三成候选覆盖；**必须带 unknown/缺失 token**，并单独评估。
- Problem Exercise 覆盖约 72%/82%，可用；Exercise 只能是 Problem 的属性，不是第三种候选。
- Problem Concept/Course 覆盖率过低，**不推荐**作为常规特征。
- 分母差异很大：全部资源 coverage 低于候选/target coverage，不能混用。

### 1.1 事件数量一致性

| 数据 | 行数 | 范围 |
|---|---:|---|
| `phase2/events_s0.parquet` | **14,483,891** | S0 cohort（64,062 users） |
| 其中 Video | **821,937** | S0 cohort |
| 其中 Problem | **13,661,954** | S0 cohort |
| `video_events.parquet` | **1,635,401** | 全部 valid30 用户（279,799 有效用户） |
| `problem_events.parquet` | 133,384,333 | 全部 raw 用户 |

```
events_s0 = 821,937 + 13,661,954 = 14,483,891
video_events all - video_events S0 = 1,635,401 - 821,937 = 813,464
```

差异不是数据冲突：`events_s0` 只包含 S0 用户，`video_events` 是全量 valid30 用户。
**Phase 8B 的行为特征必须关联 `events_s0`**，不能把全量 video_events 与 S0 problem 拼接。
不修改 Phase 2 数据。

---

## 2. 资源关联分布与异常

### 2.1 分布

| 分布 | 样本 | mean | p50 | p90 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|
| concepts / mapped video | 20,988 | 18.79 | 14 | 41 | 80.13 | 183 |
| concepts / mapped problem | 2,207 | 1.49 | 1 | 3 | 5 | 10 |
| problems / exercise | 383,695 | 6.94 | 5 | 15 | 36 | 291 |
| videos / concept | 217,038 | 2.88 | 1 | 4 | 24 | 3,647 |
| problems / concept | 13,822 | 2.40 | 2 | 6 | 6 | 6 |
| videos / course | 3,304 | 756.05 | 352 | 1,691 | 7,129 | 42,453 |

- Video Concept 是多标签（均值18.8），必须做变长聚合；
- Exercise 也较大（均值6.9，max291），Exercise embedding 需控制参数；
- Course 下 Video 数很大（max42,453），Course 只是粗粒度属性。

### 2.2 异常与映射风险

```
video_id-ccid lines                 2,798,892
video_id → multiple ccid            0
ccid → multiple video_ids           208,344（同一 ccid 多个 video_id，符合语义）
concept-video lines                 624,683
concept-video unique pairs          624,683（无重复）
exercise-problem lines              6,252,830
exercise-problem unique pairs       6,252,830（无重复）
problem → multiple exercises raw    1,174
concept-problem lines               33,180
concept-problem unique pairs        29,141
concept-problem duplicate lines     4,039
concept ids in concept.json         637,572
concept-video concepts not in entities 0
concept-problem concepts not in entities 6,890
```

- Concept-video 无重复；Concept-problem 有 4,039 条重复，需去重；
- Problem 在 raw exercise-problem 中有 1,174 个多 Exercise，需用 catalog 或 unknown 处理；
- Concept-problem 有 6,890 个 concept 不在 concept.json，说明关系表存在脏 ID；
- 候选缺失：
  - Video missing course 7,260；missing concept 47,778；
  - Problem missing exercise 377,923；missing concept 1,346,835；missing course 1,265,586。

---

## 3. Video 行为审计

来源：`video_events.parquet`（Phase1 valid30 事件，1,635,401 行；279,799 users）。

| 字段 | 结果 |
|---|---|
| `watched_union_s` | mean 303.05，std 303.01，P10 40，P25 73，P50 223，P75 441.7，P90 667，P99 1,279.8，max 12,822.7 |
| `n_segments` | mean 3.50，P50 2，P90 8，P99 19，max 732 |
| ≤0 / <0 | 0 / 0 |
| valid30 | 1,635,401 / 1,635,401 = 100%（该表已是 valid30 过滤后） |
| repeated user-video pairs | 46,289 pairs / 100,674 events（按 user+ccid+video_id；按 user+ccid 为 47,061/102,547，含 ccid 缺失差异） |
| 总时长 / watch ratio | **不可用**：raw video.json 只有 segment start/end/text，没有可靠总时长 |

结论：

- `watched_union_s`/`n_segments` 是**单条 user-video entry 内**的聚合；
  entry 时间戳取最早 segment，entry 内后续 segment 可能更晚；
- 无法证明该聚合在 entry 时间戳严格已知；存在未来信息风险；
- 同一用户/video 的多次 entry 不合并，按 `(user, ccid, video_id)` 统计有
  46,289 个重复 pairs / 100,674 条事件；
- **M1a 不使用该特征**；若后续从 raw 构建 strict segment-level cache，可再评估；
- **不能可靠计算观看比例**（无可靠总时长）。

---

## 4. Problem 行为审计

来源：Phase2 `events_s0.parquet`（S0 前 problem events，13,661,954 行）。

| 字段 | 结果 |
|---|---|
| `is_correct` | 缺失 0；0=1,663,772，1=11,998,182（正确率 87.82%） |
| `attempts` | 缺失 0；mean 1.07，P50 1，P90 1，P99 3，max 191 |
| `score` | **缺失 9,932,255 = 72.70%**；可用 3,729,699；mean 1.27，P50 1，P90 2，P99 10，max 100；含 -1（9,186）等 |
| `context_id` | problem catalog 2,454,422 条；长度 mean 6.50，P50 4，P90 13，max 318 |

- 原始 `user-problem.json` **每个 user-problem 只有一行**（duplicate rows=0）；
  `attempts` 是聚合尝试次数，`is_correct` 是该汇总记录的标记；
  没有逐次 attempt 日志，`submit_time` 对应首次/最后一次/汇总时间无法确认；
- 因此 **无法证明 attempts/correctness 在历史事件时刻可获得**；
- **M1a 不使用 is_correct/attempts/score**；
- `score` 缺失 72.7%，且同样是汇总字段；
- `context_id` 是 exercise 级变长数值 leaf vector，**不是 Concept**；
- 目标 Problem 的 correctness/attempts/score 绝对不可进入候选表示。

---

## 5. 时间特征审计

`events_s0`，按用户内已排序事件；Video/Problem 分别统计。
`ts_key` 是 UTC+8 操作键；原始 timestamp 保留；源数据没有明确时区元数据。

### 5.1 Time gap

| 流 | n | mean(s) | P10 | P25 | P50 | P75 | P90 | P99 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Video gap | 757,875 | 138,486 | 160 | 321 | **806** | 6,262 | 172,211 | 2,524,214 | 430,355,994 |
| Problem gap | 13,597,892 | 17,903 | 3 | 5 | **11** | 31 | 132 | 340,141 | 19,500,183 |
| Cross-stream gap | 11,588,387 | 1,846,925 | 5,883 | 164,923 | **1,012,569** | 2,914,106 | 4,747,609 | 9,331,782 | 48,609,367 |

- Video 流间隔远比 Problem 大（P50 806s vs 11s）；
- 跨流间隔极大（P50≈11.7 天），信息稀疏/噪声高；
- Time-gap 应分 Video/Problem 两条流独立建模；跨流 gap 低优先。

### 5.2 分桶样本（基于实际分布）

建议时间桶：

```
<=60s, 60-300s, 300-1800s, 1800-7200s,
2-6h, 6-24h, 1-7d, >7d
```

| bucket | Video gaps | Problem gaps |
|---|---:|---:|
| <=60s | 15,336 | 11,437,702 |
| 60-300s | 160,232 | 1,174,741 |
| 300-1800s | 300,622 | 432,067 |
| 1800-7200s | 98,415 | 127,801 |
| 2-6h | 39,898 | 62,155 |
| 6-24h | 48,008 | 114,269 |
| 1-7d | 53,577 | 162,233 |
| >7d | 41,787 | 86,924 |

### 5.3 Hour / weekday

- Video 活跃小时集中在 9-10、14-17、18-22；
- Problem 活跃小时集中在 8-11、14-22；
- Video 星期分布有明显波动；Problem 星期分布较均匀；
- 这些是行为时间分布，不是用户画像；可作为 Time-gap/position 的辅助，不建议单独作为用户特征。

---

## 6. 特征泄漏审计

| 特征 | 历史时刻可用 | 依赖未来 | 使用 Test 标签 | 需 train-only | 冷启动/缺失 | 风险结论 |
|---|---|---|---|---|---|---|
| Video Course | 是（静态元数据） | 否 | 否 | 否 | 31.3% 全部资源无映射；候选 10.6% | 可用 |
| Video Concept | 是（静态关系） | 否 | 否 | 否 | 候选 69.5% 无映射；多值 | 可用但条件 |
| Problem Exercise | 是（静态元数据） | 否 | 否 | 否 | 候选 28.0% 无映射 | 可用 |
| Problem Concept | 是 | 否 | 否 | 否 | 99.8% 无映射 | **不可用** |
| Problem Course | 是 | 否 | 否 | 否 | 93.8% 无映射 | **不可用** |
| Video watched_union_s | **否（entry 聚合含后续 segment）** | 是（entry内） | 否 | 否 | 需segment-level strict cache | **不推荐 M1a** |
| Video watch ratio | **否** | — | — | — | 无总时长 | 不推荐 |
| Problem is_correct | **不确定（汇总行）** | 可能（attempts聚合） | 否 | 否 | 无逐次attempt日志 | **不推荐 M1a** |
| Problem attempts | **不确定（汇总attempts）** | 可能（聚合） | 否 | 否 | 无逐次attempt日志 | **不推荐 M1a** |
| Problem score | 是（历史反馈） | 否 | 否 | 否 | 72.7% 缺失 | 不推荐第一轮 |
| Time-gap | 是（历史时间戳） | 否 | 否 | 否 | 流/序列边界 | 可用（分 Video/Problem） |
| Problem context_id | 是 | 否 | 否 | 否 | 语义未验证 | 不推荐（不是 Concept） |
| Popularity | 是（train-only） | 否 | 否 | **是** | 已有 Phase3 统计 | 可用但保持 train-only |

关键风险：

- 目标 Video 的完整观看结果、目标 Problem 的 is_correct/attempts/score 不得作为候选特征；
- 历史行为只用 target 之前的事件，现有训练 pairs 已按 target event_idx 构造；
- 所有流行度/统计使用训练集/历史，不使用 Test 重算；
- Course/Concept/Exercise 是静态元数据，不构成时间泄漏；
- 交叉流 time gap 只用历史事件；
- `context_id` 不得被解释为 Concept。

---

## 7. 特征可行性总结

### 7.1 可直接用于第一轮

1. **Video Course**（高覆盖、静态、单值）
2. **Problem Exercise**（72% 候选 / 82% target，静态、单值；unknown fallback）
3. **target_relative_age**（历史事件到 target 时刻；Video/Problem 独立分桶）

### 7.2 有价值但需额外处理

1. **Video Concept**：候选 30.5%、target 39–43%；多值；必须 unknown + mean/attention；建议作为条件 M1b。
2. **Video watched_union_s/n_segments**：entry 级聚合，需 strict segment-level 重算；M1c。
3. **Problem correctness/attempts**：汇总行、无逐次 attempt 日志；需原始逐次日志后才会重新评估。
4. **Problem score**：72.7% 缺失；只做带 missing flag 的敏感性。
5. **Cross-stream time gap**：P50≈11.7 天，噪声/稀疏；低优先。
6. **Exercise embedding 规模**：383,695 exercises，参数大；建议 dim32 或按频率共享。

### 7.3 暂不建议使用

1. **Problem Concept**（0.16%）
2. **Problem Course**（6.2%）
3. **Video watch ratio**（无可靠总时长）
4. **context_id as Concept**（语义不符）
5. **跨流 gap 作为核心特征**（低优先，只作敏感性）
6. **M1a 不使用 Video watched_union/n_segments、Problem correctness/attempts/score**

### 7.4 三个集合汇总

| 集合 | 特征 |
|---|---|
| 第一轮 | Video Course, Problem Exercise, target_relative_age（Video/Problem） |
| 需额外处理 | Video Concept, strict segment-level Video watch, Problem per-attempt behavior, Problem score, cross-stream time gap |
| 暂不建议 | Problem Concept, Problem Course, watch ratio, context_id as Concept, M1a 的未验证行为 |

---

## 8. 文件与限制

```
data/processed/v3\phase8_sideinfo_audit\sideinfo_audit.json
.\docs\V3_phase8_feature_recommendation.csv
.\logs\phase8_sideinfo_audit\audit.log
```

限制：

- 原始 `video.json` 无总时长，不能计算可靠 watch ratio；
- 源数据无明确时区元数据，仅使用既有 UTC+8 操作键，不声称源时区已被确认；
- Concept/Exercise 关系存在重复/脏 ID，需要构建 map 时去重与 unknown；
- 覆盖率分母不同，报告中已明确区分全部/候选/val/test；
- 本阶段未训练、未修改模型。
