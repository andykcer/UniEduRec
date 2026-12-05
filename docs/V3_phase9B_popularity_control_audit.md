# UniEduRec V3 — Phase 9B 流行度审计与匹配质量

日期：2026-12-03
状态：**审计完成；尚未进行正式模型评估**

---

## 1. Phase 9A 复核

### 1.1 时间匹配

- `resource_time = first training interaction timestamp`
- 仅当 `resource_time <= target_ts` 且落在 2020 年时有效；
- catalog 无发布/创建时间，因此不是“发布时间”；
- A：first-interaction calendar quarter 相同，strict full99；
- B：first-interaction 距离 ≤30 天，取最近邻，strict full99。

### 1.2 Phase 9A 的问题

Phase 9A 报告中的“after popularity”是**负例平均流行度**，没有同时报告：

- 正例流行度；
- 负例流行度；
- 正负 log-popularity 距离；
- 正负分布差异。

本阶段已补齐。

### 1.3 M0 / M1a-T 一致性

- 使用 Phase 8D 已有 checkpoint；
- `M0_baseline/seed_2026|2027|2028/best.pt`
- `M1a_T_time_only/seed_2026|2027|2028/best.pt`
- 每个协议内 M0 与 M1a-T 使用同一 target、同一正例、同一负例、同一排序代码；
- 未重新训练，未修改 checkpoint。

---

## 2. 流行度定义审计

### 2.1 来源

```
phase2/popularity_video.parquet
phase2/popularity_problem.parquet
```

字段：`item_id`, `train_count`

Phase2 定义：

- 每个用户的 `events[:-10]` 为训练样本；
- 每个用户的 validation/test target 被排除；
- popularity 是**全局训练期交互计数**；
- Video / Problem 分开统计；
- 不使用 validation/test 更新；
- 正例和负例使用同一 item popularity 表。

### 2.2 正负样本流行度

| Resource | 正例 mean | 正例 P50 | Natural 负例 mean | Time A 负例 mean | Time B 负例 mean |
|---|---:|---:|---:|---:|---:|
| Video | 220.4 | 26 | 16.2 | 135.5 | 142.8 |
| Problem | 713.1 | 143 | 89.7 | 134.1 | 189.0 |

正负 log-popularity 距离：

| Resource | Time A | Time B |
|---|---:|---:|
| Video | 1.846 | 1.622 |
| Problem | 2.198 | 2.045 |

结论：**Phase 9A 仅缩小了时间距离，正负流行度仍有明显差距**，因此必须做 Phase 9B。

---

## 3. Phase 9B 匹配定义

流程严格为：

```
Time match -> Popularity match
```

即只在 Phase 9A 对应时间协议的合法候选上再匹配流行度。

### 3.1 Popularity-bin

- 分桶：`0, 1, 2-5, 6-20, 21-100, 101-1000, >1000`；
- Video/Problem 内部分别分桶；
- 负例必须与正例同桶；
- 同桶合法候选 ≥99 才进入 strict full99；
- 无放回采样；
- 不引入不同桶资源。

### 3.2 Popularity-distance

```
distance = |log1p(pop_neg) - log1p(pop_pos)|
```

- 在时间合法候选中选距离最近的 99 个；
- strict 条件：第 99 个的 log 距离 ≤ **1.0**（约 2.7 倍）；
- 不足 99 或超过阈值则不计入 full；
- B 协议在 30 天时间窗口内先采样最多 500 个，再按距离取 99；因此 B/dist 是**近似最近邻**。

### 3.3 约束

- 同 target 类型；
- 排除正例；
- 排除 target 前已消费；
- 候选池外排除；
- 无放回；
- 无重复；
- 不静默删除 target。

---

## 4. 匹配质量

### 4.1 覆盖率

| Protocol | 原时间 full targets | Phase9B full | 覆盖率 |
|---|---:|---:|---:|
| A/bin | 271,411 | 268,821 | **99.05%** |
| A/dist | 271,411 | 268,454 | **98.91%** |
| B/bin | 283,035 | 278,349 | **98.34%** |
| B/dist | 283,035 | 157,070 | **55.49%** |

分类型：

| Protocol | Video full | Problem full |
|---|---:|---:|
| A/bin | 28,031 | 240,790 |
| A/dist | 28,640 | 239,814 |
| B/bin | 29,441 | 248,908 |
| B/dist | 16,491 | 140,579 |

**B/dist 覆盖率不足**，且缺失集中在时间窗口候选不足的目标；不进入正式主比较，只作为低覆盖敏感性记录。

### 4.2 流行度匹配质量

| Protocol | Type | 负例 mean | 正例 mean | log 距离 mean |
|---|---|---:|---:|---:|
| A/bin | Video | 86.2 | 100.4 | 0.454 |
| A/bin | Problem | 561.7 | 777.7 | 0.625 |
| A/dist | Video | 140.7 | 145.3 | **0.069** |
| A/dist | Problem | 609.0 | 609.2 | **0.011** |
| B/bin | Video | 84.0 | 96.8 | 0.449 |
| B/bin | Problem | 555.8 | 773.8 | 0.627 |
| B/dist | Video | 159.8 | 168.7 | 0.273 |
| B/dist | Problem | 92.5 | 97.9 | 0.286 |

- A/dist 几乎完全对齐正负流行度；
- A/bin/B/bin 是同桶匹配，仍保留桶内差异；
- B/dist 的正负均值接近，但只覆盖了窗口候选足够多的目标，不能外推。

### 4.3 时间距离是否保留

| Protocol | Video 天 | Problem 天 |
|---|---:|---:|
| A/bin | 12.26 | 18.89 |
| A/dist | 11.53 | 21.20 |
| B/bin | 7.96 | 13.46 |
| B/dist | 8.44 | 13.74 |

Phase 9A 的时间约束未被放宽；A 仍在 quarter 内，B 仍在 30 天窗口内。
B/bin 不是“最近时间邻”，而是同桶内 30 天窗口抽样；B/dist 同样是窗口内按流行度选择，因此时间距离高于 Phase 9A B 的最近邻结果。

### 4.4 负例完整性

- strict full 的每个 target 恰好 99 个 negative；
- 无正例、无重复、无池外资源；
- 未发现 target 前已消费资源进入负例；
- 未使用 validation/test 交互。

---

## 5. 审计结论

1. 流行度只来自训练集，Video/Problem 分开统计，定义可确认。
2. Phase 9A 的匹配数据与 checkpoint 对应关系可确认；M0/M1a-T 在同一协议内共享 target/negatives。
3. Phase 9B 正式可用协议为：
   - **A/bin**（99.05%）
   - **A/dist**（98.91%）
   - **B/bin**（98.34%）
4. **B/dist 只有 55.49%**，不作为正式结论；只记录质量。
5. 匹配后正负流行度差距显著缩小；A/dist 最严格。
6. 仍不能声称消除全部混杂；B 协议的时间距离为窗口内抽样，不是最近邻时间匹配。

---

## 6. 产物

```
data/processed/v3\phase9b_popularity_control\
  popularity_audit.json
  match_quality.json
  matched_targets.parquet
```

日志：

```
.\logs\phase9b_popularity_control\
  audit.log
  build.log
```

下一步：仅对 A/bin、A/dist、B/bin 的 strict full99 子集进行已有 checkpoint 评估；B/dist 不进入主比较。
