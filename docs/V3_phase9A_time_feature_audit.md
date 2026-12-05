# UniEduRec V3 — Phase 9A 时间字段审计

日期：2026-12-03
状态：审计完成；**尚未进行匹配评估/模型评估**
数据：冻结 Phase 2/3；training split only

---

## 1. 可用字段

### 资源元数据

`catalog_video.parquet`：

```
video_id, ccid, course_id, chapter, title, subtitle_duration_s, has_subtitle
```

`catalog_problem.parquet`：

```
problem_id, exercise_id, course_id, type, typetext, score,
language, title, context_id, content
```

**没有资源创建时间 / 发布时间 / 更新时间字段。**

因此不能声称任何字段是“资源真实发布时间”。本阶段只使用：

> **资源在 training split 中的首次/最近交互时间**

作为资源侧时间属性的代理。

### 交互事件

`phase2/events_s0.parquet` 有 `user_id,event_idx,split,event_type,item_id,ts_key,...`。

split 分布：

| split | events |
|---|---:|
| train | 13,843,271 |
| valid | 320,310 |
| test | 320,310 |

资源时间统计只用 **train**；不使用 valid/test 事件。

`ts_key` 是 UTC+8 操作时间键。审计使用 `ts_key` 生成 epoch 差值；不修改原始时间。

---

## 2. 资源时间覆盖率

### Candidate pool

| Resource | candidates | 有 training time | 缺失 | 覆盖率 |
|---|---:|---:|---:|---:|
| Video | 68,766 | 60,319 | 8,447 | **87.72%** |
| Problem | 1,349,042 | 759,984 | 589,058 | **56.34%** |

Problem 的 training-time 覆盖明显低于 Video；约 43.66% 的 Problem candidate 没有 training interaction，
因此严格 time-matched Problem 的样本量会显著受限。

### Test target 正例

| Resource | targets | 正例有 training time | 缺失 | 覆盖率 |
|---|---:|---:|---:|---:|
| Video | 37,284 | 36,290 | 994 | **97.33%** |
| Problem | 275,476 | 265,018 | 10,458 | **96.20%** |

注意：正例覆盖高，不代表 candidate pool 的匹配覆盖高。

---

## 3. 资源时间分布（training split）

### Video first training interaction

- 有值资源：60,319
- min：2006-07-01（异常早，7 个资源）
- 2011Q1：1 个资源
- 主要分布：2020Q3 44,573；2020Q4 15,502
- P50：2020-09-02 左右

**异常**：2006/2011 的极小量 first timestamp 不应被解释为发布时间；
匹配时应将其视为不可靠时间属性或排除。

### Video last training interaction

- min 2020-06-11；max 2020-11-01
- 与 target 时间更接近，但这是“最近交互”，受训练期长度和流行度影响，
  不能当作发布时间。

### Problem first training interaction

- 有值资源：759,984
- 2020Q2 178,580；2020Q3 235,119；2020Q4 346,285
- P50：2020-09-25 左右

### Problem last training interaction

- min 2020-05-01；max 2020-12-14
- 同样受训练期和流行度影响。

---

## 4. Target 与资源时间的关系

`target_ts - positive_first_training_ts`（天）：

| Resource | n | mean | P10 | P25 | P50 | P75 | P90 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Video | 36,290 | 70.8 | -0.012 | 6.30 | **27.29** | 56.47 | 91.98 | 5,229.86 |
| Problem | 265,018 | 38.3 | 2.86 | 13.65 | **34.14** | 57.84 | 81.46 | 223.62 |

- Video 有 **3,716** 个 target 的正例 first training interaction **晚于 target time**；
- Problem 有 **11,947** 个；
- 这些 first time 不能作为 target 时刻已知的属性，必须排除或视为 Unknown。

Video 的 5,229 天最大差值来自 2006 异常资源；不能作为真实长期先验。

---

## 5. 泄漏风险

1. **catalog 没有发布时间**；任何“发布时间”解释都是错误的。
2. 资源 first/last training interaction 是 **训练集用户行为**，不是平台发布时间。
3. 若使用全局 first/last 而不限定 `first_ts <= target_ts`，可能使用 target 之后其他用户的训练交互，
   构成未来信息泄漏。
4. 因此 Phase 9A 的匹配规则应采用：

```
resource_time = first training interaction timestamp
valid only if resource_time <= target_ts
```

5. 不使用 valid/test 交互；不使用 test 统计；不使用 test target 结果调匹配参数。
6. 资源 `last training interaction` 不作为主匹配属性；它容易使用 target 之后的信息。
7. 资源时间属性只看训练集全局行为，不能证明用户侧因果；匹配实验只控制这个属性。

---

## 6. 推荐匹配策略

### 主属性

**first training interaction timestamp**，且必须 `<= target_ts`。

理由：

- 没有发布时间；
- first 比 last 更接近“资源何时进入可用集合”；
- 对 target 时刻做 `<=target_ts` 截断可避免最明显的未来泄漏；
- 对 2006/2011 异常 first time 排除或标记不可靠。

### 策略 A：时间分桶

- 按 first training interaction 的 **calendar quarter** 分桶；
- 正负候选同 quarter；
- 排除正样本、已消费资源、候选池外资源、时间属性缺失/异常资源；
- strict：同 quarter 有 ≥99 个合法 negatives，无放回抽样 99；
- relaxed：同 quarter 1–98 个，保留全部；
- unmatched：0 个。

### 策略 B：时间距离

- 对同资源类型候选按 `|first_neg - first_pos|` 由近到远；
- strict：最近 99 个候选且最大距离 ≤ **30 天**；
- relaxed：距离 ≤30 天但不足 99，保留全部；
- unmatched：没有 ≤30 天候选。

30 天是审计后的事前阈值（不是用 Test HR 调整），用于控制时间距离；
如果覆盖率过低，只报告覆盖率并停止严格结论。

### 预期限制

- Video candidate 覆盖 87.72%；Problem 只有 56.34%，Problem strict 可能很低；
- 同 quarter 是粗粒度，不能控制 quarter 内的资源时间分布；
- 流行度与 first time 可能相关；会同时报告匹配前后流行度；
- 匹配只能控制“training-time first interaction”，不能证明 Time-gap 的因果效应；
- 不能用匹配正向结果声称所有时间混杂均已消除。

---

## 7. 进入下一阶段的门槛

在生成 matched negatives 后，先报告：

- 有效 target；
- 0/1–49/50–98/99 匹配数量；
- full99 覆盖率；
- Video/Problem 分类型；
- 匹配前后时间距离、流行度、类型比例。

只有在 **full99 覆盖率足够且 M0/M1a-T target 集合相同** 时，才运行正式模型评估。
否则只报告匹配诊断，不强行给出 HR 结论。

---

## 8. 审计产物

```
data/processed/v3\phase9a_time_matched\audit\time_feature_audit.json
.\logs\phase9a_time_matched\audit.log
```

**审计结论：可以使用 training first interaction 作为时间代理，但必须做 target-time 截断；
Problem 的 candidate 时间覆盖仅 56.34%，正式严格匹配可能覆盖不足，需先看匹配质量再决定是否评估。**
