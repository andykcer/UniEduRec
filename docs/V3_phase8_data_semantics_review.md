# UniEduRec V3 — Phase 8A 补充数据语义核验

日期：2026-12-01
依据代码：`src/data_mooccubex/extract_video.py`、`extract_problem.py`、`phase2.py`
约束：只核验；不训练、不修改冻结数据/模型。

---

## 0. 结论摘要

1. **Video 的 `watched_union_s`/`n_segments` 是“单条 user-video entry 内部”的聚合**，
   不是单 segment；entry 的时间戳取该 entry 内**最早的 segment 时间**；
   entry 内多个 segment 可跨越数小时，因此该聚合值可能包含 entry 时间戳之后的信息。
   **不能证明在事件时间严格可获得，M1a 移除该特征。**
2. **Problem 的 `is_correct`/`attempts` 是单条 user-problem 汇总记录**；
   原始数据每个 user-problem **只有一行**，attempts 是聚合尝试次数，不是逐次尝试日志；
   **无法恢复每次作答时的 attempts/correctness，也无法证明 timestamp 对应首次还是最后一次**。
   M1a 不使用这两个字段。
3. **Problem→Exercise 多映射共 1,174 个，但在候选池 / 训练行为 / 测试目标中均为 0**；
   当前冻结实验不受影响；唯一映射正常使用，缺失用 Unknown。
4. **target_relative_age 可以严格计算**：`events_s0` 有 target `ts_key` 和历史 `ts_key`；
   但当前 `_dual_seq` 只返回 item/type，不返回 timestamp，Phase 8B 需要新增特征构造器。
5. **事件数量**：
   - `events_s0` = **14,483,891** = Video S0 **821,937** + Problem S0 **13,661,954**；
   - Phase8A 的 1,635,401 Video 是**全部 valid30 用户**，不是 S0 cohort；
   - 差额 813,464 Video events 来自非 S0 用户；Phase 8B 行为特征必须关联 `events_s0`。

---

## 1. Video watched_union_s / n_segments

### 1.1 代码语义

`extract_video.py`：

- `user-video.json` 的一行是一个用户；`seq` 中每个 `it` 是一条 user-video entry；
- `segs = it["segment"]`；
- `watched_union_s` = 该 entry 内所有 segment 的**区间并集长度**；
- `n_segments` = 该 entry 的 segment 数（`len(segs)`）；
- event 时间戳 = `min(local_start_time)`（entry 内最早 segment）；
- 多个同名 `it` 不会被合并；每次 entry 单独写出；
- `events.sort` 按 `ts_key` 排序，但 entry 内后续 segment 的时间不会被写入 event 表。

### 1.2 重复 user-video

按 `(user_id, ccid, video_id)`：

```
video events                1,635,401
duplicate pairs             46,289
events in duplicate pairs   100,674
```

按 `(user_id, ccid)` 会得到 47,061 / 102,547，差异来自 `ccid` 缺失或同一 ccid 多 video_id；
建模时必须以 `(user, ccid)` 作为资源键，同时保留 event 级记录。

### 1.3 真实样例

用户 `U_10012383`，Video `V_6043053`，两条 entry：

```
entry 1: 39 segments, first_ts=1597713365, last_ts=1597717340, span=1.104h
         watched_union_s=1905.0
entry 2: 2 segments, first_ts=1597766543, last_ts=1597766550, span≈6s
         watched_union_s=45.0
```

entry 1 的 timestamp 是 1597713365，但 `watched_union_s` 包含到 1597717340 的后续 segment；
如果 target 在 1597713365 与 1597717340 之间发生，entry 级 watched_union 使用了未来信息。

### 1.4 能否还原每次独立观看 / 严格历史

- 原始 `user-video.json` 有每个 segment 的 `start_point/end_point/local_start_time`；
- 可以构造 **segment 级**事件，并在 target 时刻截断 `local_start_time < target_ts`；
- 但当前冻结的 `video_events.parquet` 只保留 entry 级聚合和时间戳，**不能直接严格还原**；
- 不在 Phase 8A 修改冻结数据；需要 Phase 8B 新增独立 **strict segment cache**（只读 raw + target ts）。

### 1.5 结论

- M1a **不使用** `watched_union_s`/`n_segments`；
- 若后续实现 strict segment-level cache，可作为 M1c/behavior variant 重新验证；
- 不能把 entry 级聚合当作 target 时刻已知特征。

---

## 2. Problem correctness / attempts

### 2.1 真实结构

`extract_problem.py` / Phase1 stats：

```
raw problem rows             133,384,333
duplicate user-problem rows  0
```

- 原始 `user-problem.json` 每个 `(user_id, problem_id)` **只有一行**；
- `attempts` 是该 user-problem 的聚合尝试次数（不是逐次 attempt 行）；
- `is_correct` 是该行的正确性标记；没有逐次作答时间线；
- `submit_time` 是单条记录的题目时间，无法从数据中确认是首次、最后一次还是汇总时间；
- `problem_events` / `events_s0` 也保留这一行，不展开 attempts。

样例：

```
U_10000130 Pm_3624762 attempts=11 is_correct=0 score=-1.0 submit_time=2020-05-18 18:26:12
```

只有一行；无法恢复第 1..11 次尝试各自的 correctness/attempts。

### 2.2 能否证明 target 时刻可获得

- 目标 Problem 的 is_correct/attempts **绝对不可用**（目标标签）；
- 历史 Problem 的同一行是汇总结果；如果 timestamp 是最后一次作答，理论上可用于历史；
  但数据没有逐次日志，也没有文档确认 timestamp 是最后一次；
- 因此**不能证明**在历史事件时刻已经获得完整 attempts/final correctness；
- 结论：**M1a 不使用 Problem is_correct/attempts/score**。

### 2.3 后续可行路径

- 如果原始平台逐次 attempt 日志可得，可重建每次 attempt 的 correctness/attempts；
- 当前 MOOCCubeX user-problem 不提供；不做假设、不修改冻结数据。

---

## 3. Problem → Exercise 多映射

原始 `exercise-problem.txt`：

```
multi-Exercise Problems (all)  1,174
```

在冻结范围：

| 集合 | 总数 | 多 Exercise | 比例 |
|---|---:|---:|---:|
| Candidate pool Problem | 1,349,042 | **0** | 0% |
| Test unique Problem | 78,706 | **0** | 0% |
| Train behavior Problem | 759,984 | **0** | 0% |

结论：

- 1,174 个多映射不在候选池/训练行为/测试目标中；
- **当前 M1a 不受影响**；
- 唯一映射正常使用；
- 缺失映射（candidate 28.0%）使用 Unknown Embedding；
- 未来若扩展到其他问题，建议：
  - 唯一映射：直接 ID embedding；
  - 多映射：Mean Pooling（第一版）；
  - Attention Pooling 作为后续；
  - 无映射：Unknown；
  - 参数：Mean/Attention 仅增加 pooling 参数，不增加 Exercise 表；Unknown 1 个向量；计算开销 O(#exercises per problem)，均值1.49/最大10。

---

## 4. Time-gap 定义与可行性

### 4.1 定义

- **inter_event_gap**：历史事件 `t_i` 与其前一个同类型事件 `t_{i-1}` 的差：
  `t_i - t_{i-1}`。
- **target_relative_age**：历史事件 `t_i` 与目标时刻 `T` 的差：
  `T - t_i`。

### 4.2 当前数据管线

- `events_s0.parquet` 有 `ts_key` 和 `event_idx`，`targets`/samples 有 `target_ts_key`；
- `_dual_seq()` 只返回 item/type，不返回 timestamp；
- 因此：
  - `inter_event_gap`：可从 `events_s0` 严格计算；
  - `target_relative_age`：可从 `events_s0` + target `ts_key` 严格计算；
  - 但当前训练/评估序列构造器**没有把 timestamp 传入模型**，Phase 8B 需要新增
    `time_features` 构造与缓存。

### 4.3 因果性与处理

- 只使用 `event_idx < target_event_idx` 的历史；
- Video/Problem 独立 gap；
- 首事件：bucket 0 / unknown；
- padding：mask 后不参与；
- 异常 timestamp：保留原值，不修正；`ts_key` 已由 UTC+8 操作键生成；
- 不能用 target 之后的事件。

### 4.4 分桶

第一轮优先 **target_relative_age**；inter_event_gap 作为后续扩展。

建议桶（基于 Phase8A gap 分布，但 target age 需 Phase8B 统计后微调）：

```
<=60s, 60-300s, 300-1800s, 1800-7200s,
2-6h, 6-24h, 1-7d, >7d
```

Video 与 Problem 各一套 embedding；不共享桶表。

---

## 5. Phase2 / Phase8A 事件数量一致性

| 数据 | 行数 | 范围 |
|---|---:|---|
| `phase2/events_s0.parquet` | **14,483,891** | S0 cohort（64,062 users） |
| 其中 Video events | **821,937** | S0 cohort |
| 其中 Problem events | **13,661,954** | S0 cohort |
| `video_events.parquet` | **1,635,401** | 全部 valid30 用户（279,799 有效用户） |
| `problem_events.parquet` | 133,384,333 | 全部 raw 用户 |

计算：

```
events_s0 = 821,937 + 13,661,954 = 14,483,891
video_events all - video_events S0 = 1,635,401 - 821,937 = 813,464
```

差异原因：

- `events_s0` 只包含 S0 用户（video≥5 且 problem≥10）；
- `video_events` 是和全部 user-video 有效用户（310,360 raw users；279,799 有 valid30），
  不是 cohort；
- Phase8A 报告把“全部 valid30 Video”和“S0 Problem”放在一起，口径不同；
- **Phase 8B 的行为特征必须关联 `events_s0`**，不能直接用全部 video_events 与 S0 problem 拼接；
- 不修改 Phase 2 数据；仅修正统计口径。

---

## 6. 修订后的 M1a 特征定义

由于上述语义核验：

### Video

- Video ID
- Course ID
- **不使用 watched_union_s / n_segments**（entry 级聚合，无法证明 target 时刻严格可用）
- Video Concept 不进入 M1a（仅 M1b 条件）

### Problem

- Problem ID
- Exercise ID
- **不使用 is_correct / attempts / score**（user-problem 汇总行，无法证明逐次/时间语义）
- Problem Concept/Course 不使用

### 时间

- **target_relative_age**（第一轮）
- inter_event_gap 保留为后续
- Video/Problem 独立分桶；target 之前历史

### Unknown / Missing

- Course/Exercise index 0 = unknown；
- 缺失不猜测、不取第一条映射；
- 多 Exercise 当前冻结范围 0，不需要 Mean；未来用 Mean/Unknown；
- 时间首事件/空历史 bucket 0。

---

## 7. 代码结构审计（Phase8B 准备）

### 7.1 现有组件位置

`src/model_v3/uniedurec.py`：

| 组件 | 行 |
|---|---|
| item/type/user embeddings | 55-57 |
| v_pos/p_pos | 58-59 |
| query_proj | 60 |
| v_encoder/p_encoder | 69-70 |
| fusion/score_head | 71-74 |
| item_representation hook | 76-78 |
| `_encode` | 80-93 |
| `_cross` candidate→history | 95-105 |
| `encode_streams` | 107-110 |
| `score_candidates` / multi-query | 112-124 |

当前：

- 双流独立 `nn.TransformerEncoder`；
- 2 layers、4 heads、d64、FFN 4d、GELU、norm_first；
- position embedding 独立；
- right padding + padding mask + last-valid + empty dummy；
- **没有 causal mask**：当前训练只对 target 打分，历史是 target 之前完整序列；
- `q_r = query_proj(e_r)`，`e_r` 已经使用 Candidate ID + type embedding；
- 每个候选同时 query H_V/H_P；统一 fusion/score head。

### 7.2 Candidate Feature-aware Query 增量

当前 query 已经使用 candidate ID 表示；
增量不是“从无候选到有候选”，而是：

```
q_r = Projection(e_ID + side_info)
```

即加入 Course/Exercise（以及后续 Concept/behavior），而不是重写 attention。
真实增量取决于 side info 的训练信号；如果 side embedding 无增益，D2 会接近 Baseline。

### 7.3 新增模块接口（设计）

```
Phase8ResourceEncoder:
  video: ID + Course (+Concept optional)
  problem: ID + Exercise
Phase8TimeFeatures:
  target_relative_age buckets per stream
Phase8Model:
  reuse item_representation hook? better compose around existing encoders
  candidate rep -> query_proj -> existing _cross
```

为避免改变 Baseline：

- 新模型继承/组合 `UniEduRecModel`，不修改原类默认行为；
- 先构造 baseline 公共参数并显式复制（Phase6.6 方式）；
- 新 side embeddings 在公共初始化之后创建/零初始化，不消耗公共 RNG；
- 训练/评估接口复用 `UniEduRecScorer` 的序列输入，新增 time/side 参数可选；
- Baseline checkpoint 不覆盖。

### 7.4 参数量/显存测量方案

- 参数量：`sum(p.numel() for p in model.parameters())`，按模块分组（ID/User/Course/Exercise/Concept/behavior/time/fusion）。
- 显存：`torch.cuda.reset_peak_memory_stats()`，单 batch128 完整 forward/backward/AdamW step，记录
  `max_memory_allocated` / `max_memory_reserved`。
- 推理：固定 batch，测 20 步 average step time；验证 scorer 全量 Validation 时间。
- 基线：95.18M params，Phase6.6 GPU 峰值 reserved 2302MiB。
- 预估：
  - Course/Exercise dim32：+12.4M；Concept dim32 +6.95M；behavior/time <0.01M；
  - M1a-safe（Course+Exercise+time）≈107.6M；
  - +Concept ≈114.6M；
  - dim64 side tables ≈120–134M；
  - 显存预估 2.5–2.7GB（side dim32），M1b 约2.6–2.8GB；4GB 需监控 OOM。

---

## 8. 修订后的特征推荐

### 可直接用于 M1a

1. Video ID
2. Video Course
3. Problem ID
4. Problem Exercise
5. target_relative_age（Video/Problem 独立）

### 需要额外处理/后续

1. Video Concept（M1b；30.5% candidate coverage）
2. Video watched behavior（需 strict segment-level cache）
3. Problem correctness/attempts（需逐次 attempt 日志；当前不可用）
4. inter_event_gap（后续）
5. cross-stream time gap（低优先）

### 不使用

- Video watch ratio
- Problem score（72.7% missing，且汇总）
- Problem Concept/Course
- context_id as Concept
- 任何目标行为结果

---

## 9. 产物

```
data/processed/v3\phase8_sideinfo_audit\sideinfo_audit.json
.\docs\V3_phase8_data_semantics_review.md
.\docs\V3_phase8_sideinfo_audit.md
.\docs\V3_phase8_model_design.md
.\docs\V3_phase8_feature_recommendation.csv
.\docs\V3_phase8_model_variants.csv
```

本阶段仍然只做审计/设计，不训练、不修改冻结数据。
