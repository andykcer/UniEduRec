# UniEduRec V3 — Phase 8C Side-matched Negative 诊断报告

日期：2026-12-02
状态：**只读诊断完成；未训练、未修改模型/冻结数据/主评估协议**
随机种子：2026

---

## 0. 结论摘要

1. **M1a 的优势在 Course/Exercise-matched negatives 下基本消失。**
   - Video full-match（N=6,092，99 negatives）：M1a − M0 HR@5 = **+0.002626**，
     95% CI [−0.005913, +0.011495]，**不显著**。
   - Video variable-size（N=34,824）：HR@5 = **−0.000373**，CI 含 0；
     HR@10 = **−0.008098**，CI 不含 0（M1a 更差）。
   - Problem variable-size（N=155,840）：HR@5 = **−0.002676**，
     NDCG@5 = **−0.013316**，MRR = **−0.016236**，M1a 更差。
   - Problem full-match 只有 **17** 个 target，不能用于结论。
2. **原始 Natural–Filtered 的 +13.37pp 不能归因于序列建模。**
   matched 结果没有复现该优势；这与 M1a 依赖 Course/Exercise shortcut 一致。
   但不能把两种协议的 HR 差值直接相减作为 shortcut 的精确贡献。
3. **Video 与 Problem 的结论不完全相同**：
   - Video：full-match 有极小正差、variable-size 无优势且 HR@10 更差；
   - Problem：variable-size 显著更差；full-match 样本不足。
   两者都不支持“M1a 在控制 side info 后仍有稳定优势”。
4. **当前证据不足以授权下一阶段四模型 paired-seed 重训练。**
   需要重新训练 no-side / age-only / side-only 对照，或重新设计评估，
   而不是继续用当前 M1a 结果进入 M2。

---

## 1. 实现前审计

1. **现有 scorer 限制**：`UniEduRecScorer` 与 `M1aScorer` 用
   `C = len(item_ids)//len(uniq)` 推固定候选数，不能直接处理 variable-size。
   已新增 `MatchedScorer`，按 target 的候选集合分组，支持任意 C。
2. **候选顺序/padding**：新 scorer 按 `C` 分组，逐 target padding；只取实际长度；
   不改变模型。
3. **Course/Exercise 映射**：复用 `build_side_maps` 的 catalog 映射；
   Video 用 `ccid→course_id`，Problem 用 `problem_id→exercise_id`，与 M1a 训练一致。
4. **历史消费**：从冻结 `events_s0` 的 `event_idx` 取 target 之前事件，
   排除同类型已消费资源；不使用未来事件。
5. **Unknown**：index 0 不视为真实分组；Unknown 正样本排除主结果；
   Unknown 负样本不作为 matched negative。
6. **数据 key**：target 和 candidate_pool 的 Video key 均为 ccid，Problem 均为 ID；
   口径一致。

没有发现无法从冻结数据恢复的信息。

---

## 2. Match Coverage

Filtered test target 总数：**312,760**
（Video 37,284；Problem 275,476）。

### 2.1 Video

| 项目 | 数量 |
|---|---:|
| 原始 Video target | 37,284 |
| 有有效 raw Course | 34,847 |
| Unknown raw Course | **2,437（6.54%）** |
| 有 model-side Course | 34,847 |
| 至少有 1 个合法 matched negative | 34,824 |
| 可构造 99 个 matched negatives | **6,092** |
| matched negative = 0 | 23 |
| Variable-size 覆盖率 | **93.40%** |
| Full-match 覆盖率 | **16.34%** |

Candidate group 大小（Course 下合法候选池资源数）：

```
mean 79.98, P10 26, P25 40, P50 58, P75 96, P90 128, max 503
```

Matched negative 数（排除正样本/已消费后）：

```
mean 72.09, P10 21, P25 33, P50 52, P75 85, P90 119, max 502
```

### 2.2 Problem

| 项目 | 数量 |
|---|---:|
| 原始 Problem target | 275,476 |
| 有有效 raw Exercise | 224,732 |
| Unknown raw Exercise | **50,744（18.42%）** |
| 有 model-side Exercise | 224,732 |
| 至少有 1 个合法 matched negative | 155,840 |
| 可构造 99 个 matched negatives | **17** |
| matched negative = 0 | **68,892** |
| Variable-size 覆盖率 | **56.57%** |
| Full-match 覆盖率 | **0.00617%** |

Candidate group 大小：

```
mean 9.62, P10 2, P25 4, P50 8, P75 12, P90 20, max 179
```

Matched negative 数：

```
mean 1.90, P10 0, P25 0, P50 1, P75 3, P90 4, max 178
```

**Problem 的 matched 覆盖率明显低**：Exercise 组本身较小，且大量 target 的
同 Exercise 其他 Problem 已被该用户消费；因此 68,892 个 known-side target 没有任何
合法 matched negative。Full-match 仅 17 个 target，不能支撑可靠结论。

### 2.3 Unknown / 零匹配原因

| 类型 | Unknown side | 零匹配 |
|---|---:|---:|
| Video | 2,437 | 23 |
| Problem | 50,744 | 68,892 |

Unknown target 不参与主结果；未知负样本不进入匹配组；没有用 index 0 当作同一组。

> 口径说明：上表按 **target row** 统计。按 unique target item 统计，
> Video model-side Course 覆盖为 16,089/20,043=80.27%，Problem 为
> 63,393/78,706=80.55%；重复 target 会导致 row-level 覆盖率更高。

---

## 3. Matched Ranking 结果

所有结果均为 Filtered；M0/M1a 使用完全相同的 target 和 candidates。

| Resource | Protocol | Model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR | N |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Video | Full-match | M0 | 0.078628 | 0.140676 | 0.047259 | 0.066997 | 0.068803 | 6,092 |
| Video | Full-match | M1a | 0.081254 | 0.148063 | 0.050175 | 0.071455 | 0.072269 | 6,092 |
| Problem | Full-match | M0 | 0.352941 | 0.352941 | 0.287462 | 0.287462 | 0.286213 | 17 |
| Problem | Full-match | M1a | 0.705882 | 0.823529 | 0.555792 | 0.593107 | 0.529167 | 17 |
| Video | Variable-size | M0 | 0.165489 | 0.296376 | 0.101387 | 0.143309 | 0.124352 | 34,824 |
| Video | Variable-size | M1a | 0.165116 | 0.288278 | 0.101912 | 0.141336 | 0.124043 | 34,824 |
| Problem | Variable-size | M0 | 0.983740 | 0.994834 | 0.736509 | 0.740165 | 0.654486 | 155,840 |
| Problem | Variable-size | M1a | 0.981064 | 0.993288 | 0.723193 | 0.727198 | 0.638249 | 155,840 |

### 3.1 Paired M1a − M0（同一 target 集合）

| Resource | Protocol | Metric | Δ mean | 95% CI | 判断 |
|---|---|---|---:|---|---|
| Video | Full | HR@5 | +0.002626 | [−0.005913, +0.011495] | 不显著 |
| Video | Full | HR@10 | +0.007387 | [−0.003780, +0.018389] | 不显著 |
| Video | Full | NDCG@5 | +0.002916 | [−0.002934, +0.008484] | 不显著 |
| Video | Full | MRR | +0.003466 | [−0.001418, +0.007982] | 不显著 |
| Video | Variable | HR@5 | −0.000373 | [−0.005054, +0.004279] | 无优势 |
| Video | Variable | HR@10 | −0.008098 | [−0.013583, −0.002927] | **M1a 更差** |
| Video | Variable | NDCG@5 | +0.000524 | [−0.002526, +0.003561] | 不显著 |
| Video | Variable | MRR | −0.000309 | [−0.002822, +0.002056] | 不显著 |
| Problem | Full | HR@5 | +0.352941 | [+0.058824, +0.647059] | **N=17，不可用** |
| Problem | Variable | HR@5 | −0.002676 | [−0.003305, −0.002015] | **M1a 更差** |
| Problem | Variable | NDCG@5 | −0.013316 | [−0.014831, −0.011804] | **M1a 更差** |
| Problem | Variable | MRR | −0.016236 | [−0.018265, −0.014291] | **M1a 更差** |

**Video full-match 的 +0.26pp 不显著**；Variable-size 没有 M1a 优势。
**Problem full-match N=17 不足以解读**；Variable-size 显示 M1a 更差。

---

## 4. 与原始 Natural–Filtered Test 对照

| 协议 | Resource | M0 HR@5 | M1a HR@5 | Δ |
|---|---|---:|---:|---:|
| Natural random（原协议） | All | 0.798171 | 0.931846 | **+0.133674** |
| Natural random | Video | 0.615921 | 0.924767 | +0.308846 |
| Natural random | Problem | 0.822838 | 0.932804 | +0.109966 |
| Video Full-match | Video | 0.078628 | 0.081254 | **+0.002626** |
| Video Variable-size | Video | 0.165489 | 0.165116 | **−0.000373** |
| Problem Full-match (N=17) | Problem | 0.352941 | 0.705882 | +0.352941（不可用） |
| Problem Variable-size | Problem | 0.983740 | 0.981064 | **−0.002676** |

**不能把不同协议的绝对 HR 直接相减解释为性能变化**：
matched negatives 全部同 Course/Exercise，难度和候选分布完全不同；
Natural HR 0.93 与 matched Video HR 0.08 不可比。

但同一协议内 M1a − M0 的结论是清楚的：

- Natural random：M1a 有大幅优势；
- Course-matched Video：优势消失（full 不显著，variable 无优势）；
- Exercise-matched Problem：M1a 没有优势，variable-size 反而更差；
- Problem full 只有 17 个 target，不能支持“M1a 在 Problem 上仍优”。

---

## 5. 分组诊断

### 5.1 Matched negative 数量分桶（Variable-size）

| Resource | Bucket | N | M0 HR@5 | M1a HR@5 | Δ HR@5 | Δ NDCG@5 | Δ MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Video | 1–4 | 228 | 1.0000 | 1.0000 | 0 | +0.0049 | +0.0057 |
| Video | 5–19 | 2,840 | 0.4275 | 0.4454 | +0.0180 | +0.0165 | +0.0133 |
| Video | 20–49 | 13,431 | 0.1832 | 0.1751 | **−0.0081** | −0.0028 | −0.0019 |
| Video | 50–98 | 12,233 | 0.1247 | 0.1255 | +0.0007 | −0.0011 | −0.0036 |
| Video | ≥99 | 6,092 | 0.0548 | 0.0607 | +0.0059 | +0.0037 | +0.0030 |
| Problem | 1–4 | 148,551 | 1.0000 | 1.0000 | 0 | **−0.0124** | **−0.0161** |
| Problem | 5–19 | 6,301 | 0.6980 | 0.6450 | **−0.0530** | −0.0281 | −0.0142 |
| Problem | 20–49 | 906 | 0.3731 | 0.2870 | **−0.0861** | −0.0572 | −0.0471 |
| Problem | 50–98 | 65 | 0.2154 | 0.0462 | **−0.1692** | −0.1322 | −0.1178 |
| Problem | ≥99 | 17 | 0.2941 | 0.6471 | +0.3529 | +0.2540 | +0.2281 |

- Video 分桶没有一致优势；20–49 和 50–98 的 HR@5/NDCG/MRR 甚至为负。
- Problem 在样本足够的 1–4、5–19、20–49 桶均为负；50–98 仅 65 个 target，
  ≥99 仅 17 个，不能作为正面证据。
- **Problem Variable-size 的整体 0.98 HR 主要来自 1–4 个负样本的 target
  （148,551/155,840）**，不是 99-negative 难度。

### 5.2 Course/Exercise 可匹配资源数

- Video：group P50 58，matched P50 52；full-match 目标 6,092，覆盖足够做 full 分析。
- Problem：group P50 8，matched P50 1；full-match 目标仅 17；
  Exercise 组太小 + 已消费过滤导致大量零匹配。

### 5.3 Video vs Problem 差异

- Video 的 Course 组较大，full-match 可行；但 M1a 仍无显著优势。
- Problem 的 Exercise 组很小，full-match 几乎不可行；Variable-size 的结论是
  “没有优势/略差”，但由于大多数 target 只有 1–4 个负样本，指标本身很容易饱和，
  不应把 0.98 HR 当成强性能证据。
- Unknown：Video 6.54%，Problem 18.42%；Problem 的 side 覆盖率明显更差。

---

## 6. 完整性检查

- 冻结数据 checksum：**before == after，True**。
- M0/M1a checkpoint 均包含在 checksum 中，未被覆盖。
- Natural–Filtered 原始结果文件未修改；本报告只引用。
- matched negatives 由 seed=2026 生成；full-match 用无放回采样；
  variable-size 使用全部合法 matched negatives。
- M0/M1a 使用完全相同的 targets 和 candidates；候选顺序为
  “正样本 + 按 `(type,item)` 排序的 negatives”。
- Full-match 与 Variable-size 严格分开，表中不混合。
- Unknown target、零匹配 target 均有计数，没有静默删除。
- 没有训练、没有进入 M2。

---

## 7. 最终回答

### 1. M1a 在 Course/Exercise-matched negatives 下是否仍优于 M0？

**没有稳定优势。**

- Video full-match：+0.26pp HR@5，CI 含 0；
- Video variable-size：HR@5 ≈ 0，HR@10 显著更差；
- Problem variable-size：HR@5、NDCG@5、MRR 均显著更差；
- Problem full-match：N=17，不能判断。

### 2. 原始 +13.37pp 中多少可能来自 Side Information shortcut？

**不能精确分解，也不能把两种协议的 HR 直接相减。**
但 matched 结果没有复现 Natural 的大幅优势，说明 +13.37pp **不能作为
“序列建模改进”的证据**，大部分与 Course/Exercise side shortcut 一致。
更严格的贡献估计需要重新训练 no-side / side-only / age-only 对照。

### 3. Video 与 Problem 的结论是否一致？

**方向上一致：都没有稳定 M1a 优势；细节不同。**

- Video full 有极小正差（不显著），variable 无优势；
- Problem variable 显著更差，full 样本不足；
- 两者都不支持“控制 side 后 M1a 仍更好”。

### 4. 当前证据是否足以授权下一阶段四模型 paired-seed 重训练？

**不足以授权。**

当前结果反而说明 M1a 的收益对 side shortcut 高度敏感。进入四模型 paired-seed
重训练之前，至少需要：

1. 重新训练 **no-side / side-only / age-only** 对照（新授权）；
2. 在 matched protocol 上比较这些重训模型；
3. 明确 Problem 的 low-match / Exercise 小组问题，避免用 N=17 或 1–4 negatives
   的结果做结论。

---

## 8. 产物

数据：

```
data/processed/v3\phase8c_side_matched\
  video_matched_negatives.parquet
  problem_matched_negatives.parquet
  match_coverage.json
  matched_metrics.json
  matched_metrics.csv
  matched_by_count.json
  target_level_results.parquet
  manifest.json
```

日志：

```
.\logs\phase8c_side_matched\run.log
```

新增代码：

```
src/model_v3/phase8/matched_scorer.py
scripts/phase8c_side_matched.py
```

**Phase 8C 到此停止，等待 review；不开始 Phase 8D 或 M2。**
