# UniEduRec V3 — Phase 9B Popularity-controlled Time-gap 诊断报告

日期：2026-12-04
状态：**诊断完成；未训练、未修改冻结数据/模型/主评估协议**
Seeds：2026 / 2027 / 2028

配套审计：`docs/V3_phase9B_popularity_control_audit.md`

---

## 0. 结论摘要

1. 正式协议覆盖率：
   - **A/bin：268,821 / 271,411 = 99.05%**
   - **A/dist：268,454 = 98.91%**
   - **B/bin：278,349 / 283,035 = 98.34%**
   - B/dist 仅 **55.49%**，不进入正式主比较。
2. **Time-only 在同时控制时间属性和训练期流行度后，总体仍优于 M0，3/3 seeds**：
   - A/bin：**+4.14pp HR@5**
   - A/dist：**+4.47pp**
   - B/bin：**+3.96pp**
3. **但收益完全由 Problem 驱动，Video 仍为负**：
   - Video：A/bin **−0.62pp**；A/dist **−0.62pp**；B/bin **−0.70pp**；
     Video 仅 1/3 seeds 为正。
   - Problem：A/bin **+4.70pp**；A/dist **+5.08pp**；B/bin **+4.52pp**；
     全部 3/3 seeds 为正。
4. **Cold-start Video 没有恢复，反而显著变差**：
   - M0 cold HR@5 约 **1.4%**；M1a-T 约 **0.2%**。
5. **流行度控制没有消除 Problem 的 Time-gap 收益**：
   - A/bin 与 B/bin 为正；更严格的 A/dist 仍为 +5.08pp；
   - 在本次控制范围内，Problem 的收益不是“流行度分布变化”就能解释的。
6. **但总体数值不能解释为统一的 Time-gap 机制**：
   - Phase 8D 的 Video +25.4pp 在时间控制后消失并反向；
   - Problem 的收益在时间+流行度控制下保留甚至更大；
   - 总体正值是 Problem 样本量主导的混合结果。
7. **当前证据支持 Problem 专用时序建模方向**，但不足以直接进入 M2；
   仍不能声称因果，也不能声称消除了所有混杂。

---

## 1. 审计结论

### 1.1 流行度定义

- `popularity_video.parquet` / `popularity_problem.parquet`
- Phase2 U7-B training samples：每个用户 `events[:-10]`；
- 排除各用户 validation/test target；
- 全局训练期交互计数；
- Video / Problem 分开统计；
- 正例和负例使用同一 item popularity 表；
- 未使用 validation/test 更新。

### 1.2 Phase9A 复核

- 时间属性：training first interaction，且 `first_ts <= target_ts`；
- catalog 无创建/发布时间，不能称发布时间；
- Phase9A 只报告了负例平均流行度；本阶段补齐正例、负例、正负差；
- 每个协议内 M0 / M1a-T 使用相同 target、正例、负例和排序代码；
- checkpoint 来自 Phase8D，未重新训练。

### 1.3 Phase9A 正负流行度（审计修正）

| Resource | 正例 mean | Natural 负例 mean | Time A 负例 mean | Time B 负例 mean |
|---|---:|---:|---:|---:|
| Video | 220.4 | 16.2 | 135.5 | 142.8 |
| Problem | 713.1 | 89.7 | 134.1 | 189.0 |

正负 log-popularity 距离：

| Resource | Time A | Time B |
|---|---:|---:|
| Video | 1.846 | 1.622 |
| Problem | 2.198 | 2.045 |

**Phase9A 只缩小了时间距离，没有控制流行度。**

---

## 2. 匹配设计

严格顺序：

```
Time match -> Popularity match
```

### 2.1 A/bin

- Phase9A A 协议：同 first-interaction calendar quarter；
- 在时间合法候选中，选择与正例**同一 popularity bin** 的负例；
- 分桶：`0,1,2-5,6-20,21-100,101-1000,>1000`；
- 同桶合法候选 ≥99 才 full99；
- 无放回、无正例、无已消费、无池外。

### 2.2 A/dist

- Phase9A A 协议时间合法候选；
- `|log1p(pop_neg)-log1p(pop_pos)|` 最近 99 个；
- 第 99 个 log 距离 ≤ **1.0** 才 full；
- 无放回、无正例、无已消费、无池外。

### 2.3 B/bin 与 B/dist

- B/bin：Phase9A B 的 30 天窗口内，同 popularity bin 抽样 99；
- B/dist：30 天窗口内采样后按 log-popularity 距离选 99；
- B/dist 覆盖率不足，见下。

---

## 3. 匹配质量

### 3.1 覆盖率

| Protocol | 时间 full targets | Phase9B full | 覆盖率 |
|---|---:|---:|---:|
| A/bin | 271,411 | 268,821 | **99.05%** |
| A/dist | 271,411 | 268,454 | **98.91%** |
| B/bin | 283,035 | 278,349 | **98.34%** |
| B/dist | 283,035 | 157,070 | **55.49%** |

分类型 full：

| Protocol | Video | Problem |
|---|---:|---:|
| A/bin | 28,031 | 240,790 |
| A/dist | 28,640 | 239,814 |
| B/bin | 29,441 | 248,908 |

### 3.2 流行度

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

A/dist 几乎对齐正负流行度；A/bin/B/bin 仍保留桶内差异。

### 3.3 时间距离

| Protocol | Video 天 | Problem 天 |
|---|---:|---:|
| A/bin | 12.26 | 18.89 |
| A/dist | 11.53 | 21.20 |
| B/bin | 7.96 | 13.46 |
| B/dist | 8.44 | 13.74 |

Phase9A 的时间约束未被放宽；B/bin 不是最近时间邻，而是 30 天窗口内同桶抽样。

### 3.4 完整性

- strict full 每个 target 恰好 99 个 negative；
- 无正例、无重复、无池外资源；
- 未发现 target 前已消费资源进入负例；
- 未使用 validation/test 交互。

**B/dist 覆盖率不足，不进入正式结论。**

---

## 4. 正式评估：M0 vs M1a-T

使用 Phase8D 已有 checkpoint；不重新训练。
M0 / M1a-T 在同一协议内使用完全相同的 target、正例、负例和排序代码。

### 4.1 Overall

| Protocol | N | M0 HR@5 | M1a-T HR@5 | Δ | Seeds 正 |
|---|---:|---:|---:|---:|---:|
| A/bin | 268,821 | 0.6868 | **0.7282** | **+4.14pp** | 3/3 |
| A/dist | 268,454 | 0.6643 | **0.7090** | **+4.47pp** | 3/3 |
| B/bin | 278,349 | 0.6873 | **0.7270** | **+3.96pp** | 3/3 |

其他指标：

| Protocol | Model | HR@10 | NDCG@5 | MRR |
|---|---|---:|---:|---:|
| A/bin | M0 | 0.7793 | 0.5402 | 0.5121 |
| A/bin | M1a-T | 0.8047 | 0.5913 | 0.5629 |
| A/dist | M0 | 0.7596 | 0.5316 | 0.5093 |
| A/dist | M1a-T | 0.7900 | 0.5782 | 0.5531 |
| B/bin | M0 | 0.7791 | 0.5411 | 0.5131 |
| B/bin | M1a-T | 0.8038 | 0.5908 | 0.5628 |

Per-seed HR@5：

| Protocol | Seed | M0 | M1a-T | Δ |
|---|---:|---:|---:|---:|
| A/bin | 2026 | 0.7081 | 0.7195 | +1.14pp |
| A/bin | 2027 | 0.6678 | 0.7263 | +5.85pp |
| A/bin | 2028 | 0.6845 | 0.7389 | +5.44pp |
| A/dist | 2026 | 0.6839 | 0.7023 | +1.84pp |
| A/dist | 2027 | 0.6415 | 0.7053 | +6.38pp |
| A/dist | 2028 | 0.6675 | 0.7193 | +5.18pp |
| B/bin | 2026 | 0.7074 | 0.7181 | +1.07pp |
| B/bin | 2027 | 0.6673 | 0.7256 | +5.82pp |
| B/bin | 2028 | 0.6872 | 0.7373 | +5.00pp |

Paired 95% CI（df=2，仅探索性）：

- A/bin：+4.14pp，CI [−2.35, +10.63]pp
- A/dist：+4.47pp，CI [−1.37, +10.31]pp
- B/bin：+3.96pp，CI [−2.35, +10.28]pp

3/3 seeds 方向一致，但 3 seeds 的 CI 很宽，不能宣称统计显著。

### 4.2 Video

| Protocol | M0 HR@5 | M1a-T HR@5 | Δ | Seeds 正 |
|---|---:|---:|---:|---:|
| A/bin | 0.1447 | 0.1385 | **−0.62pp** | 1/3 |
| A/dist | 0.1344 | 0.1282 | **−0.62pp** | 1/3 |
| B/bin | 0.1410 | 0.1341 | **−0.70pp** | 1/3 |

其他指标（A/dist）：

| Model | HR@10 | NDCG@5 | MRR |
|---|---:|---:|---:|
| M0 | 0.2241 | 0.0847 | 0.1034 |
| M1a-T | 0.2154 | 0.0810 | 0.1003 |

**Video 在三个正式协议、3 个 seeds 下都没有稳定收益。**

### 4.3 Problem

| Protocol | M0 HR@5 | M1a-T HR@5 | Δ | Seeds 正 |
|---|---:|---:|---:|---:|
| A/bin | 0.7499 | 0.7969 | **+4.70pp** | 3/3 |
| A/dist | 0.7276 | 0.7783 | **+5.08pp** | 3/3 |
| B/bin | 0.7519 | 0.7971 | **+4.52pp** | 3/3 |

其他指标（A/dist）：

| Model | HR@10 | NDCG@5 | MRR |
|---|---:|---:|---:|
| M0 | 0.8236 | 0.5850 | 0.5578 |
| M1a-T | 0.8586 | 0.6375 | 0.6071 |

Per-seed Problem Δ：

- A/bin：+1.38 / +6.48 / +6.22pp
- A/dist：+2.15 / +7.12 / +5.95pp
- B/bin：+1.31 / +6.48 / +5.76pp

**Problem 的收益在三个协议、三个 seeds 下全部正向。**

---

## 5. 转移与冷启动

### 5.1 Transitions（HR@5 均值）

| Protocol | Model | VV | VP | PV | PP |
|---|---|---:|---:|---:|---:|
| A/bin | M0 | 0.1388 | 0.1730 | 0.6302 | 0.7513 |
| A/bin | M1a-T | 0.1300 | 0.1794 | **0.7482** | **0.7974** |
| A/dist | M0 | 0.1274 | 0.1678 | 0.6315 | 0.7287 |
| A/dist | M1a-T | 0.1201 | 0.1668 | **0.7570** | **0.7786** |
| B/bin | M0 | 0.1352 | 0.1694 | 0.6289 | 0.7534 |
| B/bin | M1a-T | 0.1261 | 0.1732 | **0.7407** | **0.7977** |

三个协议方向一致：

- **VV 下降**约 0.73–0.91pp；
- **VP 基本不变**；
- **PV 上升**约 11.2–12.6pp；
- **PP 上升**约 4.4–5.0pp。

Time-only 的收益集中在 Problem target 的转移，尤其是 PV；Video target 的 VV 变差。

### 5.2 Cold-start Video

| Protocol | M0 cold HR@5 | M1a-T cold HR@5 |
|---|---:|---:|
| A/bin | 0.0137 | **0.0027** |
| A/dist | 0.0148 | **0.0022** |
| B/bin | 0.0139 | **0.0025** |

**Cold-start Video 没有恢复；M1a-T 约为 M0 的 1/5–1/6。**

---

## 6. 流行度与时间分桶

### 6.1 按正例 popularity bin（Overall，A/dist）

| Bin | N（seed 均值） | M0 HR@5 | M1a-T HR@5 | Δ |
|---|---:|---:|---:|---:|
| 1 | 1,410 | 0.2002 | 0.1908 | −0.95pp |
| 2-5 | 8,022 | 0.3122 | 0.3117 | −0.05pp |
| 6-20 | 27,301 | 0.4614 | 0.4890 | +2.76pp |
| 21-100 | 73,903 | 0.6674 | 0.6985 | +3.11pp |
| 101-1000 | 118,514 | 0.7230 | 0.7749 | +5.19pp |
| >1000 | 39,304 | 0.7111 | 0.7824 | **+7.13pp** |

A/bin 与 B/bin 方向一致：低流行度桶接近 0 或为负，中高桶为正，>1000 桶收益最大。

**注意**：该分桶混合 Video/Problem，不能直接说“Problem 的某个桶”；这里是描述性分层，不是因果交互。

### 6.2 按时间距离（Overall）

| Protocol | <1d | 1-7d | 7-30d | >=30d |
|---|---:|---:|---:|---:|
| A/bin Δ | −2.63pp (N76) | +1.26pp | +4.21pp | +5.52pp |
| A/dist Δ | +0.43pp (N313) | +1.97pp | +4.86pp | +4.22pp |
| B/bin Δ | −1.53pp (N1,179) | +1.06pp | +4.23pp | — |

没有单调关系；A/bin 的 >=30 天桶最大，A/dist 的 7–30 天桶最大。
**不能据此声称存在明确的时间距离×流行度交互。**

---

## 7. 与 Phase 8D / Phase 9A 对照

| 评估 | Video Δ | Problem Δ | Overall Δ |
|---|---:|---:|---:|
| Phase 8D Natural | +25.4pp | +1.9pp | **+4.74pp** |
| Phase 9A Time A | −1.18pp | +2.94pp | +2.48pp |
| Phase 9A Time B | −0.93pp | +3.98pp | +3.43pp |
| Phase 9B A/bin | **−0.62pp** | **+4.70pp** | **+4.14pp** |
| Phase 9B A/dist | **−0.62pp** | **+5.08pp** | **+4.47pp** |
| Phase 9B B/bin | **−0.70pp** | **+4.52pp** | **+3.96pp** |

**不能直接比较不同协议的绝对 HR**；这里比较同一协议内 M1a-T−M0。

### 7.1 Phase 8D 的 +4.74pp 保留了多少？

- 数值上整体保留约 **84%–94%**；
- 但**组成完全不同**：
  - Phase 8D 的 **Video +25.4pp 消失并反向**；
  - Phase 8D 的 **Problem +1.9pp 在严格匹配下反而更大（+4.5～+5.1pp）**。
- 因而不能说“Phase 8D 的同一个效应大部分保留”；
  更准确的说法是：**Video 的自然优势没有保留，Problem 的收益保留并放大，总体正值由 Problem 驱动。**

### 7.2 为什么 A/dist 的总体收益反而高于 Phase9A？

- Phase9B 的 target 子集不同（只有完整 time+popularity 匹配的 target）；
- 严格流行度匹配改变了候选难度和正负分布；
- 不能把不同协议 absolute HR 或 Δ 直接比较；
- 唯一可确认的是：**在各自协议内，Problem 的 M1a-T−M0 仍为正且 3/3。**

---

## 8. 最终回答

### 1. 控制时间和流行度后，Problem 的 Time-gap 收益是否仍然存在？

**是。**
- A/bin **+4.70pp**；
- A/dist **+5.08pp**（最严格的流行度距离控制）；
- B/bin **+4.52pp**；
- 全部 3/3 seeds 正向。

### 2. 三个 Seed 是否仍然一致？

- Overall：3/3；
- Problem：**3/3**；
- Video：仅 1/3 为正。

### 3. Video 是否仍然负向？

**是。**
- A/bin −0.62pp；A/dist −0.62pp；B/bin −0.70pp；
- 没有稳定正向 seed；
- Cold-start Video 明显变差。

### 4. Time-gap 是否只对某些流行度区间的 Problem 有效？

描述性结果：

- 低流行度桶（1、2-5）接近 0 或为负；
- 6-20 及以上为正；
- 101-1000 与 >1000 桶收益最大。

但该分桶混合 Video/Problem，且匹配样本受候选可用性影响，**不能断言“只对 Problem 的某桶有效”**。
可以确认的是：**收益不是均匀分布于所有流行度区间**。

### 5. 时间距离和流行度是否存在交互？

没有清晰的单调交互：

- A/bin：7–30 天 +4.21pp，>=30 天 +5.52pp，1–7 天 +1.26pp；
- A/dist：7–30 天 +4.86pp，>=30 天 +4.22pp；
- B/bin：7–30 天 +4.23pp，1–7 天 +1.06pp。

**不能据此声称时间距离×流行度存在稳定交互。**

### 6. Phase 8D 的 Time-only 收益有多少在更严格控制后保留？

- 总体数值：约 **84%–94%**；
- 但组成变化：
  - Video 优势 **0% 保留**，转为负；
  - Problem 收益保留并更大；
  - 总体正值由 Problem 样本量主导。
- 因此不能把“总体保留比例”解释为同一机制的保留。

### 7. 当前结果是否足以支持 Problem 专用时序建模方向？

**支持作为下一个研究方向，但不足以直接进入 M2。**
证据：
- Problem 在 A/bin、A/dist、B/bin 三个协议、三个 seeds 全部正向；
- Video 不稳定且为负；
- 冷启动 Video 恶化；
- 时间+流行度控制没有消除 Problem 收益。

但当前仍是离线匹配+已有 checkpoint 诊断，不是因果实验；需要 Problem-only 的时间特征消融/受控训练来验证。

---

## 9. 局限

1. catalog 无发布时间；first training interaction 只是代理。
2. A/B 的 target 集合不同；A/bin 与 A/dist 的 target 也不完全相同；不能跨协议直接比较绝对 HR。
3. 流行度匹配改变了候选难度；A/dist 正负流行度几乎对齐，但仍不能控制所有资源属性。
4. B/dist 只有 55.49% 覆盖，不进入正式结论。
5. B/bin 不是最近时间邻，而是 30 天窗口内同桶抽样；时间距离高于 Phase9A B。
6. 流行度分桶混合 Video/Problem；没有做 type×bin 的正式分解。
7. 仅 3 seeds；paired CI 很宽，不能宣称统计显著。
8. 仍不能声称因果，也不能声称消除全部时间/流行度混杂。
9. 没有做 Variable-size 或 relaxed 主结果；只报告 strict full99。

---

## 10. 产物

数据：

```
data/processed/v3\phase9b_popularity_control\
  popularity_audit.json
  match_quality.json
  matched_targets.parquet
  matched_metrics.json
  matched_metrics.csv
  partial_runs.jsonl
```

日志：

```
.\logs\phase9b_popularity_control\
  audit.log
  build.log
  eval.log
```

报告：

```
docs/V3_phase9B_popularity_control_audit.md
docs/V3_phase9B_popularity_control_report.md
```

**Phase 9B 到此停止，等待 review；不进入 M2/M1b/M3/M4。**
