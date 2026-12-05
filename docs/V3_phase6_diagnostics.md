# UniEduRec V3 — Phase 6.1 Video 性能专项诊断

日期：2026-11-29
Checkpoint：`data/processed/v3\phase6_full\uniedurec_best.pt`（未覆盖）
评估：Natural / Type-balanced Test，Filtered targets（n=312,760）
输出：`data/processed/v3\phase6_diagnostics\`

---

## 0. 结论摘要

1. **主要短板是 Video 的类内区分度，不是 Problem 或全局排序崩溃**：
   Video 内部 AUC **0.761**，Problem **0.897**；Video 正负均分差 8.80，Problem 14.21。
2. **Video 推荐依赖 Video 历史**：history Video 21-50 → HR@5 0.734，1-5 → 0.540；
   retained Video 21-50 → 0.795，0 → 0.468。
   Problem 历史没有帮助 Video：history Problem 1-20 → 0.682，101-300 → 0.497。
3. **存在跨类型分数不对称，但不能简单归因于校准**：
   Video 正例均分 -16.33，低于 Problem 正例 -12.23；Natural 下 63.65% 的 Video target
   至少被一个 Problem 负例超过。但 Positive/Negative 分布本身在两种协议下不变。
4. **Type-balanced Video 下降的主因是同类型 Video 负例数量增加**：
   Video 负例 4.80 → 49；每个 Video 负例超过正例的比例几乎不变（24.11% → 24.20%），
   但“至少一个 Video 负例超过正例”的比例 46.53% → 76.88%，HR@5 0.588 → 0.419。
   Problem 负例反而从 94.2 降到 50.0。
5. **修正：当前 max_len 是按类型分别截断，不是混合截断**：
   Video target 只有 **2.51%** 丢失 Video 事件（Video retention 97.72%），
   49.34% 丢失 Problem 事件（Problem retention 71.25%）。
   max_len=100 主要把 Problem retention 提高到 84.82%，Video retention 仅到 98.22%。
   **“max_len=50 因混合截断损失 Video 历史”的原假设不成立。**
6. **因此 max_len=100 全量实验不能检验原假设**：
   它只能检验“保留更多 Problem 历史/跨流上下文”是否有帮助；在启动 8–12 小时训练前
   需要确认是继续这个受控实验，还是改为针对 Video 长尾/类内区分度的修改。

---

## 1. Validation checkpoint 选择口径

### 1.1 代码与日志核对

| 模型 | selection targets（Filtered） | selection HR@5 | final full Validation HR@5 | Test HR@5 | 是否用全量 Validation 选择 |
|---|---:|---:|---:|---:|---|
| UniEduRec full | **315,815 / 320,310** | **0.8293** | **0.8293** | 0.7997 | **是** |
| SASRec full | 19,624 / 20,000 | 0.7998 | 0.8656 | 0.8565 | 否 |
| Dual-stream full | 19,624 / 20,000 | 0.7161 | 0.8130 | 0.7871 | 否 |

- `uniedurec_best.pt` 由**完整** `samples_natural_valid.parquet`（320,310 targets，
  315,815 Filtered）的 Filtered HR@5 选出；训练日志 0.8293 与最终全量 Validation
  0.8293 相同，因为**两者都是全量**，不是重复使用 20k。
- `scripts/phase6_full_train.py` 中 `val_path = samples_natural_valid.parquet`，
  每个 epoch 调用 `evaluate_scorer` 全量评估，按 `vm["HR@5"]` 保存 best。
- SASRec / Dual 的 Phase 5 收敛脚本 `scripts/phase5_convergence.py` 使用
  `val_all.slice(0, 20_000)`，因此 selection 只在 19,624 个 Filtered targets 上；
  它们的 full Validation 0.8656 / 0.8130 是**训练后另行重算**，不参与 checkpoint 选择。
- 最终 Validation 指标为重新加载 best checkpoint 后完整计算（UniEduRec
  `validation_metrics.json`；SAS/Dual 在分布审计与统一对比中重算）。
- 未覆盖任何原始 checkpoint。

结论：**UniEduRec best 是 20k 还是全量？是全量。** 之前“只用了前 20k”的描述
适用于 Phase 5 的 SASRec/Dual 收敛脚本，不适用于 Phase 6 全量 UniEduRec。

---

## 2. Video / Problem 分数分布

### 2.1 Natural Test（Filtered）

| 分布 | n | mean | std | P10 | P25 | P50 | P75 | P90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Video positive | 37,284 | **-16.33** | 9.99 | -30.10 | -23.03 | -15.93 | -9.60 | -3.60 |
| Video negative | 1,503,240 | **-25.13** | 7.36 | -33.97 | -30.51 | -25.93 | -20.48 | -14.98 |
| Problem positive | 275,476 | **-12.23** | 8.25 | -25.23 | -16.70 | -10.72 | -6.39 | -3.17 |
| Problem negative | 29,460,000 | **-26.44** | 6.45 | -33.95 | -30.88 | -27.23 | -22.68 | -17.45 |

- 正负均分差：Video **8.80**，Problem **14.21**。
- AUC（同类正例 vs 同类负例，global）：
  - Video **0.7611**
  - Problem **0.8973**
- 每个 target 内部的同类 AUC 均值：
  - Video **0.7572**（37,033 targets 有 Video 负例）
  - Problem **0.9293**（275,476 targets）
- Rank：
  - Video mean 14.38，P50 4，HR@5 0.5883，NDCG@5 0.4537
  - Problem mean 7.90，P50 1，HR@5 0.8283，NDCG@5 0.7412
- 同类负例中超过正例的平均比例：
  - Video **24.11%**
  - Problem **7.07%**

### 2.2 Type-balanced Test（Filtered）

正例分数与 Natural **完全相同**（同一 checkpoint / 同一 target）；负例分布也几乎相同：

| 分布 | n | mean | P50 | P90 |
|---|---:|---:|---:|---:|
| Video positive | 37,284 | -16.33 | -15.93 | -3.60 |
| Video negative | 15,325,240 | -25.13 | -25.92 | -14.97 |
| Problem positive | 275,476 | -12.23 | -10.72 | -3.17 |
| Problem negative | 15,638,000 | -26.44 | -27.23 | -17.45 |

- Video AUC 0.7610，Problem 0.8973（与 Natural 基本一致）。
- Video HR@5 **0.4190**，rank mean 19.35 / P50 8；
  Problem HR@5 **0.8266**，rank mean 6.97 / P50 1。
- 同类负例超过正例的平均比例：Video 24.20%，Problem 7.06%（与 Natural 基本不变）。

### 2.3 跨类型分数

- 全部候选均分：Video **-24.92**，Problem **-26.31**。
- 正例均分：Video **-16.33**，Problem **-12.23**。
- 因此：Video 正例整体低于 Problem 正例；但 Problem 负例整体更低。
- Natural 下，Video target 被 Problem 负例超过的情况仍然很多（见 §4），
  但这**不是** Type-balanced 下降的主要原因。

---

## 3. Video 分组分析（Natural，Filtered，Video target n=37,284）

### 3.1 History Video 数量

| bucket | n | HR@5 | NDCG@5 |
|---|---:|---:|---:|
| 0 | 647 | 0.4915 | 0.3662 |
| 1-5 | 13,814 | 0.5400 | 0.4118 |
| 6-20 | 17,056 | 0.5812 | 0.4451 |
| 21-50 | 4,830 | **0.7344** | **0.5880** |
| 51-100 | 880 | **0.7534** | **0.6101** |
| 101-300 | 56 | 0.5893 | 0.3639（小样本） |
| >300 | 1 | 1.0000 | 1.0000（忽略） |

### 3.2 History Problem 数量

| bucket | n | HR@5 | NDCG@5 |
|---|---:|---:|---:|
| 1-20 | 8,684 | **0.6824** | **0.5355** |
| 21-50 | 10,203 | 0.6439 | 0.5130 |
| 51-100 | 6,455 | 0.5404 | 0.4132 |
| 101-300 | 8,831 | 0.4972 | 0.3704 |
| 301-1000 | 2,801 | 0.4966 | 0.3484 |
| >1000 | 310 | 0.5452 | 0.3756 |

### 3.3 Total history 长度

| bucket | n | HR@5 | NDCG@5 |
|---|---:|---:|---:|
| <=10 | 55 | 0.6727 | 0.5119（小样本） |
| 11-30 | 8,185 | **0.6404** | **0.4961** |
| 31-50 | 7,204 | **0.6707** | **0.5437** |
| 51-100 | 8,347 | 0.5856 | 0.4500 |
| 101-300 | 10,167 | 0.5155 | 0.3891 |
| 301-1000 | 3,003 | 0.5058 | 0.3579 |
| >1000 | 323 | 0.5449 | 0.3775 |

### 3.4 Video 正例 popularity

| bucket | n | HR@5 | NDCG@5 |
|---|---:|---:|---:|
| 1 | 2,395 | **0.1979** | 0.1148 |
| 2-5 | 5,936 | 0.2808 | 0.1785 |
| 6-20 | 8,638 | 0.4745 | 0.3235 |
| 21-100 | 9,480 | 0.6574 | 0.4859 |
| 101-1000 | 8,517 | 0.8447 | 0.7109 |
| >1000 | 2,318 | **0.9789** | 0.9169 |

### 3.5 Video 历史占比

| bucket | n | HR@5 | NDCG@5 |
|---|---:|---:|---:|
| 0 | 647 | 0.4915 | 0.3662 |
| 0-0.05 | 9,090 | 0.4466 | 0.3251 |
| 0.05-0.10 | 6,964 | 0.5517 | 0.4177 |
| 0.10-0.25 | 11,076 | 0.6204 | 0.4758 |
| 0.25-0.50 | 7,136 | 0.6941 | 0.5622 |
| >0.50 | 2,371 | **0.7971** | **0.6464** |

### 3.6 VV / PV

| transition | n | HR@5 | NDCG@5 |
|---|---:|---:|---:|
| VV | 30,862 | 0.5830 | 0.4453 |
| PV | 6,422 | 0.6140 | 0.4942 |

VV 是绝大多数；PV 略好，但两者都明显低于 Problem。问题不是只在 VV，PV 也没有解决。

**分组结论**：

- Video 推荐强烈依赖 **Video 历史长度/占比**；
- **Problem 历史没有帮助 Video**：Problem 历史越长，Video HR 反而越低；
- **冷门 Video 特别难**：popularity=1 的 HR@5 仅 0.198，>1000 为 0.979；
- VV 与 PV 都弱，VV 样本量占绝对多数。

---

## 4. Natural vs Type-balanced

同 312,760 个 Filtered targets；Natural 与 Balanced 的 target 一一对应。

### Video target（n=37,284）

| 指标 | Natural | Type-balanced |
|---|---:|---:|
| mean Video negatives | 4.80 | **49.00** |
| mean Problem negatives | 94.20 | 50.00 |
| 至少 1 个 Video neg > pos | 46.53% | **76.88%** |
| 至少 1 个 Problem neg > pos | 63.65% | 56.21% |
| Video neg 中 > pos 的平均比例 | 24.11% | 24.20% |
| Problem neg 中 > pos 的平均比例 | 12.97% | 12.99% |
| HR@5 | **0.5883** | **0.4190** |

### Problem target（n=275,476）

| 指标 | Natural | Type-balanced |
|---|---:|---:|
| mean Video negatives | 4.81 | 49.00 |
| mean Problem negatives | 94.19 | 50.00 |
| 至少 1 个 Video neg > pos | 9.92% | 20.95% |
| 至少 1 个 Problem neg > pos | 36.20% | 29.69% |
| Video neg 中 > pos 的平均比例 | 4.92% | 4.96% |
| Problem neg 中 > pos 的平均比例 | 7.07% | 7.06% |
| HR@5 | **0.8283** | **0.8266** |

**解释**：

- Type-balanced 下，Video negative 从 4.8 增到 49；**每个 Video 负例的超过率几乎不变**
  （24.11% → 24.20%），但抽到至少一个“难 Video 负例”的概率大幅上升
  （46.53% → 76.88%），导致 Video HR 下降。
- 同时 Problem negative 从 94.2 降到 50，Problem 负例超过率从 63.65% 降到 56.21%；
  但这不足以抵消同类型 Video 负例的增加。
- Problem target 的 HR 基本不变：Problem 内部区分度强（AUC 0.929），
  即使 Video 负例增加，超过率也只有 4.96%。
- 因此：**Type-balanced 下降主要来自同类型 Video 难负例数量增加**，
  不是 Problem 负例增加，也不是分数尺度改变（positive/negative 分布与 AUC 均未变）。

---

## 5. max_len 截断分析

### 5.1 截断语义（重要修正）

实际代码 `src/baselines/sequence_models.py::_dual_seq`：

```python
it = items[:n]; ty = types[:n]
v_items = it[ty == 0]; p_items = it[ty == 1]
return _pad_seq(v_items, ..., L), _pad_seq(p_items, ..., L)
```

因此 max_len 是**按类型分别截断**，不是“Video + Problem 混合历史整体截断后再拆分”：

- 先按 `event_idx` 取 target 之前的历史；
- 再按 type 拆成 Video / Problem 两条流；
- 每条流各自保留最近 `max_len` 个事件；
- 右侧 padding。

Phase 6.1 初版用“最近 50 个混合事件”估算 Video 保留数，**口径错误**；
正确口径下 Video 历史在 max_len=50 时几乎不被截断。

| target type | Video full >50 | Video full >100 | Problem full >50 | Problem full >100 | Video retention@50 | Problem retention@50 | Video retention@100 | Problem retention@100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Video target (n=37,284) | **2.51%** | 0.15% | **49.34%** | 32.03% | **97.72%** | 71.25% | 98.22% | 84.82% |
| Problem target (n=275,476) | 1.78% | 0.11% | 77.08% | 60.78% | 99.60% | 47.75% | 99.98% | 66.37% |

- max_len=50 主要截断的是 **Problem 历史**，不是 Video 历史。
- 对 Video target，只有 **2.51%** 丢失 Video 事件；49.34% 丢失 Problem 事件。
- max_len=100 会把 Video target 的 Problem retention 从 71.25% 提高到 84.82%，
  但 Video retention 只从 97.72% 提高到 98.22%（+0.50pp）。
- 因此 max_len=100 的受控实验**主要检验 Problem 历史保留/跨流上下文**，
  不能用来验证“混合截断损失 Video 历史”的原假设。

### 5.2 按 retained Video 数分组（per-stream，max_len=50）

| retained Video | n | HR@5 | NDCG@5 |
|---|---:|---:|---:|
| 0 | 647 | 0.4915 | 0.3662 |
| 1-5 | 13,814 | 0.5400 | 0.4118 |
| 6-20 | 17,056 | 0.5812 | 0.4451 |
| 21-50（含 full>50 被截到 50） | 5,767 | **0.7359** | **0.5893** |

其中 full Video >50 的 937 个 target（被截到 50）HR@5 为 0.7439，
与 21-50 组接近；说明 Video 侧截断影响很小。

### 5.3 配置检查

```
config max_len            50
checkpoint pos_emb rows   50
max_len=100               incompatible, requires retraining
max_len=200               incompatible, requires retraining
```

当前 checkpoint 的位置嵌入是 50；直接改成 100/200 不能加载，必须重训。
本轮未训练 max_len 100/200。

---

## 6. 最终判断

### 6.1 UniEduRec 的主要短板在哪里？

**Video 的类内区分度**：

- Video internal AUC 0.761 vs Problem 0.897；
- Video 正负均分差 8.80 vs Problem 14.21；
- Video HR@5 0.588 vs Problem 0.828；
- 长尾 Video 尤其弱（popularity=1 → HR@5 0.198）。

不是全局排序崩溃，也不是 Problem 问题。

### 6.2 Video 表现不佳是否与历史构成有关？

**是，而且关系很强**：

- Video 历史越长/占比越高，Video HR 越高；
- retained Video 数 0 → 0.468，21-50 → 0.795；
- Problem 历史越长，Video HR 反而越低；没有证据表明 Problem 历史帮助 Video；
- 总历史越长，Video HR 越低，和 max_len=50 截断/稀释一致。

### 6.3 是否存在跨类型分数尺度问题？

**存在不对称，但不是 Type-balanced 下降的原因**：

- Video 正例均分低于 Problem 正例（-16.33 vs -12.23）；
- Natural 下 63.65% 的 Video target 至少被一个 Problem 负例超过；
- 但 Natural/Balanced 的正负分数分布、AUC、per-negative 超过率几乎不变；
- Type-balanced 下降是由**同类型 Video 负例数量 4.8→49** 驱动的。
- 结论：跨类型尺度不对称会影响 Natural 的 Video HR，但不能把它当作校准 bug；
  核心还是 Video 类内区分度不足 + 同类型负例增加。

### 6.4 Type-balanced 性能下降的主要原因？

**同类型 Video 难负例增加**：

- mean Video negatives 4.80 → 49；
- 单个 Video 负例超过率 24.11% → 24.20%（稳定）；
- “至少一个 Video 负例超过正例” 46.53% → 76.88%；
- Problem 负例反而从 94.2 降到 50，跨类型压力下降；
- 因此 HR@5 0.588 → 0.419。

### 6.5 max_len=50 是否可能限制 Video 推荐？

**修正：Video 侧截断影响很小；max_len=50 主要截断 Problem 历史。**

- Video 历史自身 >50 只有 2.51%；max_len=50 下 Video retention 97.72%。
- Video target 的 Problem retention 71.25%；max_len=100 可提到 84.82%，
  但 Video retention 只从 97.72% 到 98.22%。
- 因此“混合截断损失 Video 历史”的假设不成立；max_len=100 主要改变 Problem 历史，
  不是 Video 历史。
- max_len 100/200 仍与当前 checkpoint 不兼容，需要重训。

### 6.6 下一步优先做结构消融还是针对性修改？

**先确认实验问题，再做针对性修改/消融；不要直接启动 max_len=100 全量训练。**

1. 当前 max_len=100 只能检验“保留更多 Problem 历史”的影响，不能检验 Video 截断假设；
   启动约 8–12 小时的训练前应先确认这一点。
2. 如果仍要跑 max_len=100，应把它定义为 **Problem-history retention / 跨流上下文实验**，
   而不是 Video-history 保留实验。
3. 更优先的是 Video 类内区分度与长尾：popularity=1/2-5 的 HR@5 只有 0.198/0.281，
   且 Video 内部 AUC 0.761；这比 max_len 更直接。
4. 在固定 max_len 与数据协议后，再跑 Global / Single-Query / Multi-Query 消融；
   消融按 popularity 与 history Video 长度分层报告。
5. 不要用 max_len=50 的“混合截断”解释 Video 差距；当前代码按类型分别截断。

如果直接做结构消融或 max_len=100，很可能把“Problem 历史变化”误判为“Video 截断修复”。

---

## 7. 产物

```
data/processed/v3\phase6_diagnostics\
  checkpoint_selection.json
  score_distributions_natural_test.json
  score_distributions_balanced_test.json
  per_target_natural_test.parquet
  per_target_balanced_test.parquet
  video_group_analysis.json
  natural_vs_balanced.json
  maxlen_analysis.json
  maxlen_retained.json                  # 已修正为 per-stream 口径
  maxlen_retained_per_stream.json       # 正确口径
  maxlen_retained_mixed_window_INVALID.json  # 初版混合窗口口径，保留作审计
```

**口径更正记录**：初版 `maxlen_retained.json` 用“最近 50 个混合事件”估算，
与 `_dual_seq` 的 per-stream 截断不一致，已标记为 `*_mixed_window_INVALID`；
正确结果在 `maxlen_retained_per_stream.json`。

日志：

```
.\logs\phase6_diagnostics\diagnostics.log
```

临时目录：

```
.\tmp\phase6_diagnostics
```

- 未修改 `uniedurec_best.pt` 或任何 Phase 2/3 冻结数据；
- 未训练 max_len 100/200；
- 所有诊断产物、日志、临时文件均在 E 盘。
