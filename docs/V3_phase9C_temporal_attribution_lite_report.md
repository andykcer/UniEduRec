# UniEduRec V3 — Phase 9C-Lite Temporal Signal Attribution 报告

日期：2026-12-04
Seed：**2026（单 Seed 探索性）**
状态：**完成；立即停止，不自动追加 Seed 2027/2028**

---

## 1. 目的和研究假设

验证：

1. Problem 历史序列的时间信息是否具有独立推荐价值；
2. Video 历史序列的时间信息是否没有独立价值，甚至为负。

低成本策略：复用 M0 / VP-Time；只新增 V-Time / P-Time；每个新模型只训练 Seed 2026。

---

## 2. 四组模型

| 模型 | Video 历史时间特征 | Problem 历史时间特征 | 来源 |
|---|---|---|---|
| M0 | 关闭 | 关闭 | Phase8D 复用 |
| V-Time | 开启 | 关闭 | 新训练 Seed 2026 |
| P-Time | 关闭 | 开启 | 新训练 Seed 2026 |
| VP-Time | 开启 | 开启 | Phase8D 复用 |

均无 Course/Exercise side 特征。

---

## 3. Phase 8D checkpoint 复用审计

### 3.1 VP-Time 的确定

Phase 8D 没有字面命名为 “VP-Time” 的 checkpoint。结构匹配审计结果：

- **VP-Time = `M1a_T_time_only`**
  - `use_side=False, use_age=True`
  - Video 与 Problem 两条历史流均使用 target-relative age
  - 无 side 信息
  - 参数 95,075,841
- **M1a-Full 不复用**
  - `use_side=True, use_age=True`
  - 包含 Course/Exercise side
  - 参数 106,650,113
  - 会与纯时间归因混淆

详细审计：`audit/checkpoint_audit.md`、`audit/checkpoint_audit.json`。

### 3.2 复用通过条件

| 项目 | M0 | VP-Time |
|---|---|---|
| 数据 | Phase2/3 frozen | 同 |
| 数据 SHA256 | 与 Phase8D manifest 一致 | 同 |
| 负采样 | Natural 1:99 | 同 |
| 模型主体 | 双流 Transformer + Candidate-aware Query | 同 |
| 初始化 | 63 common keys，max abs diff 0 | 同 |
| 训练 | 3 epochs, batch128, AdamW 1e-3 | 同 |
| checkpoint 选择 | 最佳 filtered validation HR@5 | 同 |
| 评估分母 | 312,760 | 同 |
| Seed | 2026 | 2026 |
| best epoch | 3 | 3 |
| best val HR@5 | 0.825904 | 0.847091 |

统一评估后 M0/VP-Time 与 Phase8D 指标逐位一致：

- M0 Test HR@5 = 0.7981711216268065
- VP-Time Test HR@5 = 0.8351099884895766

**审计结论：M0 与 VP-Time 成功复用；M1a-Full 未使用。**

---

## 4. 代码修改说明

`FeatureConfig` 增加：

```python
use_video_time: bool | None
use_problem_time: bool | None
```

旧 Phase8D checkpoint 的 `use_age=True` 在后处理中兼容解释为两条流都开启。

`FlexUniEduRecModel`：

- Video 历史流仅在 `use_video_time=True` 时加 `age_emb`；
- Problem 历史流仅在 `use_problem_time=True` 时加 `age_emb`；
- 关闭某流后，该流没有任何 age 路径；
- 双流 Transformer、Candidate-aware Query、候选资源同时查询两条流均不变；
- 资源 ID、类型、side 信息未改。

### Sanity check

合成 batch 上的最大输出变化：

| 配置 | 改 Video age | 改 Problem age |
|---|---:|---:|
| M0 | 0 | 0 |
| V-Time | 0.00654 | **0** |
| P-Time | **0** | 0.00323 |
| VP-Time | 0.00555 | 0.00294 |

关闭的流严格不变；没有其他 age 路径。

---

## 5. 训练配置

仅训练：

- V-Time / Seed 2026
- P-Time / Seed 2026

配置与 Phase8D Seed 2026 一致：

- 3 epochs
- batch size 128
- AdamW，lr 1e-3，weight decay 1e-6
- max_len 50
- 相同训练/验证/test 数据
- 相同 Natural 1:99 负采样
- 相同 63 common-key 初始化，max abs diff 0
- 最佳 filtered validation HR@5 checkpoint
- 未修改优化器、学习率、batch、epoch 或 early stopping

训练结果：

| 模型 | best epoch | best val HR@5 | Test HR@5 |
|---|---:|---:|---:|
| V-Time | 3 | 0.828165 | **0.808802** |
| P-Time | 3 | 0.839783 | **0.826982** |

---

## 6. 四组模型核心指标

Natural–Filtered，N = 312,760，Seed 2026。

| 模型 | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| M0 | 0.798171 | 0.847944 | 0.701173 | 0.717367 | 0.680425 |
| V-Time | **0.808802** | **0.859042** | **0.706710** | **0.723100** | **0.683960** |
| P-Time | **0.826982** | **0.875320** | **0.718834** | **0.734641** | **0.693331** |
| VP-Time | **0.835110** | **0.878920** | **0.735222** | **0.749542** | **0.711520** |

### 配对差值（同一 Seed）

| 比较 | Overall HR@5 | HR@10 | NDCG@5 | MRR |
|---|---:|---:|---:|---:|
| V-Time − M0 | **+1.06pp** | +1.11pp | +0.55pp | +0.35pp |
| P-Time − M0 | **+2.88pp** | +2.74pp | +1.77pp | +1.29pp |
| VP-Time − M0 | **+3.69pp** | +3.10pp | +3.41pp | +3.11pp |
| VP-Time − P-Time | **+0.81pp** | +0.36pp | +1.64pp | +1.82pp |
| VP-Time − V-Time | **+2.63pp** | +1.99pp | +2.85pp | +2.76pp |

**单 Seed；没有置信区间或显著性声明。**

---

## 7. Video / Problem 分类型

| 模型 | Video HR@5 | Video NDCG@5 | Problem HR@5 | Problem NDCG@5 |
|---|---:|---:|---:|---:|
| M0 | 0.615921 | 0.481854 | 0.822838 | 0.730856 |
| V-Time | **0.710707** | **0.558122** | 0.822079 | 0.726821 |
| P-Time | **0.795060** | **0.630185** | **0.831303** | **0.730833** |
| VP-Time | **0.823275** | **0.657202** | **0.836712** | **0.745782** |

配对差值：

| 比较 | Video HR@5 | Problem HR@5 |
|---|---:|---:|
| V-Time − M0 | **+9.48pp** | **−0.08pp** |
| P-Time − M0 | **+17.91pp** | **+0.85pp** |
| VP-Time − M0 | **+20.74pp** | **+1.39pp** |
| VP-Time − P-Time | +2.82pp | +0.54pp |
| VP-Time − V-Time | +11.26pp | +1.46pp |

**关键观察：**

- V-Time 的收益几乎全部在 Video；
- P-Time 的收益也主要在 Video，Problem 仅 +0.85pp；
- VP-Time 的 Video/Problem 均正，但 Video 占主导；
- **Problem 历史时间特征并没有表现出“只改善 Problem”**。

---

## 8. VV / VP / PV / PP

| 模型 | VV | VP | PV | PP |
|---|---:|---:|---:|---:|
| M0 | 0.612371 | 0.711480 | 0.632980 | 0.824192 |
| V-Time | 0.725455 | 0.699094 | 0.639832 | 0.823575 |
| P-Time | 0.804776 | 0.738066 | 0.748365 | 0.832437 |
| VP-Time | 0.842687 | 0.754381 | 0.729991 | 0.837713 |

配对差值：

| 比较 | VV | VP | PV | PP |
|---|---:|---:|---:|---:|
| V-Time − M0 | **+11.31pp** | −1.24pp | +0.69pp | −0.06pp |
| P-Time − M0 | **+19.24pp** | +2.66pp | **+11.54pp** | +0.82pp |
| VP-Time − M0 | **+23.03pp** | +4.29pp | **+9.70pp** | +1.35pp |
| VP-Time − P-Time | +3.79pp | +1.63pp | −1.84pp | +0.53pp |

- 时间特征主要提升 **VV**；
- P-Time 同时提升 **PV**；
- **VP-Time 的 PV 反而低于 P-Time**，说明 Video 时间与 Problem 时间在 PV 上不是简单叠加；
- **Problem 的 PP 提升很小**。

---

## 9. Cold-start Video

N = 8,093。

| 模型 | Cold HR@5 | Cold NDCG@5 | Cold MRR |
|---|---:|---:|---:|
| M0 | 0.187199 | 0.099991 | 0.120568 |
| V-Time | **0.334363** | **0.183626** | **0.186016** |
| P-Time | **0.416162** | **0.228277** | **0.218990** |
| VP-Time | **0.458421** | **0.245323** | **0.225912** |

在 **Natural–Filtered** 协议下，时间特征没有恶化 Cold-start Video，反而明显提升。

这与 Phase 9B（严格时间/流行度匹配）中 cold-start Video 大幅恶化并不矛盾；两者负样本难度和分布不同。

---

## 10. 与 Phase 9B 对照

| 评估 | Video Δ | Problem Δ | Overall Δ |
|---|---:|---:|---:|
| Phase 9B A/dist（严格时间+流行度匹配） | **−0.62pp** | **+5.08pp** | **+4.47pp** |
| Phase 9C V-Time（Natural） | **+9.48pp** | −0.08pp | +1.06pp |
| Phase 9C P-Time（Natural） | **+17.91pp** | **+0.85pp** | **+2.88pp** |
| Phase 9C VP-Time（Natural） | **+20.74pp** | +1.39pp | **+3.69pp** |

**不能把绝对 HR 或 Δ 跨协议比较。**

- Phase 9B 的 Problem +5.08pp 是严格匹配负例下的结果；
- Phase 9C P-Time 的 Problem 仅 +0.85pp，**没有复现 9B 的幅度**；
- Phase 9C 的 Video 增益很大，但 9B 匹配后 Video 为负；
- 这支持“Natural 协议下的 Video 时间收益包含负样本分布/时间 shortcut”的解释；
- 9C 的 P-Time 仍为正，但主要提升 Video，不能视为 9B Problem 信号的直接复现。

---

## 11. 当前结果能够支持的结论

1. **V-Time 在 Natural–Filtered 下有正向整体收益**：+1.06pp，收益集中在 Video（+9.48pp）。
2. **P-Time 有更大的整体收益**：+2.88pp；但主要来自 Video（+17.91pp），Problem 仅 +0.85pp。
3. **VP-Time 最好**：+3.69pp；Video +20.74pp，Problem +1.39pp。
4. **Video 时间特征不是“没有独立价值”**：在 Natural 协议下 V-Time Video +9.48pp。
5. **Problem 历史时间特征对 Problem 的直接收益很小**；P-Time 的大收益主要是跨流/Video 效应。
6. **VP-Time 仅比 P-Time 高 0.81pp Overall**，不能称为明显优于 P-Time；Video 仅 +2.82pp，Problem +0.54pp。
7. **本阶段结果符合 Case B**（V-Time 与 P-Time 都有正向），但收益结构不符合原假设的“Problem-only”。

---

## 12. 尚不能确认的假设

1. 不能确认 Video 时间收益是稳定的独立信号；
   它在 Phase 9B 严格匹配后为负，本阶段 Natural 为正，二者方向不一致。
2. 不能确认 Problem 时间的独立 Problem 价值；
   P-Time 的 Problem HR@5 只 +0.85pp，且 NDCG@5 约持平。
3. 不能确认 VP-Time 优于 P-Time 的 0.81pp 是稳定效应；
   单 Seed、Natural 协议、无置信区间。
4. 不能确认 Cold-start 提升会迁移到匹配负例或真实排序场景。
5. 不能确认任何机制性解释；Natural 负样本的时间分布是明显混杂。

---

## 13. 是否建议追加 Seed 2027/2028

**建议：先审阅，不自动追加。**

从单 Seed 规则看，结果属于 **Case B**（V-Time 和 P-Time 都正向），按预设规则可以建议追加两个 Seed 验证稳定性。

但需要明确：

- V-Time 的 +1.06pp 主要来自 Video；
- P-Time 的 +2.88pp 也主要来自 Video，Problem 只有 +0.85pp；
- Phase 9B 严格匹配下 Video 为负；
- 当前 Natural 结果很可能包含 Video 时间 shortcut。

因此建议：

1. **如果继续**：追加 V-Time / P-Time 的 Seed 2027、2028，确认方向是否稳定；
2. **不要在追加 Seed 前进入 M2/M1b/M3**；
3. 如果目标是验证 Phase 9B 的 Problem 专用时序方向，当前 9C 的 P-Time 结果**不足以支持直接建模**。

**本阶段到此停止；没有自动追加任何 Seed。**

---

## 14. 产物路径

数据：

```
data/processed/v3\phase9c_temporal_attribution_lite\
  config/phase9c_config.json
  checkpoints/V-Time/seed_2026/best.pt
  checkpoints/P-Time/seed_2026/best.pt
  metrics/per_model_metrics.csv
  metrics/type_metrics.csv
  metrics/transition_metrics.csv
  metrics/cold_start_metrics.csv
  metrics/paired_deltas.json
  logs/
  audit/checkpoint_audit.json
  audit/checkpoint_audit.md
  audit/config_audit.json
  audit/data_integrity_audit.json
  audit/sanity_check.json
  V3_phase9c_temporal_attribution_lite_report.md
```

项目日志：

```
.\logs\phase9c_temporal_attribution_lite\
  train.log
  eval.log
```

代码：

```
scripts/phase9c_train_lite.py
scripts/phase9c_eval_lite.py
src/model_v3/phase8/flex_model.py  (independent time switches)
```
