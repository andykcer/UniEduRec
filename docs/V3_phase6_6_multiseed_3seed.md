# UniEduRec V3 — Phase 6.6 三 Seed 配对稳定性实验

日期：2026-12-01
Seeds：2026 / 2027 / 2028
模型：Baseline vs Course-enhanced（α=0.1）
数据：Phase 5 冻结 `training_pairs.parquet`（1,248,781）；Natural–Filtered Test（312,760）
环境：`.\conda_envs\uniedurec_cu126`（torch 2.14.0+cu126，GTX 1650 4GB）

---

## 0. 结论摘要

1. **配对实验严格完成**：6 次训练（3 seeds × 2 models），公共参数初始化 63 keys max diff 0.0；固定 3 epochs；完整 Filtered Validation 选择 best。
2. **Video HR@5 / NDCG@5 没有稳定复现提升**：
   - Video HR@5 配对差值：**-1.37 / +15.29 / -0.42 pp**；
   - mean **+4.50pp**，std **9.36pp**，95% CI [-18.75, +27.75]；
   - 只有 **1/3** Seed 为正，paired t p=0.493，Wilcoxon p=1.000。
3. **Video per-target AUC 稳定改善**：
   - 差值 **+3.53 / +3.57 / +2.63 pp**；
   - mean **+3.24pp**，95% CI [+1.92, +4.56]；3/3 为正；t p=0.009（Wilcoxon p=0.25，n=3 下限）。
4. **Matched AUC 稳定改善**：
   - 差值 **+4.43 / +5.24 / +4.07 pp**；
   - mean **+4.58pp**，95% CI [+3.09, +6.07]；3/3 为正；t p=0.006。
5. **Problem 没有被稳定牺牲**：
   - Problem HR@5 差值 +0.43 / +1.20 / -0.07 pp，mean +0.52pp；
   - VP 差值 +1.18 / +2.02 / +0.69 pp，3/3 为正；
   - Phase 6.5 的 Problem/VP 退化没有复现，更像单 seed 波动。
6. **seed2027 是异常驱动点**：
   - 其 Baseline Video HR@5 仅 0.5539，而 2026/2028 为 0.6159/0.6152；
   - Course 在 seed2027 上 +15.29pp，并且 **unused/fallback** 组也 +12.43pp；
   - 说明该 Seed 的收益包含明显的训练/初始化波动，不能全部归因于 Course。
7. **Phase 6.5 的 Video HR 提升没有在配对多 Seed 中复现**；但 AUC / matched AUC 的一致改善说明
   Course 信息确实改变了细粒度排序，只是没有稳定转化为 top-5 HR。

---

## 1. 配对与训练审计

### 1.1 初始化

对每个 Seed：

```
common state keys = 63
max abs diff = 0.0
course-only keys = ['course_idx', 'course_emb.weight']
course_emb zero-initialized = True
```

Baseline 和 Course 使用同一公共初始化；Course-only 参数不消耗公共 RNG。

### 1.2 数据与训练

| 项 | 值 |
|---|---|
| Training records | 1,248,781 |
| Negatives / positive | 4 |
| Batch size | 128 |
| d / layers / heads / max_len | 64 / 2 / 4 / 50 |
| Epochs | 3（固定） |
| Optimizer | AdamW, lr=1e-3, wd=1e-6 |
| Validation | 完整 Filtered，n=315,815 |
| Checkpoint selection | Validation HR@5 |
| Test | 仅在训练完成后评估 |

### 1.3 训练结果

| Seed | Model | Best epoch | Val HR@5 | Train BPR (best epoch) | Epoch 秒 |
|---|---:|---:|---:|---:|---:|
| 2026 | Baseline | 3 | 0.8259 | 0.0019 | 1547 |
| 2026 | Course | 3 | 0.8288 | 0.0016 | 1541 |
| 2027 | Baseline | 3 | 0.8099 | 0.0037 | 1514 |
| 2027 | Course | 2 | 0.8291 | 0.0129 | 1531 |
| 2028 | Baseline | 2 | 0.8237 | 0.0125 | 1515 |
| 2028 | Course | 2 | 0.8230 | 0.0122 | 1532 |

Validation mean：

- Baseline：0.8198
- Course：0.8270
- 配对差：+0.72pp；2/3 为正

训练稳定性：

- loss / params / gradients / scores 全部 finite；
- 每个 epoch 20 次梯度检查；
- score check 25,600 个分数，NaN/Inf=0；
- Course embedding 非零行 1,606；Course 梯度检查行 13–19（采样时点）；
- GPU 峰值 allocated 2,073–2,086 MiB；无 OOM。

GPU 非确定性：

- memory-efficient attention 报 non-deterministic 警告；
- 已启用 cudnn deterministic / `use_deterministic_algorithms(warn_only=True)`；
- **不宣称 bit-level reproducibility**；同 Seed 的数据、负采样、公共初始化、顺序一致。

---

## 2. 每个 Seed 的 Test 结果（Natural–Filtered）

| Seed | Model | Overall HR@5 | Video HR@5 | Video NDCG@5 | Video AUC | Problem HR@5 | VP HR@5 | Matched AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026 | Baseline | 0.7982 | 0.6159 | 0.4819 | 0.7470 | 0.8228 | 0.7115 | 0.6047 |
| 2026 | Course | 0.8003 | 0.6022 | 0.4777 | 0.7823 | 0.8272 | 0.7233 | 0.6489 |
| 2027 | Baseline | 0.7791 | 0.5539 | 0.4208 | 0.7450 | 0.8095 | 0.6985 | 0.5979 |
| 2027 | Course | 0.8079 | 0.7068 | 0.5685 | 0.7807 | 0.8216 | 0.7187 | 0.6503 |
| 2028 | Baseline | 0.7974 | 0.6152 | 0.4765 | 0.7467 | 0.8221 | 0.7021 | 0.6038 |
| 2028 | Course | 0.7963 | 0.6110 | 0.4751 | 0.7730 | 0.8214 | 0.7091 | 0.6445 |

### 配对差值（Course − Baseline）

| Metric | 2026 | 2027 | 2028 | Mean | Std | 95% CI | Positive | t p | Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Overall HR@5 | +0.22 | +2.88 | -0.11 | **+1.00pp** | 1.64pp | [-3.08, +5.07] | 2/3 | 0.403 | 0.500 |
| Video HR@5 | -1.37 | +15.29 | -0.42 | **+4.50pp** | **9.36pp** | [-18.75, +27.75] | **1/3** | 0.493 | 1.000 |
| Video NDCG@5 | -0.41 | +14.77 | -0.14 | +4.74pp | 8.69pp | [-16.85, +26.32] | 1/3 | 0.445 | 1.000 |
| Video per-target AUC | +3.53 | +3.57 | +2.63 | **+3.24pp** | 0.53pp | **[+1.92, +4.56]** | **3/3** | **0.009** | 0.250 |
| Problem HR@5 | +0.43 | +1.20 | -0.07 | +0.52pp | 0.64pp | [-1.06, +2.11] | 2/3 | 0.292 | 0.500 |
| VP HR@5 | +1.18 | +2.02 | +0.69 | +1.30pp | 0.67pp | [-0.37, +2.97] | **3/3** | 0.079 | 0.250 |
| Matched AUC | +4.43 | +5.24 | +4.07 | **+4.58pp** | 0.60pp | **[+3.09, +6.07]** | **3/3** | **0.006** | 0.250 |

**统计限制**：n=3，Wilcoxon signed-rank 双侧最小可能 p=0.25；t-test 即使 p<0.05，也不能代替多种子证据。AUC/matched AUC 方向 3/3 一致，但 HR@5 只有 1/3。

---

## 3. Video 长尾与冷启动

### 3.1 Popularity 分组

| bucket | Baseline mean HR@5 | Course mean HR@5 | Diff mean | Positive | Baseline AUC | Course AUC | Diff AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.2345 | 0.2607 | +2.62pp | 1/3 | 0.4356 | 0.4674 | **+3.17pp**（3/3） |
| 2-5 | 0.3170 | 0.3447 | +2.77pp | 1/3 | 0.5332 | 0.5699 | **+3.67pp**（3/3，p=.004） |

per-seed pop1 HR 差值：**-4.55 / +14.45 / -2.05pp**；
pop2-5：**-4.14 / +14.91 / -2.46pp**。

结论：**长尾 AUC 稳定改善，但长尾 HR@5 不稳定**，仍由 seed2027 主导。

### 3.2 Train positive count

| group | Baseline mean HR@5 | Course mean HR@5 | Diff mean | Positive | Diff AUC |
|---|---:|---:|---:|---:|---:|
| 0 | 0.1890 | 0.2082 | +1.92pp | 1/3 | **+3.17pp**（3/3，p=.052） |
| 1 | 0.4199 | 0.4837 | +6.38pp | 1/3 | **+5.38pp**（3/3，p=.004） |

per-seed train0 HR：**-5.21 / +12.60 / -1.63pp**；
train1：**-2.90 / +22.03 / 0.00pp**。

结论：冷启动的**细粒度 AUC** 一致改善，但 **HR@5 没有复现**。

### 3.3 Course 信号分组

| Course pos | Baseline mean HR@5 | Course mean HR@5 | Diff mean | Positive | Diff AUC |
|---|---:|---:|---:|---:|---:|
| 1 | 0.1579 | 0.1447 | -1.32pp | 1/3 | — |
| 2-5 | 0.1738 | 0.1479 | -2.60pp | 1/3 | — |
| 6-20 | 0.2571 | 0.2556 | -0.15pp | 1/3 | — |
| 21-100 | 0.3776 | 0.4269 | +4.92pp | 1/3 | — |
| >100 | 0.7454 | 0.8008 | +5.54pp | **3/3** | **+3.78pp**（3/3，p=.016） |
| unused | 0.5489 | 0.5719 | +2.30pp | 1/3 | — |

per-seed >100 HR：**+0.86 / +14.92 / +0.85pp**；
per-seed unused HR：**-3.45 / +12.43 / -2.08pp**。

解释：

- strong Course（>100）的 AUC 方向 3/3，说明共享表示对强信号 Course 有稳定细粒度收益；
- HR 增益在 2026/2028 只有 +0.85pp，seed2027 的 +14.92pp 拉高均值；
- **unused 组也出现 +12.43pp（seed2027）**，证明 seed2027 含有全局训练波动，不能把全部收益归因于 Course。

---

## 4. Problem 与 transition

| Metric | 2026 | 2027 | 2028 | Mean | Positive |
|---|---:|---:|---:|---:|---:|
| Problem HR@5 | +0.43 | +1.20 | -0.07 | +0.52pp | 2/3 |
| Problem NDCG@5 | +0.70 | +1.90 | -0.12 | +0.83pp | 2/3 |
| Problem MRR | +0.74 | +1.99 | -0.15 | +0.86pp | 2/3 |
| VV HR@5 | -1.37 | +15.41 | -0.26 | +4.59pp | 1/3 |
| **VP HR@5** | **+1.18** | **+2.02** | **+0.69** | **+1.30pp** | **3/3** |
| PV HR@5 | -1.37 | +14.75 | -1.20 | +4.06pp | 1/3 |
| PP HR@5 | +0.42 | +1.19 | -0.08 | +0.51pp | 2/3 |

**Phase 6.5 的 Problem/VP 退化没有复现**：
- 多 Seed 下 Problem 略升，VP 3/3 提升；
- 之前的退化更可能是单 seed 的训练波动。

---

## 5. 最终判断

### Q1：Course embedding 是否稳定改善 Video 整体排序？

**否（对 HR@5/NDCG@5）。**
Video HR@5 只有 1/3 Seed 为正；均值为正但方差极大，CI 跨 0。
**是（对 per-target AUC）。** AUC 3/3 改善，CI 不含 0。

### Q2：是否稳定改善长尾 Video？

**AUC 稳定，HR 不稳定。**
pop1/2-5 的 AUC 3/3 改善；HR@5 只有 seed2027 明显改善，2026/2028 为负。

### Q3：是否稳定改善冷启动 Video？

**AUC 稳定，HR 不稳定。**
train pos=0/1 的 AUC 3/3 改善；HR 只有 1/3 为正。

### Q4：Course 信号强度是否与收益相关？

**部分相关，但不能因果化。**
Course >100 的 HR 3/3 为正（2026/2028 仅 +0.85pp，2027 +14.92pp），
AUC 3/3；但 **unused 组在 seed2027 也 +12.43pp**，存在全局训练波动。
弱 Course（1/2-5）没有收益。

### Q5：是否牺牲 Problem？

**没有稳定牺牲。**
Problem HR@5 mean +0.52pp，VP 3/3 +1.30pp；
Phase 6.5 的退化未复现。

### Q6：Matched AUC 是否稳定改善？

**是。**
+4.58pp，3/3，95% CI [+3.09,+6.07]，t p=0.006。
说明 Course embedding 改善了**同 popularity 区间内的细粒度区分**。

### Q7：Phase 6.5 的提升是否可能主要来自重训随机性？

**是，至少 HR 提升部分不能复现。**
- Phase 6.5 seed2026 Video HR 提升 +6.87pp；配对多 Seed 的 seed2026 为 **-1.37pp**；
- seed2027 是异常驱动点，且 unused 组同步大幅提升；
- AUC/matched AUC 的稳定改善更像是真实表示效应；
- HR@5 的提升不稳定，不能宣称 Course embedding 已稳定解决 Video 排序。

**最终结论：**

> Course embedding 的收益只得到**部分复现**：
> **细粒度 AUC / matched AUC 稳定改善**；
> **Video HR@5 / NDCG@5、长尾 HR、冷启动 HR 没有稳定复现**；
> Problem 没有稳定退化；Phase 6.5 的 HR 提升不能作为稳健结论。

---

## 6. 是否进入下一阶段

**不建议直接进入结构性研究**（如 MoE、复杂 attention）作为“Course 成功”的延伸。

建议下一步二选一：

1. **诊断 AUC↑ 但 HR@5 不变**：检查 top-5 校准、score scale、同课程候选的排序；
2. **扩大 seeds 到 5**，但必须保留配对协议；当前 n=3、HR 方差 9.36pp，统计功效不足。
3. 若继续 Course 方向，优先验证 strong Course（>100）且单独报告；
   但 unused/seed2027 混杂仍未解释。

---

## 7. 产物

```
data/processed/v3\phase6_6_multiseed_3seed\
  seed_2026/{baseline,course}/{best.pt,last.pt,training_log.json,initialization_audit.json,test_metrics_filtered.json}
  seed_2027/...
  seed_2028/...
  per_seed_metrics.csv
  per_seed_metrics.json
  aggregate_metrics.csv
  paired_differences.csv
  statistical_tests.json
  summary.json
  gpu_audit.json
  gpu_benchmark.json
  gpu_validation_benchmark.json
  cpu_profile.json
  cost_estimate.json
```

日志：

```
.\logs\phase6_6_multiseed_3seed\
  seed_2026_baseline.log ... seed_2028_course.log
  eval_all.log
  conda_create.log
  pip_torch_cu126.log
  pip_deps.log
  pip_scipy.log
```

未覆盖 Phase 5 / Phase 6.5 checkpoint；所有产物在 E 盘。
