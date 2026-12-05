# UniEduRec V3 — 评估协议（冻结）

状态：**已确认冻结**（2026-11-27）
适用范围：Phase 3 之后所有 baseline 与 UniEduRec 模型。
数据：`data/processed/v3\phase3`

---

## 1. 候选与样本

- 候选空间：统一 `C = C_V ∪ C_P`（Video + Problem）；
- 每个 test/valid target 固定 **1 positive + 99 negatives**；
- 所有 baseline 读取**完全相同的样本文件**：
  - `samples_natural_valid.parquet`
  - `samples_natural_test.parquet`
  - `samples_balanced_valid.parquet`
  - `samples_balanced_test.parquet`
- **1:99 sampled ranking**，不是 full-catalog ranking；论文必须明确说明。

采样协议：

| 协议 | 定位 | 类型构成 |
|---|---|---|
| **Natural** | 主协议 | 按候选池比例：Video 4.85% / Problem 95.15% |
| **Type-balanced** | 采样敏感性 | 49 Video + 50 Problem |

---

## 2. 评估协议

### 2.1 Filtered（主指标）

定义：

```
positive_eligible == True AND is_repeat_target == False
```

- Test 分母：**312,760**；
- HR@K、NDCG@K、MRR 只在该子集上计算；
- 同时报告：
  - Non-repeat coverage = 312,760 / 318,390 = **98.23%**；
  - Video coverage = **92.18%**；
  - Problem coverage = **99.11%**；
  - Cold-start 数量 / 比例 = **5,630 / 318,390 = 1.77%**。

### 2.2 Full（补充指标）

定义：

```
全部 320,310 个 test target
```

- 以下 target 一律计为 **miss**（rank = ∞）：
  - `positive_eligible == False`（含 cold-start）；
  - `is_repeat_target == True`。
- 分母固定为 **320,310**，不得删除任何 target；
- Full 不代表模型具备 cold-start 推荐能力，只是端到端补充口径。

### 2.3 Non-repeat main（中间口径）

定义：

```
is_repeat_target == False
```

- 分母 **318,390**；
- cold-start target 计为 miss；
- 用于与 Filtered 对照，说明 1.77% cold-start 的影响。

### 2.4 一致性要求

- Filtered / Non-repeat / Full 使用**同一模型、同一候选池、同一负采样文件**；
- Filtered 只改变评估分母，不得改变候选或负采样；
- 不允许为不同协议重新采样或重新打分。

---

## 3. Repeat × Ineligible 交叉表（明细核实）

Test（320,310）：

| Repeat | Ineligible | Count |
|---|---|---|
| False | False | **312,760** |
| False | True | **5,630** |
| True | False | **1,819** |
| True | True | **101** |
| Total | | **320,310** |

Validation（320,310）：

| Repeat | Ineligible | Count |
|---|---|---|
| False | False | **315,815** |
| False | True | **3,452** |
| True | False | **1,013** |
| True | True | **30** |
| Total | | **320,310** |

派生关系：

```
Strict Filtered = eligible AND non-repeat
Non-repeat      = 全部非重复 target
Full            = 全部 target
```

Test 中 Repeat 与 Ineligible 的交集为 **101**（实际核实）；
Validation 中交集为 **30**（实际核实）。

---

## 4. 指标

- **HR@5 / HR@10**
- **NDCG@5 / NDCG@10**
- **MRR**

排名定义：

```
rank = 1 + #{negative: score(negative) > score(positive)}
```

- 并列时 positive 视为靠前；
- 若 target 在 Full 中属于 miss，则 rank = ∞；
- NDCG@K 使用 binary gain：`1/log2(rank+1)`（rank ≤ K），否则 0；
- HR@K = `1[rank ≤ K]`；
- MRR = `1/rank`。

报告维度：

- Overall；
- Video targets / Problem targets；
- VV / VP / PV / PP 切片（prev_type → target_type）；
- Filtered / Non-repeat / Full；
- Natural / Type-balanced。

---

## 5. 数据切分

- Validation：320,310 targets（5 / S0 user）；
- Test：320,310 targets（5 / S0 user）；
- 主指标以 **Test** 为准；Validation 用于开发与调参；
- 不得用 Test 调参。

---

## 6. 可复现性

- 每个 target 的负采样 seed：
  `sha256(seed | user_id | split | event_idx)`；
- 负例集合按 `(type, item_id)` 排序后写出；
- Phase 3 输出 checksum 见 `phase3/checksums_phase3.json`；
- 同配置全量重新生成后 checksum 对比（见 `docs/V3_phase3_output.md`）。

---

## 7. 论文表述要求

1. 明确写 **1:99 sampled ranking**，不得称为 full-catalog ranking；
2. 主表使用 **Filtered**，并同时报告 coverage 与 cold-start rate；
3. Full 作为补充，明确说明 cold-start 计为 miss；
4. Natural 为主协议，Type-balanced 为采样敏感性；
5. 不得将类型预测准确率替代资源排序指标；
6. 不得声称模型解决了 cold-start 推荐。
