# UniEduRec V3 — Phase 3 产物（候选池 + 负采样）

状态：**完成，待验收**（2026-11-27）
输出目录：`data/processed/v3\phase3`
OpenSpec change：`v3-mooccubex-unified-ranking`（tasks 4.3–4.5）

> 本轮只做数据与评估协议，不进入模型训练。

---

## 1. 产物清单

| 文件 | 行数 | 大小 |
|---|---:|---:|
| `candidate_pool.parquet` | 1,417,808 | 9.0 MB |
| `samples_natural_valid.parquet` | 320,310 | 231 MB |
| `samples_natural_test.parquet` | 320,310 | 231 MB |
| `samples_balanced_valid.parquet` | 320,310 | 391 MB |
| `samples_balanced_test.parquet` | 320,310 | 391 MB |
| `stats_phase3.json` | — | 2.3 KB |
| `manifest_phase3.json` | — | 2.0 KB |

---

## 2. 候选池

来源：Phase 2 `eligibility_video/problem.parquet` 的 `eligible_k1=True`。

```
Video items          68,766
Problem items     1,349,042
Total             1,417,808
Video ratio          4.850%
```

- 资格、流行度、候选池**分别保存**：
  - `phase2/eligibility_*`（资格）；
  - `phase2/popularity_*`（流行度）；
  - `phase3/candidate_pool.parquet`（候选池，派生）。
- 候选池是统一空间 `C = C_V ∪ C_P`，`item_type` 区分两类；
- 资源资格/流行度未在此阶段修改。

---

## 3. 负采样协议

### Natural

- 每个 target 99 个负例；
- 类型按**候选池类型比例**采样：`p_video = 68,766 / 1,417,808 = 4.850%`；
- 类型内 item 均匀采样；
- 实测负例类型分布：Video **4.854%**，Problem 95.146%。

### Type-balanced

- 每个 target **49 Video + 50 Problem**（99 个）；
- 类型内 item 均匀采样；
- 实测 Video 占比 **49.495%**。

### 公共规则

- 每个 target 独立采样，**without replacement**；
- 排除：
  - target 之前的用户已消费资源（valid30 视频 / 全部做题）；
  - 正例自身；
- 负例必须在候选池内；
- 每个 target 使用**稳定 seed**：
  `sha256(seed | user_id | split | event_idx)`；
- 负例按 `(type, item_id)` 排序后写出，保证字节级可复现；
- 所有 baseline 读取同一份样本文件。

---

## 4. Validation / Test 样本数量

| Split | Natural targets | Balanced targets |
|---|---:|---:|
| Validation | 320,310 | 320,310 |
| Test | 320,310 | 320,310 |

每个 target 恰好 **99** 个负例（`n_neg_hist = {99: 320,310}`）。

---

## 5. Filtered / Full target 数量

Test split：

| 口径 | 数量 | 说明 |
|---|---:|---|
| **Full** | **320,310** | 全部 test targets；cold-start 计 miss |
| Non-repeat main | 318,390 | 排除 1,920 个重复 target |
| **严格 Filtered** | **312,760** | 非重复且 `positive_eligible=True` |
| Positive ineligible | 5,731 | 资源不在 k=1 池中（含 101 个重复） |
| Repeat | 1,920 | 全部为视频重复 |

Validation split：

| 口径 | 数量 |
|---|---:|
| Full | 320,310 |
| Non-repeat | 319,267 |
| 严格 Filtered | 315,815 |
| Positive ineligible | 3,482 |
| Repeat | 1,043 |

> 318,390 是"非重复 main test"，其中 5,630 为 cold-start；
> 严格 Filtered 分母是 **312,760**。样本文件同时保存 `positive_eligible` 与
> `is_repeat_target`，两种口径都可直接计算。

### 5.1 Repeat × Ineligible 交叉表（从明细数据核实）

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

- Test 交集 = **101**（实际核实）；
- Validation 交集 = **30**（实际核实）；
- 明细：`phase3/cross_tabs.json`；
- 评估协议：`docs/V3_evaluation_protocol.md`。

---

## 6. 负例类型分布

| 文件 | Video neg | Problem neg | Video 占比 |
|---|---:|---:|---:|
| `samples_natural_valid` | 1,539,524 | 30,171,166 | 4.855% |
| `samples_natural_test` | 1,539,331 | 30,171,359 | 4.854% |
| `samples_balanced_valid` | 15,695,190 | 16,015,500 | 49.495% |
| `samples_balanced_test` | 15,695,190 | 16,015,500 | 49.495% |

- Natural 的 4.854% 是 **Phase 2 训练样本候选池**比例；
- 全量审计口径的 4.95% 对应 all-time 池（71,419 / 1,371,695）；两者差异来自只出现在 valid/test 的资源；
- 未意外改变分布。

---

## 7. 冲突检查

生成时按构造保证：

```
positive in negatives         0
consumed item in negatives    0
duplicate negatives           0
out-of-pool negatives         0
```

`stats_phase3.json` 的 `conflicts` 为空。

---

## 8. 可复现性

- 每个 target 的 seed 由 `(seed, user_id, split, event_idx)` 稳定哈希得到；
- 负例集合排序后写出；
- `scripts/validate_phase3.py` 抽样重算并逐项比较（见校验结果）；
- manifest 记录 seed、输入 checksum 与输出大小。

### 8.1 全量输出 checksum（SHA256）

| 文件 | SHA256 |
|---|---|
| `candidate_pool.parquet` | `184766aa78769da564e8d668993617d3d00f2d6bfa79c89fb403903267d4bd45` |
| `samples_natural_valid.parquet` | `380fb09d4cfc2f77e439ff82f01ec34077b4e7746c8c44a188dcd7bbdd27a254` |
| `samples_natural_test.parquet` | `99c6f228f83a0276d07d8d16dec8df13e43b1a9ee9684c1984a23222cff5aa66` |
| `samples_balanced_valid.parquet` | `c58f11984bead34a147abebfd633e7a854db05927b45a034067dd8dd850a6510` |
| `samples_balanced_test.parquet` | `af2ad8dc4d53fa02b35fddbf0886fb88792c4d0f04b30592b6a31faf276f73a4` |

明细：`phase3/checksums_phase3.json` 与 `checksums_phase3.sha256`。

### 8.2 全量重新生成对比（完成）

同配置（seed=2026, n_neg=99）重新生成到 `phase3_repro/`，逐文件比较 SHA256：

| 文件 | 结果 |
|---|---|
| `candidate_pool.parquet` | ✅ 一致 |
| `samples_natural_valid.parquet` | ✅ 一致 |
| `samples_natural_test.parquet` | ✅ 一致 |
| `samples_balanced_valid.parquet` | ✅ 一致 |
| `samples_balanced_test.parquet` | ✅ 一致 |

```
ALL_MATCH = True
```

同输入、同配置、同 seed 下，全量生成结果**字节级一致**。
这验证的是全量生成过程，而不仅是少量用户抽样。

### 8.3 验证边界

- 少量用户抽样重算只能证明**采样逻辑**可复现；
- 全量 checksum 对比用于证明**全量生成过程**可复现；
- 不得仅凭抽样宣称全量已验证。

---

## 9. 校验

`scripts/validate_phase3.py` → **PASS**

```
[OK] candidate_pool rows: 1,417,808
[OK] sample rows: 320,310 × 4
[OK] n_neg=99: 320,310 × 4
[OK] non_repeat: 318,390
[OK] filtered_eligible: 312,760
[OK] repeat: 1,920
[OK] positive_ineligible: 5,731
[OK] natural neg video ratio: 0.0485
[OK] balanced neg video ratio: 0.4949
[OK] conflicts: {}
[OK] repro/conflict sample: 6/6 targets, repro=True, conflict=False
RESULT: PASS
```

抽样重算覆盖 3 个用户 × 2 协议，负例集合与文件完全一致，且正例/已消费资源未进入负例。

---

## 10. 复现命令

```bash
python -m src.data_mooccubex.phase3 \
  --root "data/processed/v3" \
  --seed 2026 --n-neg 99

python scripts/validate_phase3.py \
  --root "data/processed/v3"
```

运行耗时约 **352 秒**。

---

## 11. 说明与边界

1. **1:99 sampled ranking**：论文必须明确说明，不能称为 full-catalog ranking。
2. **Natural 4.854%**：是训练样本候选池的实际比例；不是 all-time 的 4.95%。
3. **Balanced 49/50**：99 为奇数，采用 49 Video + 50 Problem；已在文档中明确。
4. **Filtered/Full 共用同一分数与负例**；Filtered 只改变评估分母。
5. **未做 popularity-based 负采样**：当前为类型内均匀采样；popularity-based 作为后续敏感性实验。
6. **不进入模型训练**：等待数据与评估协议验收。
