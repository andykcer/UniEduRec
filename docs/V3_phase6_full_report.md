# UniEduRec V3 — 全量训练与评估分布核查报告

日期：2026-11-29
输出根目录：`data/processed/v3\phase6_full`
训练日志：`.\logs\phase6\`
临时目录：`.\tmp\phase6`（已显式设置 TMP/TEMP/TORCH_HOME/PYTHONPYCACHEPREFIX）

---

## 1. 执行前检查

| 项 | 结论 |
|---|---|
| UniEduRec 300k 数据 | `phase4/training_pairs.parquet` 的 `RandomState(2026).choice` 子集 |
| 全量 SASRec / Dual | 同一 `training_pairs.parquet`，全部 1,248,781 records |
| 正例 | 每用户最后 20 个 train 事件；全量 64,062 用户 |
| 训练负例 | 4 / positive；排除 consumed + 未来 valid/test 正例 |
| 评估负例 | Phase 3 固定 Natural 99 negatives |
| 候选池 | Phase 3 `candidate_pool` 1,417,808 items |
| 指标代码 | 全部使用 `src/evaluation_v3/evaluate.py` |
| UniEduRec 全量加载 | 是；training_log records=1,248,781 |

**协议差异说明**：Phase 5 的 SASRec/Dual 收敛脚本在 checkpoint selection 时只用了 `samples_natural_valid` 的前 20k；
Phase 6 UniEduRec 全量训练使用**完整** validation（315,815 Filtered）。
SASRec Val/Test 的表面差距来自这个 20k 子集（见 §4）。

### 1.1 实际执行命令

```bash
# 审计 SASRec validation/test 分布 + 全量重评
python scripts/phase6_distribution_audit.py

# 全量 UniEduRec 训练
python scripts/phase6_full_train.py

# 四模型统一对比
python scripts/phase6_compare.py
```

运行前显式设置：

```
TMP=.\tmp\phase6
TEMP=.\tmp\phase6
TORCH_HOME=.\tmp\phase6\torch
PYTHONPYCACHEPREFIX=.\tmp\phase6\pycache
```

---

## 2. 全量 UniEduRec 训练

配置：

```
records        1,248,781
epochs         2（第 2 epoch 后 val 提升 >0.005，加训第 3 epoch）
batch_size     128
d / layers / heads / max_len = 64 / 2 / 4 / 50
optimizer      AdamW, lr=1e-3, weight_decay=1e-6
loss           BPR (1 positive + 4 negatives)
seed           2026
device         cpu
```

| epoch | train BPR | val HR@5 | val HR@10 | val MRR | 秒 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.1226 | 0.8125 | 0.8624 | 0.6844 | 6956 |
| 2 | 0.0116 | 0.8287 | 0.8724 | 0.7125 | 7209 |
| 3 | **0.0019** | **0.8293** | 0.8699 | 0.7174 | 7304 |

- 最佳 checkpoint：**epoch 3**（按 Validation Filtered HR@5）；
- 最后一个 epoch 与最佳均为 epoch 3，分别保存为 `uniedurec_best.pt` / `uniedurec_last.pt`；
- 继续训练第 4 epoch 的依据不足：train BPR 已接近 0，epoch2→3 val 仅 +0.0006。

稳定性：

```
每 epoch: train_loss finite = True
          params finite = True
          grad_checks = 20 / epoch, grads finite = True
          score_check = 25,600 scores, NaN = 0, Inf = 0
```

Best checkpoint 的 embedding / gradient 非零检查：

```
item_emb zero rows        0 / 1,417,809
user_emb zero rows        0 / 64,062
item_emb grad nonzero     15,296 / 90,739,776
user_emb grad nonzero     128 / 4,099,968
params with None grad     0
one-batch loss            3.69e-5
```

梯度非零但很稀疏、数值很小，与 train BPR 接近 0 一致；没有“梯度长期为零 / 参数完全不更新”的异常。

---

## 3. UniEduRec 全量评估

### Natural — Filtered

| split | n | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 315,815 | 0.8293 | 0.8699 | 0.7383 | 0.7515 | 0.7174 |
| Test | 312,760 | **0.7997** | 0.8467 | 0.7069 | 0.7222 | 0.6871 |

Test 分类型 / 切片（HR@5）：

```
Video 0.5883 | Problem 0.8283
VV 0.5830 | VP 0.7323 | PV 0.6140 | PP 0.8295
```

### Type-balanced — Filtered

| split | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| Validation | 0.8118 | 0.8503 | 0.7337 | 0.7462 | 0.7180 |
| Test | 0.7780 | 0.8230 | 0.6983 | 0.7129 | 0.6839 |

Test 分类型 / 切片（HR@5）：

```
Video 0.4190 | Problem 0.8266
VV 0.4018 | VP 0.6553 | PV 0.5019 | PP 0.8287
```

---

## 4. SASRec Validation / Test 差距核查

同一 best checkpoint 在全量 validation / test 上重评：

| split | n | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|
| Validation (full) | 315,815 | **0.8656** | 0.8898 | 0.8129 | 0.8207 | 0.8016 |
| Test | 312,760 | **0.8565** | 0.8845 | 0.7981 | 0.8072 | 0.7857 |

差距 **-0.92pp**。此前的 0.7998 是 **20k validation 子集**，不代表全量。

分布差异（真实存在）：

| 项 | Validation | Test |
|---|---:|---:|
| Video targets | 26,459 (8.3%) | 42,366 (13.2%) |
| Problem targets | 293,851 | 277,944 |
| VV / VP / PV / PP | 20,171 / 4,794 / 6,288 / 289,057 | 35,349 / 3,387 / 7,017 / 274,557 |
| Repeat | 1,043 (0.33%) | 1,920 (0.60%) |
| Ineligible | 3,482 (1.09%) | 5,731 (1.79%) |
| Cold-start (non-repeat) | 3,452 | 5,630 |
| History P50/P90/P99 | 133 / 483 / 1,339 | 138 / 488 / 1,344 |
| History Video P50/P90/P99 | 8 / 24 / 60 | 8 / 25 / 61 |
| History Problem P50/P90/P99 | 122 / 464 / 1,318 | 126 / 468 / 1,323 |
| Candidate pool P50 | 1,417,676 | 1,417,671 |
| Negatives/target | 99 | 99 |

协议核查：同一 checkpoint、同一 Natural 99 negatives、同一评估代码、同一 Filtered 定义。
**不存在评估协议不一致或泄漏**；差距来自 20k 子集不代表全量 + test 的真实分布差异
（test 视频 target 更多、repeat/ineligible 略高、popularity 略低）。

---

## 5. 全量统一对比（Natural — Filtered）

### Test

| model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| MF v2 | 0.6763 | 0.7167 | 0.6198 | 0.6329 | 0.6147 |
| Dual-stream (full) | 0.7871 | 0.8342 | 0.6890 | 0.7044 | 0.6678 |
| **UniEduRec (full)** | **0.7997** | **0.8467** | **0.7069** | **0.7222** | **0.6871** |
| **SASRec (full)** | **0.8565** | **0.8845** | **0.7981** | **0.8072** | **0.7857** |

分类型 / 切片 HR@5：

| model | Video | Problem | VV | VP | PV | PP |
|---|---:|---:|---:|---:|---:|---:|
| MF v2 | 0.4832 | 0.7024 | 0.4660 | 0.6722 | 0.5660 | 0.7028 |
| Dual full | 0.6580 | 0.8045 | 0.6617 | 0.6961 | 0.6405 | 0.8059 |
| UniEduRec full | 0.5883 | 0.8283 | 0.5830 | 0.7323 | 0.6140 | 0.8295 |
| SASRec full | **0.8445** | **0.8581** | **0.8896** | 0.6976 | **0.6280** | **0.8600** |

### Validation

| model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| MF v2 | 0.7310 | 0.7657 | 0.6808 | 0.6921 | 0.6756 |
| Dual-stream (full) | 0.8130 | 0.8557 | 0.7160 | 0.7300 | 0.6938 |
| **UniEduRec (full)** | **0.8293** | **0.8699** | **0.7383** | **0.7515** | **0.7174** |
| **SASRec (full)** | **0.8656** | **0.8898** | **0.8129** | **0.8207** | **0.8016** |

完整逐模型 / split / protocol / slice 指标：`phase6_full/comparison_results.csv`。

---

## 6. 验收结论

1. **UniEduRec 是否使用全部 1,248,781 records**：是。
2. **至少 2 个完整 epoch**：完成 3 个；第 3 个由 validation 驱动。
3. **有限性检查**：loss/params/gradients/scores 全部 finite，NaN/Inf = 0。
4. **SASRec Val/Test 差异解释**：Phase 5 SASRec/Dual 训练期 validation 仅用 20k 子集；
   SASRec 全量 validation 0.8656 vs test 0.8565（-0.92pp），协议一致，无泄漏；
   UniEduRec 全量训练使用完整 validation（315,815 Filtered）。
5. **UniEduRec 全量相对表现**：
   - 高于 MF v2（0.6763）与 Dual full（0.7871）；
   - 低于 SASRec full（0.8565）；
   - 差距主要在 Video（0.5883 vs 0.8445），Problem 接近（0.8283 vs 0.8581）。
6. **Video/Problem 与四切片**：见 §3/§5；UniEduRec 的 VP 0.7323 为本组最高，
   PP 0.8295，但 VV/PV 低于 SASRec。
7. **是否需要第 3 epoch**：已执行；第 4 epoch 无依据（val 提升仅 0.0006、train BPR≈0.002）。
8. **是否具备 Global/Single/Multi-Query 消融条件**：
   代码与数据协议已具备；但 UniEduRec 仍低于 SASRec，建议先做错误分析
   （尤其 Video 与 max_len 截断）再进入消融，避免在未解释的性能差距上做结构对比。

---

## 6.1 异常与注意事项

1. **无 NaN / Inf**：loss、参数、梯度、预测分数全部有限。
2. **Val/Test 差异已定位**：Phase 5 SASRec/Dual 训练期 validation 只用了前 20k；
   全量 validation 0.8656 与 test 0.8565 接近，**不是泄漏或协议问题**；
   UniEduRec 使用完整 validation 选择 checkpoint。
3. **UniEduRec 过拟合明显**：train BPR 0.1226 → 0.0019；epoch2→3 validation
   仅 +0.0006；第 4 epoch 无依据。
4. **UniEduRec 低于 SASRec**：主要在 Video（0.5883 vs 0.8445）；
   Problem 接近（0.8283 vs 0.8581）。本轮未调结构/学习率/max_len，符合约束。
5. **CPU-only**：无 CUDA，全量 3 epochs 约 5.96 小时；未使用 GPU。
6. **数据未改动**：Phase 2 / Phase 3 冻结数据、Leave-Last-10、99 Natural negatives
   均未修改。
7. **300k 结果仅作历史对照**，未与全量结果混在同一结论中。

---

## 7. 产物

`phase6_full/`：

```
uniedurec_best.pt
uniedurec_last.pt
training_log.json
validation_metrics.json
test_metrics.json
validation_test_distribution.json
training_audit.json
comparison_results.csv
comparison_results.json
```

日志：

```
.\logs\phase6\full_train.log
.\logs\phase6\distribution_audit.log
.\logs\phase6\comparison.log
```

存储合规（绝对路径）：

```
data/processed/v3\phase6_full     正式实验产物
.\logs\phase6             训练/审计/对比日志
.\tmp\phase6              临时目录（TMP/TEMP/TORCH_HOME/PYTHONPYCACHEPREFIX）
.\checkpoints\phase6      预留（本轮 checkpoint 已在 phase6_full）
```

- 实验产物、checkpoint、日志、临时文件均在 **E 盘**；
- `tempfile.gettempdir()` 在训练环境下解析为 `.\tmp\phase6`；
- 未修改 Phase 2 / Phase 3 冻结数据。

（注：Claude Code 自身的后台任务元数据文件由工具写入系统临时目录，不属于实验产物。）
