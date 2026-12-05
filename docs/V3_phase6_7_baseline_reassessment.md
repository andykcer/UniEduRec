# UniEduRec V3 — Phase 6.7 Task B：历史模型统一评估校准

日期：2026-12-01
输出：`data/processed/v3\phase6_7_baseline_reassessment\`
评估：Natural–Filtered，Test n=312,760；完整 Validation n=315,815
约束：不训练、不修改 checkpoint/冻结数据

---

## 0. 结论摘要

1. **SASRec / Dual-stream 无法进行完整 Validation 重新选优。**
   两个模型只保存了 best checkpoint，没有任何逐 epoch 权重；
   best 是按 **前 20,000 个 Validation targets** 的 HR@5 选出的。
   本轮只能对已保存 best 做完整 Validation/Test 重评，不能重选 epoch。
2. **UniEduRec Phase6 / Course Phase6.5 / Phase6.6 六个模型均使用完整 Validation 选优**，
   可以按完整 Validation 重评，不需要重训练。
3. **统一评估代码复现了历史结果**：
   SASRec / MF / 6.6 六个模型逐位或近似逐位一致；
   Dual / UniEduRec / Course 的 HR@5 差异在 3e-6 ~ 1.3e-5，来自 GPU/CPU 浮点与非确定性，不是评估协议变化。
4. **SASRec 仍是整体最强 baseline**：Test Filtered HR@5 **0.8565**；
   UniEduRec **0.7997**；Course Phase6.5 **0.8052**；Dual **0.7871**；MF v2 **0.6763**。

---

## 1. Checkpoint 审计

| Model | Checkpoint | 逐 Epoch 权重 | Validation 选择 | 可完整重选 |
|---|---|---|---|---|
| SASRec full | `phase5_full/sasrec_full_best.pt` | 否 | 前 20k，HR@5 | **否** |
| Dual-stream full | `phase5_full/dualstream_full_best.pt` | 否 | 前 20k，HR@5 | **否** |
| MF v2 | `phase5/mf_v2.pt` | 否 | final model | 否（无 epoch 选择） |
| UniEduRec Phase6 | `phase6_full/uniedurec_best.pt` | 否（best/last） | 完整 Validation | 已按完整 Validation |
| Course Phase6.5 | `phase6_5_course_enhanced/uniedurec_course_best.pt` | 否（best/last） | 完整 Validation | 已按完整 Validation |
| 6.6 Baseline/Course × 3 seeds | `seed_*/best.pt` | 否（best/last） | 完整 Validation | 已按完整 Validation |

**SASRec / Dual 的历史日志有逐 epoch Validation 指标，但没有逐 epoch 权重**；
因此不能把“用完整 Validation 重新选 epoch”伪装成已完成。未重新训练。

`checkpoint_audit.csv`、`validation_per_epoch.csv` 保留全部审计信息。

---

## 2. 统一 Test 结果（Natural–Filtered）

| Model | Selected epoch | Validation HR@5 | Test HR@5 | Test HR@10 | Test NDCG@5 | Test NDCG@10 | Test MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SASRec full** | 2 | 0.865649 | **0.856478** | 0.884493 | 0.798070 | 0.807190 | 0.785695 |
| **Dual-stream full** | 2 | 0.812963 | 0.787067 | 0.834224 | 0.689052 | 0.704424 | 0.667771 |
| **MF v2** | — | 0.730985 | 0.676257 | 0.716655 | 0.619771 | 0.632855 | 0.614686 |
| **UniEduRec Phase6** | 3 | 0.829292 | 0.799703 | 0.846723 | 0.706895 | 0.722221 | 0.687142 |
| **Course Phase6.5** | 2 | 0.831186 | 0.805154 | 0.850416 | 0.709855 | 0.724588 | 0.688765 |
| Baseline seed2026 | 3 | 0.825904 | 0.798171 | 0.847944 | 0.701173 | 0.717367 | 0.680425 |
| Course seed2026 | 3 | 0.828792 | 0.800342 | 0.845415 | 0.706868 | 0.721561 | 0.686431 |
| Baseline seed2027 | 3 | 0.809933 | 0.779064 | 0.836040 | 0.675046 | 0.693599 | 0.653516 |
| Course seed2027 | 2 | 0.829137 | 0.807881 | 0.854905 | 0.709381 | 0.724707 | 0.687396 |
| Baseline seed2028 | 2 | 0.823688 | 0.797439 | 0.849974 | 0.695077 | 0.712206 | 0.673034 |
| Course seed2028 | 2 | 0.823023 | 0.796349 | 0.847928 | 0.693857 | 0.710668 | 0.671618 |

### 分类型 HR@5

| Model | Video | Problem |
|---|---:|---:|
| SASRec full | **0.844518** | **0.858097** |
| Dual-stream full | 0.658057 | 0.804527 |
| MF v2 | 0.483210 | 0.702384 |
| UniEduRec Phase6 | 0.588295 | 0.828315 |
| Course Phase6.5 | 0.656957 | 0.825212 |

---

## 3. 与历史结果复现对比

| Model | 原 HR@5 | 统一 HR@5 | Δ HR@5 | 状态 |
|---|---:|---:|---:|---|
| SASRec full | 0.856478 | 0.856478 | 0 | match |
| Dual-stream full | 0.787064 | 0.787067 | +3.2e-6 | check（GPU 浮点） |
| MF v2 | 0.676257 | 0.676257 | 0 | match |
| UniEduRec Phase6 | 0.799690 | 0.799703 | +1.3e-5 | check（GPU 浮点） |
| Course Phase6.5 | 0.805167 | 0.805154 | -1.3e-5 | check（GPU 浮点） |
| 6.6 six models | — | — | 0 / <1e-9 | match |

差异只出现在历史 CPU 评估与当前 GPU 评估之间，量级 < 1.5e-5，属于浮点/非确定性差异；
**没有发现评估代码或冻结协议不一致**。

SASRec / Dual 的 `Validation HR@5` 表中是完整 Validation 的重评值；
它们当初的 checkpoint 选择值是前 20k 子集上的：
- SASRec 0.7998（20k）
- Dual 0.7161（20k）

不能把这两个值当成“完整 Validation 选优”。

---

## 4. 异常与限制

1. **SASRec/Dual 无逐 epoch 权重**：无法执行完整 Validation 重新选 epoch；
   因此最终汇总里仍标记其选择协议为 `first 20k validation`。
2. MF v2 无 epoch/Validation 选择；只评估最终 checkpoint。
3. 6.6 模型只保留 best/last，不保留逐 epoch；但 best 已由完整 Validation 选出，
   不需要重选。
4. GPU 非确定性导致部分指标末位差异；不宣称 bit-level 复现。
5. 未重新训练、未修改 checkpoint、未覆盖历史结果。

---

## 5. 文件

```
checkpoint_audit.csv
validation_per_epoch.csv
selected_checkpoints.csv
test_metrics_unified.csv
metric_reproduction_check.csv
unified_eval.json
eval_<model>.json
reassessment_manifest.json
```

日志：`.\logs\phase6_7_baseline_reassessment\reassessment.log`
