# UniEduRec V3 — Phase 8D 四模型特征归因报告

日期：2026-12-03
状态：completed
Seeds：[2026, 2027, 2028]
数据/评估：冻结 Phase 2/3；Natural–Filtered；1 positive + 99 negatives。

## 0. 结论摘要

- Side-only vs M0 HR@5: **10.47pp**，方向 3/3 seeds。
- Time-only vs M0 HR@5: **4.74pp**，方向 3/3 seeds。
- Full vs M0 HR@5: **13.60pp**，方向 3/3 seeds。
- 交互项（Full-S-T+M0）HR@5: **-1.61pp**。

初步判断：
- Side Information 独立收益：**有方向性证据**。
- Time-gap 独立收益：**有方向性证据**。
- M1a-Full 是否稳定优于 M0：**有方向性证据**。
- 三个 Seeds 不是显著性检验的充分样本；以下 paired t-test 仅探索性参考。

## 1. 四模型定义

| 模型 | Course/Exercise | Time-gap |
|---|---|---|
| M0 Baseline | 关 | 关 |
| M1a-S Side-only | 开 | 关 |
| M1a-T Time-only | 关 | 开 |
| M1a-Full | 开 | 开 |

## 2. 数据与训练配置

冻结 S0/Leave-Last-10/candidate pool/eligibility/popularity/1:99 Natural negatives；
训练 3 epochs，batch 128，AdamW，lr=1e-3，weight_decay=1e-6，BPR。
M0 使用 Phase6 原结构；M1a-S/T/Full 使用配置层真实结构开关，无 post-hoc masking。

## 3. 配对初始化验证

| Model | common keys | max abs diff | extra keys |
|---|---:|---:|---|
| M0 Baseline / 2026 | 63 | 0.0 | — |
| M0 Baseline / 2027 | 63 | 0.0 | — |
| M0 Baseline / 2028 | 63 | 0.0 | — |
| M1a-S Side-only / 2026 | 63 | 0.0 | course_emb.weight, course_proj.weight, exercise_emb.weight, exercise_proj.weight, problem_exercise_idx, video_course_idx |
| M1a-S Side-only / 2027 | 63 | 0.0 | course_emb.weight, course_proj.weight, exercise_emb.weight, exercise_proj.weight, problem_exercise_idx, video_course_idx |
| M1a-S Side-only / 2028 | 63 | 0.0 | course_emb.weight, course_proj.weight, exercise_emb.weight, exercise_proj.weight, problem_exercise_idx, video_course_idx |
| M1a-T Time-only / 2026 | 63 | 0.0 | age_emb.weight |
| M1a-T Time-only / 2027 | 63 | 0.0 | age_emb.weight |
| M1a-T Time-only / 2028 | 63 | 0.0 | age_emb.weight |
| M1a-Full / 2026 | 63 | 0.0 | age_emb.weight, course_emb.weight, course_proj.weight, exercise_emb.weight, exercise_proj.weight, problem_exercise_idx, video_course_idx |
| M1a-Full / 2027 | 63 | 0.0 | age_emb.weight, course_emb.weight, course_proj.weight, exercise_emb.weight, exercise_proj.weight, problem_exercise_idx, video_course_idx |
| M1a-Full / 2028 | 63 | 0.0 | age_emb.weight, course_emb.weight, course_proj.weight, exercise_emb.weight, exercise_proj.weight, problem_exercise_idx, video_course_idx |

## 4. 12 次训练完成情况

| Model | Seed | Best Epoch | Best Val HR@5 | Test HR@5 | Status |
|---|---:|---:|---:|---:|---|
| M0 Baseline | 2026 | 3 | 0.8259 | 0.7982 | completed |
| M0 Baseline | 2027 | 3 | 0.8099 | 0.7791 | completed |
| M0 Baseline | 2028 | 2 | 0.8237 | 0.7918 | completed |
| M1a-S Side-only | 2026 | 2 | 0.9226 | 0.8823 | completed |
| M1a-S Side-only | 2027 | 2 | 0.9277 | 0.8971 | completed |
| M1a-S Side-only | 2028 | 3 | 0.9276 | 0.9038 | completed |
| M1a-T Time-only | 2026 | 3 | 0.8471 | 0.8351 | completed |
| M1a-T Time-only | 2027 | 3 | 0.8496 | 0.8384 | completed |
| M1a-T Time-only | 2028 | 3 | 0.8513 | 0.8378 | completed |
| M1a-Full | 2026 | 1 | 0.9383 | 0.9251 | completed |
| M1a-Full | 2027 | 3 | 0.9364 | 0.9239 | completed |
| M1a-Full | 2028 | 2 | 0.9399 | 0.9279 | completed |

## 5. 各 Seed 详细 Test 指标

| Model | Seed | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR | Video HR@5 | Problem HR@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 Baseline | 2026 | 0.7982 | 0.8479 | 0.7012 | 0.7174 | 0.6804 | 0.6159 | 0.8228 |
| M0 Baseline | 2027 | 0.7791 | 0.8360 | 0.6750 | 0.6936 | 0.6535 | 0.5539 | 0.8095 |
| M0 Baseline | 2028 | 0.7918 | 0.8437 | 0.6942 | 0.7111 | 0.6737 | 0.5736 | 0.8214 |
| M1a-S Side-only | 2026 | 0.8823 | 0.9197 | 0.8159 | 0.8280 | 0.8021 | 0.7120 | 0.9053 |
| M1a-S Side-only | 2027 | 0.8971 | 0.9298 | 0.8417 | 0.8524 | 0.8305 | 0.7221 | 0.9207 |
| M1a-S Side-only | 2028 | 0.9038 | 0.9339 | 0.8496 | 0.8594 | 0.8384 | 0.7390 | 0.9261 |
| M1a-T Time-only | 2026 | 0.8351 | 0.8789 | 0.7352 | 0.7495 | 0.7115 | 0.8233 | 0.8367 |
| M1a-T Time-only | 2027 | 0.8384 | 0.8786 | 0.7433 | 0.7565 | 0.7207 | 0.8575 | 0.8359 |
| M1a-T Time-only | 2028 | 0.8378 | 0.8786 | 0.7451 | 0.7584 | 0.7234 | 0.8259 | 0.8394 |
| M1a-Full | 2026 | 0.9251 | 0.9513 | 0.8690 | 0.8775 | 0.8558 | 0.8794 | 0.9313 |
| M1a-Full | 2027 | 0.9239 | 0.9496 | 0.8692 | 0.8776 | 0.8566 | 0.8706 | 0.9312 |
| M1a-Full | 2028 | 0.9279 | 0.9536 | 0.8737 | 0.8821 | 0.8610 | 0.9087 | 0.9305 |

## 6. 三 Seed 均值 / 标准差

| Model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR | Video HR@5 | Problem HR@5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 Baseline | 0.7897 ± 0.0097 | 0.8426 ± 0.0060 | 0.6901 ± 0.0135 | 0.7074 ± 0.0123 | 0.6692 ± 0.0140 | 0.5812 | 0.8179 |
| M1a-S Side-only | 0.8944 ± 0.0110 | 0.9278 ± 0.0073 | 0.8357 ± 0.0176 | 0.8466 ± 0.0165 | 0.8237 ± 0.0191 | 0.7244 | 0.9174 |
| M1a-T Time-only | 0.8371 ± 0.0018 | 0.8787 ± 0.0002 | 0.7412 ± 0.0053 | 0.7548 ± 0.0047 | 0.7185 ± 0.0062 | 0.8355 | 0.8373 |
| M1a-Full | 0.9257 ± 0.0021 | 0.9515 ± 0.0020 | 0.8706 ± 0.0026 | 0.8791 ± 0.0026 | 0.8578 ± 0.0028 | 0.8862 | 0.9310 |

## 7. VV / VP / PV / PP

| Model | VV | VP | PV | PP |
|---|---:|---:|---:|---:|
| M0 Baseline | 0.5780 | 0.7068 | 0.5963 | 0.8193 |
| M1a-S Side-only | 0.7228 | 0.7534 | 0.7317 | 0.9194 |
| M1a-T Time-only | 0.8560 | 0.7458 | 0.7371 | 0.8384 |
| M1a-Full | 0.9036 | 0.7608 | 0.8028 | 0.9331 |

## 8. Side / Time 独立贡献与交互（配对）

| Contrast | Metric | Δ mean | Δ std | seeds positive | paired p (exploratory) |
|---|---|---:|---:|---:|---:|
| Side, no Time | HR@5 | 10.47 | 1.81 | 3/3 | 0.0098 |
| Side, no Time | HR@10 | 8.52 | 1.18 | 3/3 | 0.0064 |
| Side, no Time | NDCG@5 | 14.56 | 2.73 | 3/3 | 0.0115 |
| Side, no Time | NDCG@10 | 13.92 | 2.53 | 3/3 | 0.0108 |
| Side, no Time | MRR | 15.45 | 2.90 | 3/3 | 0.0116 |
| Side, with Time | HR@5 | 8.85 | 0.26 | 3/3 | 0.0003 |
| Side, with Time | HR@10 | 7.28 | 0.20 | 3/3 | 0.0003 |
| Side, with Time | NDCG@5 | 12.94 | 0.40 | 3/3 | 0.0003 |
| Side, with Time | NDCG@10 | 12.42 | 0.35 | 3/3 | 0.0003 |
| Side, with Time | MRR | 13.93 | 0.45 | 3/3 | 0.0003 |
| Time, no Side | HR@5 | 4.74 | 1.13 | 3/3 | 0.0184 |
| Time, no Side | HR@10 | 3.61 | 0.59 | 3/3 | 0.0087 |
| Time, no Side | NDCG@5 | 5.11 | 1.71 | 3/3 | 0.0355 |
| Time, no Side | NDCG@10 | 4.75 | 1.53 | 3/3 | 0.0331 |
| Time, no Side | MRR | 4.93 | 1.80 | 3/3 | 0.0418 |
| Time, with Side | HR@5 | 3.13 | 1.01 | 3/3 | 0.0329 |
| Time, with Side | HR@10 | 2.37 | 0.69 | 3/3 | 0.0270 |
| Time, with Side | NDCG@5 | 3.49 | 1.59 | 3/3 | 0.0625 |
| Time, with Side | NDCG@10 | 3.25 | 1.48 | 3/3 | 0.0629 |
| Time, with Side | MRR | 3.41 | 1.71 | 3/3 | 0.0741 |
| Full vs M0 | HR@5 | 13.60 | 0.90 | 3/3 | 0.0014 |
| Full vs M0 | HR@10 | 10.89 | 0.52 | 3/3 | 0.0007 |
| Full vs M0 | NDCG@5 | 18.05 | 1.32 | 3/3 | 0.0018 |
| Full vs M0 | NDCG@10 | 17.17 | 1.19 | 3/3 | 0.0016 |
| Full vs M0 | MRR | 18.86 | 1.39 | 3/3 | 0.0018 |

Interaction = Full − Side-only − Time-only + Baseline：
| Metric | Mean | Std | Seeds |
|---|---:|---:|---|
| HR@5 | -1.61 | 1.98 | 0.59, -3.25, -2.18 |
| HR@10 | -1.25 | 1.20 | 0.07, -2.28, -1.52 |
| NDCG@5 | -1.62 | 3.13 | 1.91, -4.08, -2.68 |
| NDCG@10 | -1.50 | 2.87 | 1.74, -3.76, -2.46 |
| MRR | -1.52 | 3.35 | 2.26, -4.11, -2.70 |

## 9. Popularity / Cold-start（Video）

以下为三 Seed 平均 HR@5；详细 per-run 见 logs。

### M0 Baseline

| Bucket | Popularity HR@5 | train_pos HR@5 |
|---|---:|---:|
| 0 | — | 0.1725 |
| 1 | 0.2116 | 0.3984 |
| 101-1000 | 0.8254 | — |
| 2-5 | 0.2942 | 0.5992 |
| 21-100 | 0.6469 | 0.9203 |
| 6-20 | 0.4691 | 0.8103 |
| >100 | — | 0.9579 |
| >1000 | 0.9491 | — |

Cold-start (train_pos=0): **0.1725**

### M1a-S Side-only

| Bucket | Popularity HR@5 | train_pos HR@5 |
|---|---:|---:|
| 0 | — | 0.3548 |
| 1 | 0.3825 | 0.6095 |
| 101-1000 | 0.9240 | — |
| 2-5 | 0.4663 | 0.7799 |
| 21-100 | 0.8002 | 0.9745 |
| 6-20 | 0.6469 | 0.9061 |
| >100 | — | 0.9849 |
| >1000 | 0.9835 | — |

Cold-start (train_pos=0): **0.3548**

### M1a-T Time-only

| Bucket | Popularity HR@5 | train_pos HR@5 |
|---|---:|---:|
| 0 | — | 0.5048 |
| 1 | 0.5704 | 0.8101 |
| 101-1000 | 0.9586 | — |
| 2-5 | 0.6621 | 0.9080 |
| 21-100 | 0.8908 | 0.9916 |
| 6-20 | 0.8027 | 0.9766 |
| >100 | — | 0.9974 |
| >1000 | 0.9977 | — |

Cold-start (train_pos=0): **0.5048**

### M1a-Full

| Bucket | Popularity HR@5 | train_pos HR@5 |
|---|---:|---:|
| 0 | — | 0.6706 |
| 1 | 0.6835 | 0.8578 |
| 101-1000 | 0.9781 | — |
| 2-5 | 0.7588 | 0.9333 |
| 21-100 | 0.9320 | 0.9950 |
| 6-20 | 0.8590 | 0.9806 |
| >100 | — | 0.9990 |
| >1000 | 0.9991 | — |

Cold-start (train_pos=0): **0.6706**

## 10. 参数量、耗时、显存、推理

| Model | Params | Train s (3 seeds) | Test s (3 seeds) | Test peak MiB |
|---|---:|---|---|---|
| M0 Baseline | 95075201 | 4603, 4555, 4554 | 107, 107, 107 | 1537, 1537, 1537 |
| M1a-S Side-only | 106649473 | 5102, 5102, 5102 | 146, 146, 145 | 1736, 1736, 1736 |
| M1a-T Time-only | 95075841 | 4672, 4673, 4674 | 143, 143, 143 | 1537, 1537, 1537 |
| M1a-Full | 106650113 | 5263, 5240, 5195 | 149, 147, 147 | 1736, 1736, 1736 |

## 11. 异常与限制

- Manifest status: **completed**；completed runs: 12/12。
- Frozen checksum unchanged: **True**。
- 初始全量调度在 M0 三个 seed 完成后因汇总字段 `train_seconds` 的 KeyError 停止；这是汇总代码错误，不是训练/数据/模型异常。M0 产物保留，使用 `--resume` 从 M1a-S 继续；M0 未重跑、未覆盖。最终 12/12 完成，无 OOM/NaN。
- 三个 Seeds 只能提供方向性证据；paired t-test 不作为强显著性结论。
- M0 与 M1a-S/T/Full 的新增参数不同，公共参数相同；新增参数不参与公共初始化 RNG。
- 所有模型使用同一训练 pairs、Validation、Test 和 Natural negatives。

## 12. 最终回答

### Side Information 是否具有稳定的独立收益？
在 Natural–Filtered **随机负样本**下：**有稳定方向性证据**。Side-only vs M0 HR@5 均值 **10.47pp**，3/3 seed 为正。
但 Phase 8C 的 Course-matched 诊断没有复现该优势；因此只能称为**随机负样本下的 side shortcut/分布优势**，不能称为一般化的资源语义收益。
### Time-gap 是否具有稳定的独立收益？
在 Natural–Filtered 随机负样本下：**有方向性证据**。Time-only vs M0 HR@5 均值 **4.74pp**，3/3 seed 为正。本阶段没有对应的 time-matched 负样本诊断，因此不能外推到匹配难度。
### Side 与 Time 是否存在互补作用？
Interaction HR@5 均值 **-1.61pp**；为负，表示联合效应小于单独效应之和，**没有互补证据，反而呈 sub-additive**。
### M1a-Full 是否真正优于 M0？
在 Natural–Filtered 随机负样本下：**有方向性证据**；Full vs M0 HR@5 均值 **13.60pp**，3/3 seed 为正。但 Side-only 已贡献约 10.47pp，Full 的增量主要是 side；不能把它当成行为序列建模的净收益。
### 当前主要收益来自行为序列建模还是资源侧信息？
**主要来自资源侧 Side Information。** Side-only 平均 +10.47pp，Time-only +4.74pp，Full +13.60pp；交互项为负，Side 是主导项。Phase 8C 进一步表明该 side 收益在 matched negatives 下不稳定。
### 是否有充分理由进入 M2？
**没有充分理由进入 M2。** 虽然 Natural 随机负样本下四模型给出方向性收益，但 Phase 8C 显示 side shortcut 是主要来源，且 Full 与 Side-only 的差距有限、交互项为负。应优先设计行为序列/负样本控制实验，而不是继续叠加 M2。

**Phase 8D 结束；不自动进入 M2/M1b/M3/M4。**
