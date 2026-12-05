# UniEduRec V3 — Phase 2 产物

状态：**完成**（2026-11-25）
输出目录：`data/processed/v3\phase2`
OpenSpec change：`v3-mooccubex-unified-ranking`（tasks 3.1–3.4、4.1–4.2 已完成）

---

## 1. 产物清单

| 文件 | 行数 | 大小 |
|---|---:|---:|
| `events_s0.parquet` | 14,483,891 | 135 MB |
| `targets.parquet` | 640,620 | 9.3 MB |
| `cohort.parquet` | 1,392,271 | 12 MB |
| `popularity_video.parquet` | 68,766 | 1.2 MB |
| `popularity_problem.parquet` | 1,349,042 | 8.0 MB |
| `eligibility_video.parquet` | 68,766 | 1.3 MB |
| `eligibility_problem.parquet` | 1,349,042 | 8.2 MB |
| `stats_phase2.json` | — | 3.2 KB |
| `manifest_phase2.json` | — | 1.1 KB |

---

## 2. Cohort 与切分

```
users processed            1,392,271
S0 users                       64,062
S0 events                  14,483,891
  train                    13,843,271
  valid                       320,310   (5 / user)
  test                        320,310   (5 / user)
max events / user              22,743
```

- S0 = `valid30 >= 5` 且 `problem rows >= 10`；
- Leave-Last-10：最后 5 条 test，倒数第 6–10 条 valid；
- 每个 target 的历史严格早于 target（由 `event_idx` 与 `split` 表达）；
- `cohort.parquet` 包含所有 1,392,271 个有事件的用户；`is_s0` 标记主 cohort。

## 3. Targets

```
valid targets                 320,310
test targets                  320,310
repeat valid                    1,043
repeat test                     1,920
main test (excl. repeats)     318,390
prev_type (valid+test):
  problem                     576,919
  video                        63,701
```

- `is_repeat_target=True` 的 target 保留在文件中，但主评估排除；
- 重复全部来自视频（做题 `(user, problem)` 无重复行）；
- `prev_type` 用于 VV/VP/PV/PP 切片。

## 4. 训练样本 popularity / eligibility（U7-B）

```
video items                   68,766
problem items              1,349,042
```

池大小：

| k | Video | Problem |
|---:|---:|---:|
| 1 | 68,766 | 1,349,042 |
| 3 | 36,898 | 1,157,887 |
| 5 | 26,107 | 1,057,565 |
| 10 | 15,303 | 897,049 |
| 20 | 8,756 | 706,515 |

- 统计仅使用所有用户的**训练样本**（`events[:-10]`）；
- 每个用户自己的 valid/test target 不参与统计；
- 与 all-time 口径（71,419 / 1,371,695）的差异来自只出现在 valid/test 的资源；
- `eligibility_*` 与 `popularity_*` 分开保存，flags 为 `eligible_k1/3/5/10/20`。

## 5. Test 正样本覆盖率（**重要**）

主评估（排除重复 target，318,390 条）：

| k | Video | Problem | Overall |
|---:|---:|---:|---:|
| 1 | **92.18%** | **99.11%** | **98.23%** |
| 3 | 81.48% | 97.47% | 95.44% |
| 5 | 74.38% | 95.51% | 92.83% |
| 10 | 62.92% | 91.14% | 87.55% |
| 20 | 51.15% | 84.50% | 80.27% |

**关键解释**：

- 全量审计中的 k=1 覆盖率 99.99% 使用的是 **all-time** 统计，包含了 test target 自身，偏乐观；
- 在 U7-B（训练样本）口径下，k=1 有 **5,630 / 318,390 = 1.77%** 的 main test target 是 **cold-start**：
  - 视频：3,162 / 40,446 = **7.82%** 的 main video target 不在训练样本池中；
  - 做题：2,468 / 277,944 = **0.89%** 的 main problem target 不在池中。
- 这些 target 的资源未进入 k=1 候选池，**无法被排序命中**。

## 6. 已确认的评估协议（2026-11-27）

- **Filtered（主）**：`positive_eligible=True` 且 `is_repeat_target=False`；
  同时报告 Overall / Video / Problem 覆盖率与 cold-start rate。
- **Full（补充）**：全部 **320,310** 条 test target；不满足 k=1 资格的 target 直接计为 miss。
- 两种协议使用**完全相同的模型分数与负采样文件**；Filtered 只改变评估分母。

**分母口径澄清**：

| 口径 | 数量 | 说明 |
|---|---:|---|
| Full | 320,310 | 全部 test targets（含重复、cold-start） |
| Non-repeat main | 318,390 | 排除 1,920 个重复 target |
| **严格 Filtered** | **312,760** | 非重复且 `positive_eligible=True` |
| Cold-start（main） | 5,630 | 非重复但资源不在 k=1 池中 |

> 318,390 是"排除重复后的 main test"，其中仍有 5,630 个 cold-start。
> 若用 318,390 作分母并把 cold-start 计为 miss，这实际上是"Full 的非重复子集"，不是严格 Filtered。
> Phase 3 的样本文件同时保存 `positive_eligible` 与 `is_repeat_target`，两种口径都可直接计算。

## 7. 校验

`scripts/validate_phase2.py` → **PASS**：

```
[OK] s0_users: 64062
[OK] valid targets: 320310
[OK] test targets: 320310
[OK] cohort rows: 1392271
[OK] events_s0 rows: 14483891
[OK] targets rows: 640620
[OK] split total: 14483891
[OK] popularity/eligibility rows: 68766 / 1349042
[OK] cohort s0 count: 64062
RESULT: PASS
```

## 8. 复现

```bash
python -m src.data_mooccubex.phase2 \
  --root "data/processed/v3"

python scripts/validate_phase2.py \
  --root "data/processed/v3"
```

运行耗时约 **285 秒**（单核，读取 1.33 亿条做题事件 + 163 万条视频事件）。

## 9. 下一步

Phase 3：候选池 + 负采样（tasks 4.3–4.5）。

需要先确认：

1. cold-start target 采用 **Filtered** 还是 **Full** 评估；
2. 主实验 k=1 是否保持（视频 cold-start 7.82% 是 k=1 的固有限制）。
