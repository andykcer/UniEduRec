# UniEduRec V3 — Phase 6.2 Video 长尾与类内区分度诊断

日期：2026-11-29
Checkpoint：`phase6_full/uniedurec_best.pt`（未覆盖）
数据：Phase 3 冻结 `samples_natural_test.parquet`，Filtered Video targets = **37,284**
Popularity：Phase 3 冻结的**训练集** `popularity_video.parquet`（非 Test 重算）
输出：`data/processed/v3\phase6_video_longtail_diagnostics\`

本轮**不训练、不修改模型结构、不修改候选池/负采样/冻结数据**。使用全部 37,284 个
Video target，无抽样。

---

## 0. 结论摘要

1. **长尾问题主要与 popularity 稀疏相关，但不是唯一因素。**
   Video target popularity=1 的 HR@5 仅 **0.1979**，>1000 为 **0.9789**；
   分数与 log(1+popularity) 的 Pearson **0.302**、Spearman **0.242**。
2. **存在明显的 popularity 依赖/长尾偏置，但不是纯 popularity baseline。**
   UniEduRec Video HR@5 **0.5883** 远高于 popularity baseline **0.1443**；
   但分桶 AUC 从 0.425（pop=1）单调升到 0.992（>1000）。
3. **Video 历史稀疏与长尾存在交互。**
   pop=1 且 Video history 1-5：HR@5 **0.138**；Video history 21-50：**0.379**；
   但即使 history 21-50，pop=1 仍远低于 pop>100 的 0.935。
4. **困难负例主要是冷门/中低 popularity Video，分布很广，不集中在少数热门资源。**
   困难 Video 负例 43,479 个（占 Video 负例 **24.29%**），其中 pop 2-5 最多（13,946），
   其次 6-20（11,150）和 1（9,576）；>1000 只有 245。unique items 29,329，
   top10 占 0.16%，top100 占 1.27%。
5. **同课程/历史课程负例更难，但在 Natural 负例中极少。**
   同课程 Video 负例仅 163 个（0.09%），超过率 43.56% vs 跨课程 24.27%；
   history 课程内负例 237 个，超过率 45.15%。它们不是当前总体困难的主因。
6. **语义/概念分析受限**：Video→Course 映射覆盖率 93.46%（目标）/ 89.33%（负例），
   但 concept-video 映射在现有提取数据中不可用，title 非空率仅 7.27%，
   没有可靠文本表示；本轮不臆造语义相似度。

---

## 1. Popularity 依赖性

### 1.1 Video 正例 / 负例 popularity 分布

只统计 Video target 的 positive 与其 Video negatives（Natural，Filtered）。

| bucket | Video positive n | share | Video negative n | share |
|---|---:|---:|---:|---:|
| 1 | 2,395 | 6.42% | 55,835 | 31.19% |
| 2-5 | 5,936 | 15.92% | 63,700 | 35.58% |
| 6-20 | 8,638 | 23.17% | 37,626 | 21.02% |
| 21-100 | 9,480 | 25.43% | 17,657 | 9.86% |
| 101-1000 | 8,517 | 22.84% | 3,899 | 2.18% |
| >1000 | 2,318 | 6.22% | 304 | 0.17% |

- Positive mean / median popularity：**220.36 / 26**
- Video negative mean / median：**16.18 / 3**
- 正例整体更偏热门；Natural Video 负例明显偏冷门。

### 1.2 分桶指标

| bucket | n | HR@5 | NDCG@5 | MRR | mean rank | per-target AUC | any Video neg > pos | margin(max) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,395 | **0.1979** | 0.1148 | 0.1273 | 35.62 | **0.4251** | 87.01% | **-4.12** |
| 2-5 | 5,936 | 0.2808 | 0.1785 | 0.1869 | 28.25 | 0.5327 | 76.82% | -2.91 |
| 6-20 | 8,638 | 0.4745 | 0.3235 | 0.3105 | 17.54 | 0.6953 | 59.46% | -0.92 |
| 21-100 | 9,480 | 0.6574 | 0.4859 | 0.4575 | 9.53 | 0.8263 | 40.56% | +1.23 |
| 101-1000 | 8,517 | 0.8447 | 0.7109 | 0.6809 | 4.42 | 0.9292 | 19.31% | +4.51 |
| >1000 | 2,318 | **0.9789** | 0.9169 | 0.8980 | 1.54 | **0.9924** | 3.32% | **+9.32** |

整体 Video：HR@5 0.5883，NDCG@5 0.4537，MRR 0.4376，mean rank 14.38。

### 1.3 分数与 popularity 的相关性

| 统计 | Pearson | Spearman | n |
|---|---:|---:|---:|
| score vs log(1+popularity)，Video positive + Video negative | **0.3023** | **0.2417** | 216,305 |
| 仅 Video positive | **0.4353** | — | 37,284 |

解释：模型不是纯 popularity，但分数对 popularity 有稳定的正向依赖；
冷门 Video 的绝对分数偏低，且类内 AUC 也明显更差。

### 1.4 与 popularity baseline 对比（Video，Natural Filtered）

| model | HR@5 | NDCG@5 | MRR |
|---|---:|---:|---:|
| popularity baseline | 0.1443 | 0.0948 | 0.1101 |
| **UniEduRec** | **0.5883** | **0.4537** | **0.4376** |

UniEduRec 明显优于 popularity baseline；但 popularity 分桶的单调梯度说明它仍
带有强 popularity/长尾偏置。

---

## 2. Video 类内排序能力

### 2.1 同类 AUC 与超过数

上表已包含 per-target AUC；关键：

- pop=1：AUC **0.4251**，平均 2.73 个 Video negative 高于正例，87.01% 的 target
  至少有一个 Video negative 高于正例；
- pop=2-5：AUC 0.5327，76.82%；
- pop=6-20：AUC 0.6953，59.46%；
- pop=21-100：AUC 0.8263，40.56%；
- pop=101-1000：AUC 0.9292，19.31%；
- pop>1000：AUC 0.9924，3.32%。

Score margin（positive - max Video negative）：

```
pop=1       -4.12
pop=2-5     -2.91
pop=6-20    -0.92
pop=21-100  +1.23
pop=101-1000 +4.51
pop>1000    +9.32
```

冷门 target 的 margin 为负：最好的 Video negative 通常已经高于正例。

### 2.2 困难 vs 容易 target 的特征

| group | n | mean popularity | median popularity | mean history Video | mean history total | mean Video ratio | mean Video neg count | per-target AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hard（rank>5） | 15,349 | **41.40** | **8** | 9.68 | 140.54 | 0.1377 | 4.91 | **0.5106** |
| easy（rank<=5） | 21,935 | **345.59** | **66** | 13.33 | 116.04 | 0.2062 | 4.72 | **0.9301** |

困难 target 更冷门、Video history 更短、Video 占比更低、总历史更长
（Problem 占比更高）。

---

## 3. 用户历史 × 目标 popularity

### 3.1 Video history count × target popularity

单元格为 `HR@5 / NDCG@5 (n)`；n<100 的格子只作描述，不作强结论。

| history Video | pop 1 | pop 2-5 | pop 6-20 | pop 21-100 | pop >100 |
|---|---|---|---|---|---|
| 0 | 0.114 / 0.070 (n=44) | 0.238 / 0.158 (n=101) | 0.395 / 0.269 (n=177) | 0.551 / 0.378 (n=158) | 0.790 / 0.662 (n=167) |
| 1-5 | 0.138 / 0.080 (n=886) | 0.238 / 0.151 (n=2262) | 0.431 / 0.291 (n=3434) | 0.603 / 0.434 (n=3378) | 0.852 / 0.730 (n=3854) |
| 6-20 | 0.196 / 0.116 (n=1157) | 0.284 / 0.181 (n=2825) | 0.477 / 0.324 (n=3974) | 0.660 / 0.493 (n=4349) | 0.866 / 0.739 (n=4751) |
| 21-50 | 0.379 / 0.210 (n=248) | 0.407 / 0.260 (n=648) | 0.612 / 0.429 (n=900) | 0.779 / 0.589 (n=1274) | 0.935 / 0.842 (n=1760) |
| >50 | 0.433 / 0.243 (n=60) | 0.370 / 0.224 (n=100) | 0.667 / 0.475 (n=153) | 0.766 / 0.580 (n=321) | 0.944 / 0.867 (n=303) |

观察：

- 每个 popularity 桶内，Video history 增加都改善 HR；
- 但 pop=1 即使 history 21-50 也只有 0.379，远低于 pop>100 的 0.935；
- **历史稀疏与长尾是叠加的，不是互相替代**。

### 3.2 Video ratio × target popularity

| Video ratio | pop 1 | pop 2-5 | pop 6-20 | pop 21-100 | pop >100 |
|---|---|---|---|---|---|
| 0 | 0.114 / 0.070 (n=44) | 0.238 / 0.158 (n=101) | 0.395 / 0.269 (n=177) | 0.551 / 0.378 (n=158) | 0.790 / 0.662 (n=167) |
| 0-0.05 | 0.109 / 0.059 (n=589) | 0.165 / 0.098 (n=1350) | 0.288 / 0.187 (n=2076) | 0.486 / 0.336 (n=2401) | 0.751 / 0.596 (n=2674) |
| 0.05-0.10 | 0.153 / 0.087 (n=404) | 0.251 / 0.159 (n=1077) | 0.436 / 0.289 (n=1641) | 0.592 / 0.425 (n=1803) | 0.847 / 0.717 (n=2039) |
| 0.10-0.25 | 0.204 / 0.117 (n=722) | 0.324 / 0.210 (n=1922) | 0.539 / 0.374 (n=2779) | 0.713 / 0.527 (n=2882) | 0.920 / 0.802 (n=2771) |
| 0.25-0.50 | 0.255 / 0.160 (n=501) | 0.336 / 0.219 (n=1152) | 0.606 / 0.427 (n=1554) | 0.813 / 0.642 (n=1695) | 0.948 / 0.863 (n=2234) |
| >0.50 | 0.504 / 0.277 (n=135) | 0.419 / 0.254 (n=334) | 0.672 / 0.443 (n=411) | 0.880 / 0.678 (n=541) | 0.979 / 0.907 (n=950) |

Video ratio 与 popularity 有独立贡献：在相同 popularity 桶内，Video 占比越高，
HR 越高；冷门仍然最差。

---

## 4. 课程与语义关系

### 4.1 映射覆盖率

| 映射 | 覆盖率 |
|---|---:|
| Video target → course | **93.46%** |
| Video negative → course | **89.33%** |
| catalog video title 非空 | 7.27% |
| catalog video 有字幕 | 46.98% |
| Video → Concept | **不可用**（现有提取数据无可靠 concept-video 映射） |
| 文本 embedding | 不可用 |

没有为完成分析而臆造映射或语义相似度。

### 4.2 同课程负例

| 项 | 数量 | 超过正例 | 超过率 |
|---|---:|---:|---:|
| 同课程 Video negatives | 163 | 71 | **43.56%** |
| 跨课程 Video negatives | 178,858 | 43,408 | 24.27% |
| 用户历史课程内的 Video negatives | 237 | 107 | **45.15%** |

- 同课程/历史课程负例确实**更难**（43.6%/45.1% vs 24.3%）；
- 但它们在 Natural Video 负例中极少（同课程 0.09%，历史课程 0.13%），
  只影响 70 个 target（0.19%），**不能解释总体 Video 差距**；
- 由于 Natural 负例中同课程比例很低，当前结论不能外推到“同课程难负例更多”的训练/评估设计。

---

## 5. 困难负例

### 5.1 规模与 popularity

- 困难 Video 负例（score > positive）：**43,479**
- 占全部 Video 负例：**24.29%**
- 各 popularity 桶：

| bucket | difficult n |
|---|---:|
| 1 | 9,576 |
| 2-5 | 13,946 |
| 6-20 | 11,150 |
| 21-100 | 6,554 |
| 101-1000 | 2,008 |
| >1000 | 245 |

困难负例主要是 **冷门/中低 popularity**，不是热门资源；>1000 只有 245。

### 5.2 课程/历史关系与集中度

```
same course: 71 / 43,479 = 0.16%
in user history course: 107 / 43,479 = 0.25%
unique difficult items: 29,329
top10 share: 0.16%
top100 share: 1.27%
```

- 困难负例非常分散，**不集中在少数热门资源**；
- 同课程/历史课程不是主要来源；
- 大多数困难负例是跨课程、低/中 popularity 的 Video。

### 5.3 典型 top 困难负例

top items 的 popularity 混合，例如：

```
pop 36, 63, 20, 133, 71, 18, 434, 2433, 49, 995, ...
```

不是“只有头部热门”；冷门/中长尾同样频繁成为困难负例。

---

## 6. 最终回答

### 6.1 Video 长尾问题是否主要由 popularity 稀疏造成？

**主要是，但不是唯一因素。**

- popularity=1 的 HR@5 0.1979，>1000 为 0.9789；
- 分桶 AUC 0.425 → 0.992；
- 正例 popularity 中位数 26，Video 负例中位数 3；冷门正例很难；
- 但 history Video、Video ratio、总历史长度也独立影响；
- 因此是“popularity 稀疏 + 用户 Video 历史不足 + 长历史中 Problem 占比高”的叠加。

### 6.2 是否存在明显的 popularity 依赖？

**存在明显依赖/长尾偏置，但不是纯 popularity baseline。**

- score 与 log(1+popularity) Pearson 0.302、Spearman 0.242；
- 仅正例 score 与 popularity 的 Pearson 0.435；
- 但 UniEduRec Video HR@5 0.5883 远高于 popularity baseline 0.1443。

### 6.3 Video 历史稀疏与长尾资源是否交互？

**是，明显叠加。**

- pop=1 + history 1-5：HR 0.138；
- pop=1 + history 21-50：HR 0.379；
- pop>100 + history 1-5：HR 0.852；
- pop>100 + history 21-50：HR 0.935。

Video 历史增加能改善，但不能把冷门 target 拉到热门水平。

### 6.4 困难负例主要是什么类型？

**主要是冷门/中低 popularity、跨课程、分散的 Video。**

- 24.29% 的 Video 负例是困难负例；
- 最大来源是 pop 2-5 / 6-20 / 1；
- 同课程负例更难（43.6% vs 24.3%），但只占 0.09%；
- 不集中于少数热门资源（top100 仅 1.27%）。

### 6.5 当前最值得尝试的模型改进方向？

**数据支持优先做 Video 长尾表示与 Video 历史利用，而不是继续 max_len 或通用结构消融。**

- 冷门 Video 的类内 AUC 只有 0.425，且 87% 的 pop=1 target 至少被一个
  Video negative 超过；
- Video history 长度/占比是独立保护因素；
- 课程映射覆盖率高，但同课程负例在自然评估中极稀少，课程感知改造的收益尚不能由
  当前证据保证；
- 文本/概念不可用，不能把语义表示作为第一优先。

这仍然是**研究方向假设**，不是已验证的模型改造结论。

### 6.6 哪些结论有数据支持，哪些仍是假设？

**有数据支持**：

- popularity 分桶单调性能梯度与分数相关性；
- 冷门 target 的 AUC/margin/超过率显著差；
- 低 Video history + 冷门 target 最差；
- 困难负例以冷门/中低 popularity 为主且分散；
- 同课程负例更难但极少；
- concept/text 映射不可用。

**仍是假设**：

- “长尾表示改进会提升 Video HR”；
- “popularity debias 能改善排序”；
- “课程感知表示/负例能提升”；
- “Video history 建模改进能解决冷门”；
- 这些都需要后续受控实验，不能由本诊断直接推出。

---

## 7. 产物

```
data/processed/v3\phase6_video_longtail_diagnostics\
  video_longtail_diagnostics.json
  video_target_natural_test.parquet
```

日志：

```
.\logs\phase6_video_longtail_diagnostics\diagnostics.log
```

临时目录：

```
.\tmp\phase6_video_longtail_diagnostics
```

- 未覆盖 `phase6_full/uniedurec_best.pt`；
- 未修改 Phase 3 候选池/负例/popularity；
- 未训练模型；
- 所有产物、日志、临时文件在 E 盘。
