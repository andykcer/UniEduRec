# UniEduRec V3 — Phase 6.4 Course-level Shared Representation 审计

日期：2026-11-30
数据：Phase 3 冻结候选池 / Phase 4 训练 pairs / Phase 3 popularity / `catalog_video`
本轮：**只审计与设计，不训练、不修改模型、不修改冻结数据**

输出：`data/processed/v3\phase6_course_representation_audit\`

---

## 0. 结论摘要

1. **候选 Video 的 Course 覆盖率为 89.44%**（61,506 / 68,766）；
   长尾覆盖并不更差：pop=1 覆盖率 92.05%，2-5 为 90.64%。
2. **Course-level 信号能覆盖大量 Video-level cold-start：**
   - 无正例训练 Video：42,007；
   - 其中有 Course 映射：36,691；
   - 其中 Course 有正例训练信号：**30,301（占全部 cold 的 72.13%，占 cold-mapped 的 82.58%）**。
3. **但覆盖不是全覆盖：**
   - 6,390 个 cold Video 所在 Course 也没有正例信号；
   - 5,316 个 cold Video 没有 Course 映射；
   - 合计 **11,706 / 42,007 = 27.87%** 的 cold Video 无法从 Course 信号获益。
4. **Course 信号强度差异大：**
   - 694 / 2,329 个 Course 无正例信号（29.80%）；
   - 2,008 个 cold Video 所在 Course 只有 1 次正例、6,531 个在 2-5 次；
   - 冷门 Video 的 Course 正例数中位数 9、P75 31，部分 Course 信号充足。
5. **Course 与 Video popularity 强相关：**
   - Video-level vs Course-level log1p Pearson 0.608，Spearman 0.556；
   - Course-level 聚合后 Pearson 0.811 / Spearman 0.898；
   - 长尾 Video 常属于信号更多的 Course：Video pop=1 所属 Course 正例中位数 31，
     Video pop=2-5 为 94。
6. **建议进入 Phase 6.5 最小消融，但必须带 fallback 和风险监控。**
   最简改动为 `e_v = e_v_ID + α e_c`，保留 Video ID embedding，Problem 不变；
   无映射 / 单 Video Course 用零向量 fallback。
7. **单 Video Course 没有共享信息；150 个 singleton Course 不应作为主要收益来源。**
   它们只是多一个 ID-like 向量，建议主实验排除或作为敏感性分析。

---

## 1. 任务 A：Course 映射覆盖

### 1.1 映射来源与语义

来源：`catalog_video.parquet`（Phase 1 catalog），字段：

```
video_id  V_xxx
ccid      content/segment cluster id
course_id C_xxx
```

关键事实：

```
catalog_video rows       2,801,289
unique video_id          2,801,289（无重复）
unique ccid              230,264
ccid duplicate rows      2,571,025（同一 ccid 下有多个 video_id）
null/empty course rows   303,289（10.83%）
video_id → multiple course  0
ccid → multiple course      1（该 ccid 为 null，非候选）
candidate ccid multi-course 0
```

- `video_id` 是唯一的，且只对应一个 Course；
- `ccid` 是候选池使用的 ID，一个 ccid 可对应多个 video_id，但**候选池中没有
  一个 ccid 对应多个 Course**；
- 因此候选 Video → Course 可以按 ccid 做一对一映射，**不需要随意取第一个 Course**；
- 那个全局“ccid 多 Course”的记录是 `ccid=null` 的 catalog 行，不是有效候选。

### 1.2 候选池覆盖

| 项 | 数量 |
|---|---:|
| 候选 Video（ccid） | 68,766 |
| 有 Course 映射 | 61,506 |
| 无 Course 映射 | 7,260 |
| 覆盖率 | **89.44%** |
| Course 数 | 2,329 |
| 无 catalog_course 记录的 Course | 0 |

Course → 候选 Video 数量：

| 指标 | 值 |
|---|---:|
| mean | 26.41 |
| median | 17 |
| P90 | 62 |
| P95 | 84 |
| P99 | 124.72 |
| max | 503 |
| 只有 1 个 Video 的 Course | **150** |
| >100 个 Video 的 Course | 60 |

### 1.3 按 popularity 的覆盖率

| bucket | candidate Video | mapped | coverage |
|---|---:|---:|---:|
| 1 | 21,455 | 19,750 | **92.05%** |
| 2-5 | 24,402 | 22,118 | **90.64%** |
| 6-20 | 14,518 | 12,456 | 85.80% |
| 21-100 | 6,780 | 5,723 | 84.41% |
| 101-1000 | 1,496 | 1,344 | 89.84% |
| >1000 | 115 | 115 | 100% |

长尾（pop=1/2-5）覆盖率不低于整体，Course 映射不是长尾瓶颈。

---

## 2. 任务 B：Course-level 训练信号

### 2.1 四类 Video（候选池）

| 类别 | Video 数 | 占候选池 |
|---|---:|---:|
| Video 有正例 & Course 有信号 | 24,815 | 36.09% |
| **Video 无正例 & Course 有信号** | **30,301** | **44.07%** |
| Video 有正例 & Course 无信号 | 0 | 0% |
| Video 无正例 & Course 无信号 | 6,390 | 9.29% |
| 无 Course 映射 | 7,260 | 10.56% |

- **Core cold-start coverage**：42,007 个无正例 Video 中，
  30,301 个（72.13%）属于有正例信号的 Course；
- 若只看有 Course 映射的 cold Video：30,301 / 36,691 = **82.58%**；
- 6,390 个 cold Video 的 Course 自身无信号；
- 5,316 个 cold Video 无映射。

### 2.2 Course 训练信号分桶

按 Course 内候选 Video 的正例总数分桶：

| course positive bucket | courses | videos | sum course users |
|---|---:|---:|---:|
| 0 | 694 | 6,390 | 0 |
| 1 | 174 | 2,182 | 174 |
| 2-5 | 448 | 7,905 | 732 |
| 6-20 | 525 | 14,705 | 1,849 |
| 21-100 | 353 | 19,060 | 4,221 |
| >100 | 135 | 11,264 | 14,375 |

（用户数为各 Course 用户数的求和，不是全局去重。）

- 694 个 Course 完全没有正例信号，覆盖 6,390 个 Video；
- 2,008 个 cold Video 所在 Course 只有 1 次正例，6,531 个在 2-5 次；
- 30,301 个 cold Video 有 Course 信号，但其中相当一部分 Course 信号很弱。

### 2.3 Cold Video 所属 Course 的信号强度

| 项 | 值 |
|---|---:|
| cold Video（pos=0） | 42,007 |
| cold Video 有 Course 映射 | 36,691 |
| cold Video Course 有信号 | **30,301** |
| 占全部 cold | **72.13%** |
| 占 cold-mapped | **82.58%** |
| cold Video Course 正例数 P50 / P75 / P90 / P99 | **9 / 31 / 75 / 291** |
| cold Video Course 用户数 P50 / P90 | 4 / 19 |
| cold Video Course 大小 P50 / P90 | 40 / 97 |

- 冷门 Video 的 Course 并非“同样冷”：中位 Course 正例 9，P75 31；
- 但 `Course 正例=1` 的 cold Video 有 2,008 个，不能期待很强共享信号。

### 2.4 测试 target 的四类覆盖

| 类别 | 测试 target n | HR@5 | NDCG@5 | per-target AUC |
|---|---:|---:|---:|---:|
| Video 有正例 & Course 有信号 | 27,355 | 0.7123 | 0.5576 | 0.8549 |
| **Video 无正例 & Course 有信号** | **7,150** | **0.1330** | 0.0713 | **0.3999** |
| Video 无正例 & Course 无信号 | 342 | 0.0936 | 0.0571 | 0.3725 |
| 无 Course 映射 | 2,437 | 0.6024 | 0.4653 | 0.7632 |

- Test cold target 中 7,150 / 8,093 = **88.35%** 有 Course 信号；
- 当前模型没有使用 Course，因此他们的 HR@5 仍只有 0.1330；
- 这正是 Course embedding 的潜在作用点，但**当前差距极大**，不能假设简单相加一定解决。

---

## 3. 任务 C：Course 与 Video popularity 关系

### 3.1 Course popularity 分布

| 指标 | Course positive count | Course user count |
|---|---:|---:|
| mean | 40.42 | 9.17 |
| median | **4** | **2** |
| P75 | 16 | 5 |
| P90 | 58.20 | 14 |
| P95 | 115 | 27 |
| P99 | 529.72 | 121.24 |
| max | 11,118 | 1,742 |

Course 训练信号高度偏斜：中位只有 4 次正例、2 个用户。

### 3.2 Video / Course popularity 相关性

| 统计 | Pearson | Spearman |
|---|---:|---:|
| Video positive count vs Course positive count（逐 Video） | **0.6081** | **0.5561** |
| Course 内平均 Video positive count vs Course positive count（逐 Course） | **0.8112** | **0.8979** |

- Course 与 Video popularity 强相关；热门 Course 往往包含更热门 Video。
- 这既是机会（共享信号）也是风险（热门 Course 进一步占优）。

### 3.3 同 Course 内 Video popularity

对至少 2 个候选 Video 的 2,179 个 Course：

| 指标 | 值 |
|---|---:|
| within-Course min P50 | 0 |
| within-Course max P50 | 1 |
| within-Course max P90 | 5 |
| within-Course std P50 | 0.45 |
| 同时含 low(≤5) 与 high(>100) 的 Course | **4 / 2,179 = 0.18%** |

- 同一个 Course 内 Video popularity 比较同质；
- 很少出现“同一 Course 内既有极冷门又有极热门 Video”；
- Course embedding 更可能提供**课程级共享信号**，而不是解决课程内部 popularity 差异。

### 3.4 长尾 Video 所属 Course 的 popularity

| Video 自身 | Course 正例数 P50 | P75 | P90 | P99 |
|---|---:|---:|---:|---:|
| Video train pos = 0 | **9** | 31 | 75 | 291 |
| Video train pos = 1 | **31** | 71 | 146 | 748 |
| Video train pos = 2-5 | **94** | 209 | 494 | 2,702 |

- 长尾 Video 往往属于比自身信号强得多的 Course；
- 这是 Course embedding 能提供共享信号的最直接证据；
- 但 Video pop=1 的 Course 也有 P10=5，说明仍有一批弱信号 Course。

### 3.5 交叉覆盖

Course bucket × Video positive count 的计数（节选）：

```
Course >100: Video pos 0 = 2,480; 1 = 2,385; 2-5 = 4,083; 6-20 = 1,809
Course 21-100: Video pos 0 = 9,440; 1 = 6,028; 2-5 = 3,375
Course 6-20: Video pos 0 = 9,842; 1 = 4,061; 2-5 = 799
Course 2-5: Video pos 0 = 6,531; 1 = 1,281
Course 1: Video pos 0 = 2,008; 1 = 174
Course 0: Video pos 0 = 6,390
```

大量 cold Video 位于 Course 21-100 / 6-20，而非只在 Course=0。

---

## 4. 任务 D：潜在风险

1. **同课程过度平滑**
   - Course 内 Video popularity 同质，mixed low/high 仅 0.18%；
   - 但 Course 内仍有多个 Video，over-smoothing 风险存在，尤其 60 个 >100 Video 的 Course（max 503）。
   - 必须保留 Video ID embedding，Course 只作补充。

2. **Course 自身无信号**
   - 694 个 Course（29.80%）正例=0，覆盖 6,390 个 Video；
   - 这些 Course embedding 不会得到有效训练信号；
   - 需要 fallback（零向量），避免随机扰动。

3. **无映射 Video**
   - 7,260 个候选 Video 无 Course；
   - 其中 cold 5,316；
   - 必须保持原始 ID embedding；不能强行分配 Course。

4. **单 Video Course**
   - 150 个 singleton Course；
   - Course embedding 只是额外的 ID-like 向量，不提供共享信息；
   - 建议主实验排除 singleton 或使用零向量；作为敏感性分析。

5. **热门 Course 放大**
   - Course/Video popularity 相关高；
   - Course embedding 可能让热门 Course 下的 Video 更占优，
     对冷门 Course 不利；
   - 需要分 Course popularity 桶报告指标，不能只看总体。

6. **弱信号 Course**
   - 2,008 个 cold Video 的 Course 只有 1 次正例，6,531 个只有 2-5 次；
   - 共享信号弱，可能出现“有映射但没帮助”。
   - 需要在 train positive count=0/1 分组上单独评估。

---

## 5. 任务 E：最小消融实验设计

### 5.1 设计

Baseline：

```
e_v = e_v_ID
```

Course-enhanced：

```
e_v = e_v_ID + α * e_c(v)
```

约束：

- 不替换 `e_v_ID`；
- Problem embedding / 结构不变；
- 只做加法，不引入 attention；
- Course embedding 只由训练 BPR 更新，不使用 Validation/Test；
- 不改 BPR、负采样、候选池、评估负例；
- 无 Course 映射或 singleton Course：`e_c = 0`，退回 ID embedding；
- Course 正例=0 的 Course：零初始化且无梯度，等价 fallback。

### 5.2 初始化与梯度

建议最小方案：

```
course_emb: (n_courses, d) 零初始化
alpha: 固定 0.1（主实验）
```

- 零初始化 + 固定 α：初始模型与 baseline 完全一致；
- Course embedding 通过 BPR 梯度更新；
- 如果 α 可学习，建议初始化 0.1；但固定 α 更容易归因；
- 不应使用 Course 的 Validation/Test 交互更新 embedding；
- 建议对 α 做 0.05 / 0.1 / 0.2 的敏感性（不作为 Test 调参）。

参数规模：2,329 × 64 ≈ 149k，远小于 Video embedding。

### 5.3 单 Video Course 判断

**不提供共享信息。**

- 150 个 singleton Course；Course 只是第二个 ID-like 向量；
- 没有跨 Video 共享，不能解决 cold-start；
- 建议主实验排除 singleton（fallback ID），或单独报告其影响。
- 同理，Course 正例=0 的 694 个 Course 也不应期待共享信号。

### 5.4 评估

必须对比：

- 原始 UniEduRec；
- UniEduRec + Course embedding。

指标：

- Video 整体 HR@5/10、NDCG@5/10、MRR；
- Video popularity 桶 HR@5/NDCG@5/per-target AUC（重点 1、2-5）；
- train positive count 0/1/2-5/6-20/21-100/>100；
- Problem HR@5；
- Overall HR@5/NDCG@5；
- 额外：matched AUC（同 popularity 桶）、Course popularity 桶分层。

Checkpoint selection：完整 Filtered Validation，和 Phase 6 full 相同；
同一数据、负例、候选、seed。

---

## 6. 最终回答

### 1. Course embedding 能覆盖多少原本没有正例训练信号的 Video？

- 无正例 Video：42,007；
- 其中 Course 有信号：**30,301（72.13%）**；
- 其中 Course 无信号：6,390；
- 无 Course 映射：5,316；
- 合计 **11,706（27.87%）** 无法从 Course 获得共享信号。

### 2. 这些 Video 所属 Course 是否有足够训练信号？

**部分足够，但不均匀。**

- cold Video 的 Course 正例 P50=9、P75=31、P90=75；
- 2,008 个 cold Video 的 Course 只有 1 次正例，6,531 个只有 2-5 次；
- 694 个 Course 完全没有信号；
- 因此“有 Course 信号”不等于“信号充足”。

### 3. Course-level 表示是否值得作为 Video ID embedding 的补充？

**值得做最小消融，但不应期待它单独解决长尾。**

支持点：

- 72.1% cold Video 有 Course 信号；
- 长尾 Video 的 Course 通常比 Video 自身更强
  （Video pos=1 的 Course 正例 P50=31）；
- Course 映射在 pop=1/2-5 覆盖 92.05%/90.64%。

限制：

- 27.9% cold Video 无 Course 信号；
- 8,539 个 cold Video 的 Course 只有 1-5 次正例；
- 同 Course popularity 同质，Course 不能解决课程内区分；
- 热门 Course 可能放大热门偏差。

### 4. 是否建议进入正式消融实验？

**建议进入 Phase 6.5 的最小消融，但条件是：**

- 保留 Video ID embedding，Course 只做加法补充；
- 零初始化 Course、固定 α（首轮 0.1）；
- singleton / 无映射 / 零信号 Course 使用零向量 fallback；
- 同时报告冷门 Course 与热门 Course，不只报总体；
- 先 1 seed 验证，再考虑 3–5 seeds。

### 5. 最小模型改动是什么？

```
course_emb = nn.Embedding(n_courses + 1, d)  # index 0 = no-course fallback, zero
e_v = item_emb[v] + alpha * course_emb[course_idx[v]]
```

- `alpha=0.1` 固定（主实验）；
- course_idx 只来自训练/候选映射；
- 无映射、singleton、零信号 → index 0；
- 其余结构、BPR、负采样、候选池、评估完全不变。

### 6. 如果不建议，当前数据中还有什么更可靠的资源侧信息？

本轮**建议做**，所以这不是主路径。但如果 Course 消融失败，现有数据中：

- Course 是唯一覆盖率高（89.4%）且有结构化语义的资源侧信息；
- Video title 非空率 7.27%，字幕 46.98%，文本内容不可靠；
- concept-video 映射在现有提取数据中不可用；
- 因此没有比 Course 更可靠的现成资源侧映射；下一步应转向
  item cold-start / 训练信号增广，而不是继续寻找不存在的语义映射。

---

## 7. 产物

```
data/processed/v3\phase6_course_representation_audit\
  course_audit.json
  course_stats.csv
```

日志：

```
.\logs\phase6_course_representation_audit\audit.log
```

临时目录：

```
.\tmp\phase6_course_representation_audit
```

- 未修改 `src/model_v3/uniedurec.py`；
- 未修改 `phase6_full/uniedurec_best.pt`；
- 未训练模型；
- 未修改 Phase 2/3/4/5 冻结数据/候选池/负采样；
- 所有产物、日志、临时文件在 E 盘。
