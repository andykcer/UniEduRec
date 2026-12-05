# UniEduRec V3 — Phase 10 Comprehensive Data & Architecture Exploration

日期：2026-12-05
阶段：数据与架构调研，不训练、不修改模型、不启动新实验
范围：MOOCCubeX `Video ∪ Problem` 统一推荐；当前 best UniEduRec（Course/Exercise side + target-relative age）

---

## 0. 执行摘要

### 0.1 本阶段实际做了什么

1. 只读审计 Phase 2/3 冻结数据、Phase 8/9 已有结果、`catalog_*` 派生表和现有审计；
2. 只读流式审计 `MOOCCubeX.zip` 内的 `entities/video.json`、`entities/problem.json`、`concept-video.txt`、`concept-problem.txt`、`exercise-problem.txt`；
3. 重新计算序列长度、行为转移、context_id 和资源映射统计；
4. 对当前模型做源码级架构审计，并核对参数量、训练日志和显存记录；
5. 完成 18 篇核心文献矩阵与候选架构设计；
6. 没有修改任何源码、冻结数据、候选池、负采样文件或 checkpoint；没有训练。

### 0.2 最重要的五个发现

1. **当前模型不是 multi-query**：每个候选只有一个 Query，同一个 Query 同时访问 Video/Problem 两条历史；没有显式 encoder 阶段跨流交互，也没有动态 gating。
2. **当前 catalog 的 Problem→Exercise 覆盖率被低估**：派生 catalog candidate 71.99%、test 81.59%；原始 `exercise-problem.txt` 对 candidate 99.68%、test 99.84%。这是一个数据映射问题，不是模型能力问题。
3. **context_id 可用但不能叫 Concept**：358,267 个 Exercise 只有 27,929 个 distinct vector；70,324 个 leaf；95.13% 的 leaf 出现在多个 Exercise；长度 P50=4、P99=36、max=318；没有验证过的 leaf→Concept 映射。
4. **Problem 历史远长于 Video**：target-level Problem 历史 P50=124、P99=1321；Video P50=8、P99=61；73.14% 的 target 至少一条历史超过 L=50，当前模型会截断大量 Problem 历史。
5. **原始文本并不缺，但当前 pipeline 没有用**：raw `problem.json` 的 title/content 100% 非空；当前 `catalog_problem.content` 为 0，因为 builder 使用了 `include_problem_content=False`。raw `video.json` 只有 59,581 条字幕/名称记录，candidate 覆盖 43.13%，且 12,283 个 name 是泛化的 `"Video"`；它不是全量视频标题库。

### 0.3 最终建议（先行结论）

**优先做 Architecture A：Context-enriched Dual-stream。**

- 保留当前双流、单 Query、统一打分；
- 先补 context_id 的 Exercise-level 表示；
- 先修正/重建 Problem→Exercise 的 side map（只读审计已证明 raw relation 覆盖率更高）；
- 再做 A1/A2 消融。

**Cross-Sequence（B）是条件性第二步**：当前 candidate query 已经同时读取两条历史，B 必须用 capacity control 证明增量，不能因为“跨序列”听起来新就默认加。

**Multi-Query（C）与 Dynamic Fusion 后置**：当前模型是单 Query；C 是待验证扩展，不是当前已实现能力。不要第一代同时叠加 A+B+C+gate。

---

# Part A：数据资产地图

## A1. 可用上下文总览

### A1.1 原始 zip 与派生 catalog

原始数据：

- `data/MOOCCubeX\MOOCCubeX.zip`（5.1GB，37 个 entries）；
- 包含 `entities/video.json`、`entities/problem.json`、`entities/course.json`、`entities/concept.json`、`relations/concept-video.txt`、`relations/concept-problem.txt`、`relations/exercise-problem.txt`、`relations/video_id-ccid.txt` 等；
- 这些 raw entities/relations **没有全部解压到磁盘**；本阶段用 `zipfile` 流式只读审计。

当前派生表：

- `catalog_course.parquet`：3,781 行；
- `catalog_video.parquet`：2,801,289 行，230,263 个非空 ccid；
- `catalog_exercise.parquet`：384,316 行；
- `catalog_problem.parquet`：2,454,422 行；
- `phase2/events_s0.parquet`：14,483,891 行；
- `phase3/candidate_pool.parquet`：1,417,808 行；
- `phase3/samples_natural_*`：320,310 个 target/协议。

**重要区别：**

- `catalog_video.title/chapter` 只在 Course 元数据子集上非空，覆盖与 Course 相同（68.68% of unique ccid）；它不是 raw video name/subtitle 的全量替代。
- `catalog_problem.content` **全空**；raw `entities/problem.json` 的 `content` 100% 非空，但当前 builder 明确跳过了 content。
- `catalog_problem.exercise_id` 对 catalog 行 100% 非空，但 candidate 只有 71.99% 能 join 上；原始 `exercise-problem.txt` 对 candidate 覆盖 99.68%。

### A1.2 Video 与 Problem 的独特属性

| 资源 | 独特属性 | 当前可用性 | 风险 |
|---|---|---|---|
| Video | `ccid` 内容身份、Course、Concept、raw name、subtitle text、duration、chapter | Course 已用；raw text 未入 pipeline；Concept 覆盖低 | `video_id` 有多个版本；raw video 只有 59,581 条；12,283 个 name 是 `"Video"` |
| Problem | Exercise、context_id、raw title/content、language、type、Course | Exercise 已用；context_id 未用；raw content 未入 pipeline | context_id 不是 Concept；Course 极稀疏；raw content 需文本处理 |
| Course | name、field、video/exercise count；raw about/prerequisites | 当前只用 Course ID/count/name 的派生映射 | field 仅 547/3,781 非空；课程粒度粗 |
| Exercise | course_ids、problem_count | 当前 Exercise Embedding 使用派生 exercise index | catalog 384,316 vs problem JSON 358,267；有 26,049 个 catalog exercise problem_count=0 |

### A1.3 哪些属性能够统一表示？

可以统一到同一表示空间的：

- **资源类型**（Video=0，Problem=1）；
- **父级上下文**：Video→Course，Problem→Exercise；但二者不是同一语义层级，不能直接当作同一种“课程”；
- **通用资源 ID + type + side**；
- 可选的静态 context vector（Exercise-level）。

不能直接统一：

- Course 与 Exercise 的粒度不同；
- Concept 只覆盖部分 Video/Problem；
- context_id 没有 Concept 映射；
- raw problem content 与 video subtitle 的模态不同，需要文本编码器；
- 事件级 `watched_union_s`、`attempts` 等字段语义不统一且存在聚合/时间风险。

### A1.4 哪些属性可以进入历史事件？

**可以（静态、历史时刻可用）：**

- resource ID、type、position；
- Course/Exercise side；
- target-relative-age；
- 可选的 context_id（静态资源属性）。

**只能作为候选资源特征、不能当事件状态：**

- 资源的标题、内容、Concept（静态资源属性可以同时用于候选，但不是行为状态）；
- 资源父级 Course/Exercise。

**不能作为历史事件：**

- `watched_union_s`、`n_segments`：entry-level 聚合，segment timestamp 可能晚于 entry timestamp；
- `attempts`：聚合尝试次数，没有逐次 attempt log；
- `is_correct`：单条 user-problem 聚合结果，不是逐次行为；
- `score`：缺失/语义不明确；
- `submit_time`：只能作为事件时间；不能当行为状态。

### A1.5 覆盖、缺失与异常

#### Video

| 指标 | Candidate | Test unique | All ccid/raw |
|---|---:|---:|---:|
| Video→Course | 61,506/68,766 = **89.44%** | 18,729/20,043 = **93.44%** | 158,152/230,263 = **68.68%** |
| Video→Concept（派生审计） | 20,988/68,766 = **30.52%** | 7,877/20,043 = **39.30%** | 34,101/230,264 = **14.81%** |
| Catalog title/chapter 非空 | 61,506/68,766 = **89.44%** | 18,729/20,043 = **93.44%** | 158,152/230,263 = **68.68%** |
| Catalog subtitle_duration 非空 | 29,660/68,766 = **43.13%** | 10,297/20,043 = **51.37%** | 59,581/230,263 = **25.87%** |
| Raw video name/subtitle | 29,660/68,766 = **43.13%** | 10,297/20,043 = **51.37%** | 59,581 raw entries |
| Raw name = `"Video"` | — | — | **12,283** entries |

异常：

- `catalog_video` 有 2,801,289 行，但只有 230,263 个非空 ccid；一个 ccid 对应多个 `video_id` 版本；
- 2,397 行 ccid 为空；
- 没有 `ccid` 对应多个 Course（0）；
- raw video 不是全量 230k 视频：只有 59,581 条 entity，覆盖 candidate 43.13%、test 51.37%；
- raw name 有 12,283 个泛化 `"Video"`，不能当有效标题；
- 无独立 video description 字段；只有 name + subtitle text。

#### Problem

| 指标 | Candidate | Test unique | All catalog/raw |
|---|---:|---:|---:|
| Problem→Exercise（catalog join） | 971,119/1,349,042 = **71.99%** | 64,213/78,706 = **81.59%** | 2,454,422/2,454,422 = **100%** |
| Problem→Exercise（raw relation） | 1,344,716/1,349,042 = **99.68%** | 78,584/78,706 = **99.84%** | 6,251,341 problems |
| Problem→Course（catalog） | 83,456/1,349,042 = **6.19%** | 6,319/78,706 = **8.03%** | 272,790/2,454,422 = **11.11%** |
| Problem→Course（via Exercise） | 126,029/1,349,042 = **9.34%** | 8,153/78,706 = **10.36%** | — |
| context_id（direct catalog） | 971,119/1,349,042 = **71.99%** | 64,213/78,706 = **81.59%** | 100% |
| context_id（via Exercise） | 979,799/1,349,042 = **72.63%** | 64,894/78,706 = **82.45%** | — |
| Raw problem title/content | 971,119/1,349,042 = **71.99%** | 64,213/78,706 = **81.59%** | 2,454,422/2,454,422 = **100%** |
| Problem concept（raw relation） | 2,207/1,349,042 = **0.16%** | 97/78,706 = **0.12%** | 13,822 concepts |

异常/差异：

- **catalog join 与 raw relation 不一致**：catalog_problem 只有 2,454,422 行，raw exercise-problem 有 6,251,341 个 problem；当前 side map 只使用 catalog，因此 candidate Exercise 覆盖 71.99%，不是 raw 的 99.68%；
- context_id 是 Exercise 级，但只对 catalog 能 join 的 Exercise 有值；即使 via Exercise 传播，也只有 72.63%/82.45%；
- raw problem title/content 100% 非空；当前 catalog content 0% 是 pipeline 选择，不是数据缺失；
- raw problem content 平均长度 **45.09 字符**（max 14,081），不是长文本；中文 2,210,105、英文 244,317。

### A1.6 context_id：必须非常谨慎

本阶段对 unique Exercise context vectors 的统计：

| 指标 | 值 |
|---|---:|
| Exercises | 358,267 |
| Distinct context vectors | **27,929** |
| Empty vectors | **0** |
| Exercises with multiple context vectors | **0** |
| Length mean / P50 / P99 / max | **6.02 / 4 / 36 / 318** |
| Leaves | **70,324** |
| Leaf occurrences in >1 Exercise | **66,898 (95.13%)** |
| Leaf exercise-frequency median | **10** |
| Exercises per distinct vector mean | **12.83** |
| Vectors strictly ascending | **74.29%** |

解释：

- 一个 Exercise 只有一个 context vector；
- 27,929 个向量被 358,267 个 Exercise 共享，平均复用 12.83 次；
- leaf 高度共享，说明它是粗粒度/共享的 Exercise context，不是“每个知识点一个唯一 ID”；
- 74.29% 升序意味着 **不能把 vector 顺序当作稳定语义**；
- **不是 Concept**；没有 leaf→Concept 映射；
- 适合作为 **Exercise embedding 的上下文残差/辅助表示**，不适合直接当作知识图谱概念。

### A1.7 字段推荐清单

| 字段 | 来源 | 类型/关联 | 覆盖率（candidate/test） | 时间有效性 | 候选 | 历史 | 推荐 | 主要风险 |
|---|---|---|---:|---|---|---|---|---|
| Video Course | catalog_video / raw course | static parent | 89.44/93.44 | 静态 | 是 | 是 | **P1 / A** | 粗粒度；缺失集中在低流行资源 |
| Video Concept | raw concept-video | static set | 30.52/39.30 | 静态 | 是 | 是 | **P2 / B** | 覆盖低；多概念 |
| Video raw name/subtitle | zip video.json | text | 43.13/51.37 | 静态 | 是 | 是 | **P2 / B** | 仅 59,581 条；12,283 个泛化名；无 description |
| Video catalog title/chapter | catalog_video | course metadata | 68.68/— | 静态 | 是 | 是 | P3 / C | 与 Course 同源，不是独立文本 |
| Video duration | catalog_video | scalar | 43.13/51.37 | 静态 | 是 | 是 | P3 / C | 字幕推导，不是完整观看时长 |
| Problem Exercise | catalog + raw relation | static parent | catalog 71.99/81.59；raw 99.68/99.84 | 静态 | 是 | 是 | **P1 / A** | 当前 side map 用 catalog，覆盖率被低估 |
| Exercise context_id | catalog_problem | static leaf vector | direct 71.99/81.59；via Exercise 72.63/82.45 | 静态 | 是 | 是 | **P2 / B** | 不是 Concept；粗粒度；95.13% leaf 共享 |
| Problem raw title | zip problem.json | text | 71.99/81.59 | 静态 | 是 | 是 | P2 / B | 与 Exercise/title 高度重复；需文本处理 |
| Problem raw content | zip problem.json | text | 71.99/81.59 | 静态 | 是 | 是 | **P2 / B** | 当前 catalog 为空；需提取/编码；平均 45 字符 |
| Problem Course | catalog / via Exercise | static parent | 6.19/8.03；via Exercise 9.34/10.36 | 静态 | 是 | 是 | P3 / C | 极稀疏 |
| Problem Concept | raw concept-problem | static set | 0.16/0.12 | 静态 | 是 | 是 | P3 / C | 极低覆盖 |
| Course field | catalog_course | categorical | 547/3,781 = 14.49% | 静态 | 可选 | 可选 | P3 / C | 大部分为空；粒度粗 |
| watched_union_s | raw video | aggregated duration | 100% video events | **可能包含 entry 后 segment** | 否 | 否 | **Excluded** | 时间泄漏/聚合 |
| n_segments | raw video | aggregated count | 100% video | 同上 | 否 | 否 | **Excluded** | 聚合/时间风险 |
| attempts | raw problem | aggregated count | 100% problem | 行为后聚合 | 否 | 否 | **Excluded** | 无逐次 attempt |
| is_correct | raw problem | outcome | 100% problem | 聚合结果 | 否 | 否 | **Excluded** | 非逐次状态 |
| score | raw problem | ambiguous | 27.30% problem | 不确定 | 否 | 否 | **Excluded** | 缺失/语义不明 |
| submit_time | raw problem | timestamp | 100% problem | 事件时间 | 仅 ts | 仅 ts | 仅时间 | 不能当行为特征 |
| leaf→Concept | 无映射 | — | — | — | 否 | 否 | **Excluded** | 无验证映射 |

优先级定义：

- **P1/A**：覆盖高、语义明确、静态可用，优先纳入；
- **P2/B**：有研究价值但覆盖/语义有限，必须缺失处理和单独消融；
- **P3/C**：覆盖低、语义粗或与现有字段重叠，暂不优先；
- **Excluded**：时间泄漏、聚合语义或无法验证，不进入模型。

---

# Part B：序列建模机会

## B1. 当前序列的真实分布

Phase 10 只读统计（s0 cohort，64,062 用户；target 640,620）：

| 统计 | Video | Problem |
|---|---:|---:|
| 用户历史长度 mean / P50 / P95 / P99 | 12.83 / 9 / 36 / 62 | 213.26 / 129 / 657 / 1,325 |
| Target history mean / P50 / P95 / P99 | 12.16 / 8 / 35 / 61 | 208.43 / 124 / 651 / 1,321 |
| Event share | **5.67%** (821,937) | **94.33%** (13,661,954) |
| 用户同时有两类行为 | 64,062/64,062 = 100% | 同 |
| 用户 Video/Problem 计数 Pearson | 0.169 | 0.169 |
| 两类 target 占比 | 68,825/640,620 = 10.74% | 571,795/640,620 = 89.26% |

**长/短序列用户占比：**

- Video 长度 ≤10：**60.71%**；Video >50：**1.95%**；
- Problem 长度 ≤50：**25.88%**；Problem >500：**8.81%**；Problem >1000：**2.09%**；
- 总事件数 <20：**1.87%**（cohort 最小 15）；总事件数 >500：**9.70%**；>1000：**2.17%**；
- Problem 占个人事件 >90% 的用户：**59.95%**；Video 占 >90% 的用户几乎为 0（0.003%）。

**结论：**

- 用户级“同时存在两类行为”是 cohort 构造的结果，不等于两类行为等量；
- Problem 主导，Video 只占 5.67% 事件；
- 用户级 Video/Problem 长度相关性弱（0.169），支持保留两条流，不支持简单混合。

## B2. 截断

当前 L=50：

- **468,548/640,620 = 73.14%** 的 target 至少一条历史超过 50；
- Problem target history P95=651、P99=1,321，说明大量 Problem 历史被截断；
- Video target history P95=35，大多不超过 50。

**含义：**

- 当前模型主要保留最近 50 个 Problem 事件；长期 Problem 历史被丢弃；
- 这是比“再加一个 Transformer”更直接的结构瓶颈；
- 可考虑 recent window + long-term pooled/retrieval 表示，但需要单独验证，不应与 context_id 同时改。

## B3. 行为转移

### Event-level adjacent transitions（14,419,829 个相邻对）

| Transition | Count | Share |
|---|---:|---:|
| VV | 643,631 | 4.46% |
| VP | 168,189 | 1.17% |
| PV | 147,415 | 1.02% |
| PP | 13,460,594 | 93.35% |

### Target-level prev→target

| Transition | Count | Share |
|---|---:|---:|
| VV | 55,520 | 8.67% |
| VP | 8,181 | 1.28% |
| PV | 13,305 | 2.08% |
| PP | 563,614 | 87.97% |

**解释：**

- 跨类型相邻转移只占约 **2.19%**（event-level）；
- 目标跨类型转移约 **3.36%**；
- 但不能把频次直接解释为因果；当前 candidate query 已允许跨历史读取；
- 若要做 encoder 跨流交互，必须证明它比 capacity control 更好，而不是仅因为存在跨类型事件。

## B4. 序列组织方式评估

| 方式 | 保留信息 | 丢失信息 | 噪声/风险 | 当前任务 | 成本 | 建议 |
|---|---|---|---|---|---|---|
| 两条独立流（当前） | 类型特异性、独立位置 | 跨类型局部时序 | 低 | 高 | 低 | 基线 |
| 时间交错统一序列 | 跨类型顺序 | 两条流的独立表示 | 类型不平衡（P 94.3%） | 中 | 中 | 不作为第一优先 |
| 双流 + 全局交错 | 两者兼得 | 需要额外融合 | 高 | 中 | 中-高 | 后置 |
| 局部 Session + 全局 | 局部模式 + 长期 | 需要 session 定义 | 中 | 中 | 中 | 可探索 |
| Recent + Long-term | 解决 L=50 截断 | 长期细节 | 池化/检索误差 | 高 | 低-中 | **优先候选** |
| 多粒度表示 | 多尺度 | 参数/复杂度 | 高 | 中 | 高 | 后置 |

**推荐：**

1. 保留两条独立流；
2. 优先解决 Problem 长历史截断（recent + long-term pooling/retrieval）；
3. 不把“统一交错”当作默认下一步；跨类型事件只有 2.19% 相邻，且有类型不平衡；
4. 不做无数据依据的 session 切分（当前没有可靠 session 定义）。

## B5. 事件级上下文

可信的 event-level 信息非常有限：

- Video：只有时间、资源、segment 聚合；`watched_union_s`、`n_segments` 不是干净的 pre-entry 状态；
- Problem：`attempts`、`is_correct`、`score` 是 user-problem 聚合，不能当逐次状态；`submit_time` 只能作为事件时间；
- **没有可验证的逐次 attempt / 逐段观看状态**进入当前模型；
- 因此，不推荐在 Phase 11 引入 event-level 行为状态；优先做静态资源上下文和长历史组织。

---

# Part C：当前模型结构诊断

## C1. 实际数据流

源码审计详见 `architecture/current_architecture.md` 和 `architecture/uniedurec_architecture_audit.md`。

```text
v_items/v_types/v_mask/v_age ──> Video Transformer (2L,d64,h4) ──> H_V (B,L,64)
p_items/p_types/p_mask/p_age ──> Problem Transformer (2L,d64,h4) ──> H_P (B,L,64)

cand_items/cand_types ──> e_r (B,K,64) ──> q_r = W_q e_r (B,K,64)

q_r × H_V ──> h_V^r (B,K,64)
q_r × H_P ──> h_P^r (B,K,64)

[e_r, z_u, h_V^r, h_P^r] ──> concat (B,K,256) ──> MLP 256→64→64
──> shared score head 64→64→1 ──> scores (B,K)
```

## C2. 当前 Candidate-aware Query 到底做了什么

- 每个候选生成**一个** Query；
- 同一个 Query 同时访问 Video/Problem 两条历史；
- Video attention 的 K/V 是 `H_V`，Problem attention 的 K/V 是 `H_P`；
- 单头加性 dot-product attention；不是 MHA，不是 MQA；
- 无论候选是 Video 还是 Problem，都同时访问两条历史；
- 输出 `h_V^r`、`h_P^r` 各 `(B,K,64)`。

## C3. 当前是否 multi-query？

**不是。**

- 每个候选只有一个 `q_r`；
- 没有多个 Query head；
- 没有 per-stream query projection；
- 没有 Query 级 pooling；
- 文献中的 MIND/ComiRec/SINE/REMI 是多个兴趣检索向量，不是当前结构。

## C4. 是否存在显式跨序列交互？

**没有。**

- `v_encoder` / `p_encoder` 参数独立；
- 编码阶段没有 cross-attention；
- 两条历史的唯一交汇点是候选 Query 的两次 attention 和最终 concat；
- 不能把“候选读取两条历史”说成 encoder 跨序列交互。

## C5. Fusion 是否动态？

**不是。**

- 直接 concat + MLP；
- 没有 candidate-conditioned gate；
- 没有固定/学习权重；
- 没有 type-specific fusion；
- 没有 residual path；
- score head 共享，无类型专用 head。

## C6. 当前结构瓶颈

1. **Problem 历史截断**：73.14% target 超 L=50；P99 1,321；
2. **上下文未用**：context_id 未进入模型；raw content 未进入 pipeline；
3. **当前 side map 覆盖不足**：Problem→Exercise 71.99% candidate，而 raw relation 99.68%；
4. **参数/显存压力**：106.65M 参数，其中 item embedding 90.74M（85.1%）、exercise embedding 11.46M（10.7%）；训练日志 peak 2,272 MiB，4GB GPU 余量有限；
5. **当前单 Query 是否足够未知**：没有 multi-query 对照，不能预设多 Query 更好；
6. **没有 content 路径**：raw problem content 100% 非空，但当前模型完全没用。

---

# Part D：候选架构设计

三套完整设计见：

- `architecture/architecture_candidates.md`
- `architecture/module_interaction_matrix.md`
- `architecture/proposed_architecture.md`
- 图：`figures/architecture_candidate_a.png`、`figures/architecture_candidate_b.png`、`figures/architecture_candidate_c.png`

## Architecture A：Context-enriched Dual-stream（推荐 MVP）

```text
X_V = item + type + pos + Course + age
X_P = item + type + pos + Exercise + age + context_id pool
H_V = Enc_V(X_V), H_P = Enc_P(X_P)
e_r = item + type + Course/Exercise + optional context_id
q_r = W_q e_r
h_V^r = Attn(q_r,H_V), h_P^r = Attn(q_r,H_P)
z_r = MLP([e_r,z_u,h_V^r,h_P^r])
```

- 保留当前双流、单 Query、共享 score；
- 新增 context_id 表示：27,929×64 ≈ **1.79M**，或 70,324×32 ≈ **2.25M**；
- 预计总参数约 **108.4–108.9M**；
- 预期解决：冷启动、资源上下文、同类题关联；
- 风险：context_id 粗/共享、不是 Concept；side map 覆盖问题必须先解决；
- 必做消融：Exercise-only vs +context_id；A1 vs A2；Video/Problem、cold-start、VV/VP/PV/PP。

## Architecture B：Cross-interactive Dual-stream（条件性）

```text
H'_V = LN(H_V + CrossAttn(H_V,H_P,H_P))
H'_P = LN(H_P + CrossAttn(H_P,H_V,H_V))
# 先只做单层、单向；有 FFN 版本后置
q_r = W_q e_r
h_V^r = Attn(q_r,H'_V), h_P^r = Attn(q_r,H'_P)
```

- 只加一层；先做 V←P，再做 P←V，最后双向；
- 必须有 residual + pre-norm；
- 先无 FFN，确认有效再加；
- 参数增量约数万到 ~100k；
- **关键风险：当前 candidate query 已经跨两条历史；B 必须用 capacity control 证明不是“多参数”效应**；
- 必做消融：无跨流、单向、双向、有/无 FFN、去掉 B。

## Architecture C：Context-aware Multi-Query（后置）

```text
Q_r = [q_r^(1),...,q_r^(K)] = [W_1 e_r,...,W_K e_r]
h_V,k = Attn(q_r^(k), H'_V)
h_P,k = Attn(q_r^(k), H'_P)
h_V = Pool_k(h_V,k), h_P = Pool_k(h_P,k)
gate = CandidateConditionedGate([e_r,h_V,h_P])
z_r = MLP([e_r,z_u,h_V,h_P])
```

- K=2 最低成本（额外约 4,160 参数）；K=4 约 12,480；
- 每个 query 都同时访问两条历史；**不是 MQA，不是按类型路由**；
- 先固定 concat、K=2，再做 K=4、per-stream projection、gate；
- 风险：Query 冗余、gate 退化、可解释性；
- 不作为第一代模型。

## 三方案对比

| 维度 | A | B | C |
|---|---|---|---|
| 数据支持 | 高 | 中 | 中 |
| 结构增量 | 低 | 中 | 中高 |
| 参数增量 | +1.8–2.3M | +数万–0.1M | +约 0.02M（K=4） |
| 主要风险 | context 粗 | 与 Query 重叠 | Query 冗余/gate |
| 建议 | **第一** | 第二（条件性） | 后置 |

---

# Part E：最终研究路线

## E1. 模块评分

| 模块 | 数据支持 | 研究价值 | 创新潜力 | 实现成本（低好） | 算力（低好） | 可验证性 | 结论 |
|---|---:|---:|---:|---:|---:|---:|---|
| Context_id / Exercise context | 5 | 5 | 3 | 2 | 2 | 5 | **优先** |
| Problem→Exercise side map 修正 | 5 | 4 | 2 | 2 | 1 | 5 | **先修数据** |
| Problem raw content | 3 | 4 | 3 | 3 | 3 | 3 | 探索，需文本编码 |
| Video raw subtitle | 3 | 3 | 2 | 3 | 3 | 3 | 后置 |
| Cross-sequence B | 3 | 3 | 3 | 3 | 3 | 4 | 条件性 |
| Multi-query C | 3 | 3 | 4 | 2 | 2 | 3 | 后置 |
| Dynamic fusion | 3 | 2 | 2 | 1 | 1 | 3 | C 的内部消融 |
| 全局交错序列 | 2 | 3 | 2 | 4 | 4 | 2 | 不优先 |
| 图/leaf co-occurrence | 2 | 3 | 3 | 5 | 5 | 2 | 高成本，暂缓 |

## E2. 最值得优先尝试

1. **修正 Problem→Exercise 的 side map 数据源**：只读审计显示 raw relation 覆盖 99.68%/99.84%，当前 catalog 71.99%/81.59%；这是最明确的数据改进。
2. **Architecture A：context_id 表示**：
   - 先用 27,929 个 context vector embedding；
   - 再做 leaf mean pooling；
   - 处理 UNK/缺失；
   - 不改双流/Query/score。
3. **Problem 长历史**：先做只读分析/轻量 recent+long-term pooling 设计，不与 A 同时训练；当前 L=50 截断 73.14% 是明确瓶颈。

## E3. 可以并行实现

- A1/A2 的两种 context_id 表示；
- 只读的 side map 重建与覆盖验证；
- Problem content 的文本长度/编码成本评估（不训练）。

## E4. 暂时不值得投入

- 一次性 A+B+C+gate；
- 全局交错序列（类型不平衡 94.3% Problem，风险高）；
- 70k leaf 图/图神经网络（4GB GPU，先验不足）；
- 没有数据依据的 event-level attempts/score；
- 把 context_id 当 Concept 的知识图谱建模。

## E5. 最推荐下一代结构

**MVP：Architecture A（Context-enriched Dual-stream）。**

**条件性升级：A + 单层单向 B（优先 V←P 或 P←V，不同时双向）。**

**不建议第一代加入 C 或 Dynamic Fusion**；它们应在 A/B 有明确证据后再做。

## E6. 最小可行版本

```text
当前双流 Transformer
+ 修正后的 Exercise side map
+ context_id vector embedding（27,929×64）
+ 现有单 Query
+ 现有 concat + shared score
```

不改：

- 数据 split；
- 候选池/负采样；
- 两条独立流；
- 现有 Query 语义；
- score head。

## E7. 分阶段实验

### Phase 11A

- 只读构建 Exercise→context vector/leaf set；
- 修正 Exercise side map（新冻结映射，不覆盖旧文件）；
- A1/A2 两种 context 表示；
- 相同数据/负采样，3 seeds；
- 指标：Overall、Video/Problem、VV/VP/PV/PP、cold-start；
- 通过条件：至少一个类型/切片稳定正向，且不是仅由 Exercise embedding 解释。

### Phase 11B（条件性）

- 单层、单向 V←P；
- 再做 P←V；
- 再做双向；
- capacity control；
- 若不超过 control，停止 B。

### Phase 12（后置）

- K=2 multi-query；
- 固定 concat；
- 再做 K=4、per-stream projection；
- 最后 dynamic gate；
- 每次只改一个因素。

---

# 算力与参数

## 当前模型实际值

| 项目 | 值 |
|---|---:|
| 总参数量 | **106,650,113** |
| Item embedding | 90,739,776（85.08%） |
| Exercise embedding | 11,464,576（10.75%） |
| User embedding | 4,099,968（3.84%） |
| 两个 Transformer Encoder | 199,936 |
| Course embedding | 105,600 |
| Fusion MLP | 20,608 |
| Position embeddings | 6,400 |
| Score head | 4,225 |
| Query projection | 4,160 |
| Side projections | 4,096 |
| Age embedding | 640 |
| Type embedding | 128 |

实际训练日志（Phase8D M1a_Full/seed_2026）：

- records：**1,248,781**（这是该训练日志的记录数，不是完整 13.8M 事件表）；
- epochs：3；
- train_seconds：**5,262.6s**；
- test_seconds：149.0s；
- 训练 peak allocated：**2,272 MiB**；
- test peak allocated：**1,736 MiB**；
- GPU：GTX 1650 4GB。

## 新结构理论估算

| 结构 | 参数增量估计 | 计算/显存 | 分类 |
|---|---:|---|---|
| A1 context vector embedding | ~1.79M | lookup + pooling；小 | **轻量** |
| A2 leaf mean pooling | ~2.25M | pooling ≤318 leaves；小 | **轻量** |
| B 单层单向 cross-attn（无 FFN） | 数万 | O(B·L²·d) | **轻量-中等** |
| B 双向 + FFN | ~50k–100k | 更多激活 | **中等** |
| C K=2 | ~4,160 | cross-attn ×2 | **轻量** |
| C K=4 | ~12,480 | cross-attn ×4 | **轻量-中等** |
| Dynamic scalar gate | ~8k | 可忽略 | **轻量** |
| 70k leaf graph / deep set encoder | 高 | 高 | **高成本，暂缓** |

**注意：** 新结构的显存没有实测；表中“轻量/中等”是参数和复杂度估计，不是 GPU 保证。当前 2,272 MiB peak 已接近 4GB 卡的安全边界，任何新结构都必须先做小 batch/小步数显存测试，再决定是否正式训练。

---

# 文献与相关工作

完整矩阵与综述：

- `literature/literature_matrix.csv`（18 篇核心论文，2022–2026 新工作 12 篇 + 2018–2021 奠基工作 6 篇）
- `literature/literature_review.md`

## 主要脉络

1. **多行为序列**：MB-STR（SIGIR 2022）、MBHT（KDD 2022）、TGT（TKDE 2023）、PBAT（MM 2023）、MBGen（CIKM 2024）、CML（WSDM 2022）。它们主要研究同一 item 词表上的多种行为；
2. **多兴趣 / 多 query**：MIND（CIKM 2019）、ComiRec（KDD 2020）、SINE（WSDM 2021）、REMI（RecSys 2023）；这些是多个兴趣检索向量，不是“同一候选的多个 query”；
3. **Candidate-aware attention**：DIN（KDD 2018）、SIM（CIKM 2020）、CARCA（RecSys 2022）、TWIN（KDD 2023）；CARCA 最接近“候选作为 query 对单条历史做 cross-attention”；
4. **跨序列/跨域**：C2DSR（CIKM 2022）等；目标是迁移/共享表示，不是统一候选排序；
5. **教育 cross-type**：MIER（ESWA 2024）是视频→练习的单向推荐；MOOCCubeX（CIKM 2021）是数据源；
6. **长序列**：SIM/TWIN/LONGER 的 retrieval-then-attention 思路可用于 Problem 长历史。

## 可主张的新颖空间

在本次检索范围内，**没有发现直接对应**：

- 在 Video ∪ Problem 的不相交候选空间上做统一 next-item 排序；
- 对同一候选生成多个候选条件 query，分别检索两条异构历史；
- 用 Natural/Type-balanced 与 VV/VP/PV/PP 切片系统评估跨类型排序。

可主张的是**组合式新颖性 + 任务定义 + 评估协议**，不能声称“首次统一视频与题目”。

## 当前模型的文献定位

- 当前模型是 **单 Query** 的 candidate-aware attention；
- 它不是 MQA、不是普通 multi-head attention、不是 multi-interest；
- 当前架构与 CARCA 的“候选作为 query”相近，但有两路异构历史；
- 多 Query、Cross-Sequence、Dynamic Fusion 都还只是候选扩展，不能写成已有贡献。

---

# 关键代码与文件位置

| 内容 | 路径 |
|---|---|
| 当前架构源码审计 | `architecture/current_architecture.md`、`architecture/uniedurec_architecture_audit.md` |
| 核心模型 | `src/model_v3/uniedurec.py:51-124` |
| side/age 完整配置 | `src/model_v3/phase8/flex_model.py:29-131` |
| context_id / age 构造 | `src/model_v3/phase8/side_features.py:20-151` |
| 训练数组 | `src/model_v3/phase8/data.py:14-42` |
| scorer | `src/model_v3/phase8/m1a_scorer.py:12-59` |
| 当前训练/score | `scripts/phase8d_run_all.py:123-146` |
| 模型参数/成本审计 | `audit/compute_cost_audit.json` |
| 数据资产审计 | `audit/source_inventory.json`、`audit/context_field_audit.json`、`audit/event_field_audit.json`、`audit/raw_metadata_audit.json` |
| 序列审计 | `audit/sequence_statistics.json` |
| 候选架构 | `architecture/architecture_candidates.md`、`architecture/proposed_architecture.md` |
| 模块组合 | `architecture/module_interaction_matrix.md` |
| 文献 | `literature/literature_matrix.csv`、`literature/literature_review.md` |

---

# 尚未解决的问题与限制

1. **context_id 语义未验证**：70,324 个 leaf 没有 Concept 映射；不能把它当知识点；95.13% leaf 跨 Exercise 共享，粒度粗。
2. **原生日志覆盖不全**：raw video 只有 59,581 条 entity；candidate text 43.13%；12,283 个 name 是泛化 `"Video"`。
3. **Problem content 未进入 pipeline**：raw 100% 非空，但当前 catalog content 为 0；文本质量、语言、长度和编码成本未实验。
4. **Problem→Exercise 存在数据源差异**：catalog 71.99% vs raw relation 99.68%；重建 side map 需要新冻结映射，不能覆盖旧数据。
5. **Concept 覆盖低**：video 30.52%/39.30%，problem 0.16%/0.12%；不能作为主上下文。
6. **事件级字段不可靠**：watched_union/n_segments/attempts/is_correct/score 存在聚合或时间风险；本阶段未找到可信的新事件级特征。
7. **新结构显存未实测**：B/C 的“轻量/中等”是理论估计；GTX 1650 4GB 的实际可行性需小规模显存测试。
8. **评估边界**：所有指标是 1:99 sampled ranking，不是 full-catalog；不能把当前结果推广到全目录。
9. **文献非穷尽**：18 篇核心论文通过 WebSearch/DOI 交叉核验，但未逐篇精读 PDF；论文中的实现细节仍可能需原文确认。
10. **时间戳时区**：`ts_key` 是 UTC+8 操作约定；原始数据无时区元数据。

---

# 结论

Phase 10 的核心判断不是“应该加多少模块”，而是：

1. **先修数据映射**：Problem→Exercise 的 raw relation 覆盖远高于当前 catalog；这是低成本、高确定性的改进。
2. **先做上下文增强双流（A）**：context_id 是当前最有数据依据的新信号，但必须承认它粗粒度、共享、非 Concept；用 A1/A2 消融，不与其他模块混在一起。
3. **不要默认跨序列交互**：当前 candidate query 已经跨两条历史；B 必须用 capacity control 证明增量。
4. **不要默认 multi-query**：当前是单 Query；C 是待验证扩展，且不能写成 MQA。
5. **优先解决 Problem 长历史截断**：73.14% target 超 L=50；这是比“再加 Transformer”更直接的结构瓶颈。
6. **第一代推荐结构**：Architecture A（Context-enriched Dual-stream）；条件性加入单层单向 B；C 后置。

**最终建议：先做 A 的最小可行版本（A1 context vector + 修正 Exercise side map），在冻结数据和相同负采样下完成 3-seed 消融；只有 A 的收益稳定后，才进入 B/C。**
