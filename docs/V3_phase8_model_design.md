# UniEduRec V3 — Phase 8A 模型实现方案设计

日期：2026-12-01
依据：`docs/V3_phase8_sideinfo_audit.md`
状态：**设计 only；不修改模型、不训练，等待 review**

**2026-12-01 语义核验修订（重要）**：

- Video `watched_union_s/n_segments` 是 user-video entry 内聚合，entry 时间戳是最早 segment；
  不能证明 target 时刻严格可用，**M1a 移除**；
- Problem `is_correct/attempts` 是 user-problem 汇总行、无逐次 attempt 日志，
  **M1a 移除**；
- M1a 的第一轮安全特征为：Video ID+Course；Problem ID+Exercise；target_relative_age。

---

## 0. 设计原则

保留：

- Video ∪ Problem 统一排序；
- Video / Problem 双历史流；
- Candidate-aware Multi-Query；
- Unified Ranking Head；
- Phase 2/3 冻结数据、候选池、负采样、评估协议；
- BPR 训练目标。

只做逐步增强：

1. 资源侧信息；
2. 历史行为属性；
3. 特征交互；
4. 时间编码；
5. 候选特征感知 Query。

**不把 Course 或 Exercise 作为第三种候选资源。**

---

## 1. 推荐特征（基于 Phase 8A 审计）

### 1.1 第一轮直接使用

| 特征 | 覆盖 | 用法 |
|---|---|---|
| Video Course | candidate 89.44% / val 92.97% / test 93.44% | 单值属性 embedding；unknown index 0 |
| Problem Exercise | candidate 71.99% / val 82.26% / test 81.59% | 单值属性 embedding；unknown index 0 |
| target_relative_age | events_s0 可严格计算；targets 320,310 | 历史 token 到 target 的年龄桶；Video/Problem 独立 |

### 1.2 条件/后续

| 特征 | 覆盖 | 条件 |
|---|---|---|
| Video Concept | candidate 30.52% / test 39.30% | M1b 条件；multi-label mean/attention；unknown |
| Video watched_union/n_segments | 1.635M valid30 all-user；S0 video 821,937 | 需 strict segment-level cache；M1c |
| Problem is_correct/attempts | 13.66M S0 汇总行；无逐次 attempt 日志 | 需原始逐次日志；暂不进入 M1a |
| Problem Score | 72.7% 缺失，且汇总 | 仅敏感性；不进入 M1a |
| Cross-stream gap | P50≈11.7d | 低优先 |
| Exercise embedding 规模 | 383,695 | dim32 或按频率共享 |

### 1.3 不使用

- Problem Concept（0.16%）；
- Problem Course（6.19%）；
- Video watch ratio（无可靠总时长）；
- `context_id` as Concept；
- 目标 Video 完整观看结果；
- 目标 Problem correctness/attempts/score；
- M1a 的 entry-level Video watch（未证明严格因果）；
- M1a 的 Problem 汇总 correctness/attempts（无逐次日志）。

---

## 2. A1：Resource Side Information Embedding

### 2.1 表示

Video：

```
e_v = e_v_ID + Proj_c(e_course) + optional Proj_k(ConceptPool(e_concepts))
```

Problem：

```
e_p = e_p_ID + Proj_x(e_exercise)
```

- Course/Exercise 为单值，index 0 为 unknown；
- Video Concept 为 multi-label：
  - mean pooling 作为第一版；
  - 可选 attention pooling（以 ID 表示为 query）；
  - 无 Concept 时使用零向量 + unknown embedding；
  - 不做 Concept→Course 的强制补全。
- Problem Exercise 多映射：当前冻结范围 0；唯一映射正常，未来多映射 Mean/Attention，缺失 unknown；
- 不使用 Problem Course/Problem Concept。

### 2.2 融合方案比较

| 方案 | 做法 | 优点 | 风险 | 建议 |
|---|---|---|---|---|
| Sum + Projection | `e_ID + W_c e_c` | 参数小、稳定 | 属性多时相互覆盖 | 单值 Course/Exercise 首选 |
| Concat + MLP | `MLP([e_ID;e_c;e_x;...])` | 表达能力强，便于加行为 | 参数/过拟合 | Model 1/2 主方案 |
| Concat + Element-wise Interaction + MLP | `[e_ID; e_c; e_ID*e_c; ...]` | 显式交互 | 维度/参数增加 | Model 2 可选 |
| Gate-based Fusion | `g=sigmoid(W[e_ID;e_c]); g*e_ID+(1-g)*e_c` | 可抑制缺失属性 | 训练不稳 | 后期/敏感性 |

**第一版建议**：

- 单值属性（Course/Exercise）：Sum + Projection；
- 多属性（ID + Course + Exercise + 行为）：Concat + MLP；
- Concept：Mean Pooling；若 Model 1 有收益再试 attention pooling；
- Gate 不作为第一版。

### 2.3 缺失处理

- Course/Exercise/Concept：index 0 = unknown，零向量；
- Concept 列表为空：unknown；
- 不做“最近 Course”或“猜 Concept”；
- 缺失标记可选（`has_course`, `has_concept`），避免模型把缺失当作真实值；
- 所有 side embedding 只由 BPR 训练更新。

---

## 3. B1：Historical Behavior Embedding（不进入 M1a）

**语义核验后：当前冻结数据不能支持严格因果的行为特征进入 M1a。**

- Video entry 的 watched_union/n_segments 含 entry 内后续 segment；
- Problem 的 attempts/is_correct 是 user-problem 汇总行，无逐次日志。

因此 B1 暂列为 **M1c**：需要
1) raw user-video 的 segment-level strict cache（按 target ts 截断）；
2) 原始逐次 Problem attempt 日志（当前不存在）。

行为属性仍只加到**历史 token**，不进入候选表示。

### 3.1 Video

- `watched_union_s` 分桶（基于 Phase8A 分布）：
  - `[30,60), [60,120), [120,300), [300,600), [600,1200), >=1200`
  - 当前视频事件均为 valid30；不使用 <30s 事件；
- `n_segments` 分桶：`1,2,3-4,5-8,>8`；
- 不加 watch ratio（无可靠总时长）。

### 3.2 Problem

- `is_correct`: binary embedding；
- `attempts` 分桶：`1,2,3-5,>5`（截断长尾；max191）；
- `score` 暂不使用；若做敏感性，使用 `score != null` + 粗桶 + missing flag。

### 3.3 注入方式

```
h_v_token = e_v_resource + W_watch(watch_bucket) + W_seg(seg_bucket)
h_p_token = e_p_resource + W_correct(is_correct) + W_attempt(attempt_bucket)
```

这是历史行为反馈，不是候选属性；目标行为不参与。

---

## 4. B2：DIN-inspired Feature Interaction

不做 DIN attention 第一版；先做显式特征交互：

- `concat([e_ID, e_course, e_exercise, behavior])` + MLP；
- 可选 element-wise：`e_ID * e_course`、`e_ID * behavior`；
- Gate 仅作为第二阶段敏感性。

原因：

- 当前模型已有 candidate-aware cross-attention；
- 直接增加 DIN attention 可能与现有 Multi-Query 重复；
- 先用 concat/MLP 验证 side/behavior 是否有信息增益，再决定是否需要 DIN 局部激活。

---

## 5. C1：SASRec-style Encoder 审计

### 5.1 当前实现

`src/model_v3/uniedurec.py` 当前已经：

- 两个独立 `nn.TransformerEncoder`（2 层、4 heads、d=64）；
- 独立 position embedding（`v_pos`, `p_pos`）；
- right padding + padding mask；
- last-valid gather；
- 空历史 dummy token + zero output；
- norm_first、residual、LayerNorm、FFN 都在 `TransformerEncoderLayer` 内。

因此“SASRec-style Encoder”在本项目里**大部分已经存在**。
C1 如果只是把 TransformerEncoder 改名为 SASRec，属于重复实现，不应做。

### 5.2 真正可做的增量

1. **Time-gap embedding**（见 C2）；
2. 可选 encoder 深度/FFN 调整（但本轮不先做，避免同时改多个因素）；
3. 因果 mask 只在“共享前缀/逐位置预测”时需要；当前训练只对 target 打分，
   历史是 target 之前的完整序列，**不需要额外 causal mask**。
4. 如果未来改为 next-item 训练（对每个前缀预测），必须使用 causal mask；
   本轮不改变训练样本组织方式。

结论：C1 不作为独立大改；优先做 Time-gap，保留现有 TransformerEncoder。

---

## 6. C2：Time Encoding

两个不同特征：

1. **target_relative_age**（第一轮优先）：
   `T_target - t_history`，历史事件到当前预测时刻的年龄；
2. **inter_event_gap**（后续）：
   同流相邻历史事件 `t_i - t_{i-1}`。

按流独立：

```
age_emb_v = W_ageV(age_bucket(T_target - ts_v_i))
age_emb_p = W_ageP(age_bucket(T_target - ts_p_i))
```

- 只能使用 `event_idx < target_event_idx` 的历史；
- Video/Problem 各自一套 bucket；
- 第一版只加 target_relative_age；inter_event_gap 保留后续；
- 加到该流 token 的 position embedding 上（或相加后 LayerNorm）；
- 首事件/空历史：bucket 0；padding：mask；
- 异常 timestamp 保留原值，不修正；`ts_key` 是 UTC+8 操作键；
- 跨流 gap P50≈11.7d，低优先；
- 参数量 <8×d×2；当前 `_dual_seq` 不返回 timestamp，
  Phase 8B 需要新增 time feature 构造器与缓存。

---

## 7. D2：Candidate Feature-aware Multi-Query

保留：

```
q_r = W_q * candidate_representation
h_V^r = Attention(q_r, H_V)
h_P^r = Attention(q_r, H_P)
z_r = MLP([e_r, z_u, h_V^r, h_P^r])
s(u,r) = MLP(z_r)
```

升级：

```
candidate_representation =
  e_r_ID + Course/Exercise/Concept side info
  (+ candidate-known attributes only)
q_r = Projection(candidate_representation)
```

- 每个候选仍然同时查询 Video 和 Problem 两条历史；
- Video 候选和 Problem 候选使用同一 query/scoring 逻辑；
- 不引入 Video 专属/Problem 专属 head；
- 不在 query 中使用目标行为结果。

这是 Phase 8B 的**重点模型**，但应放在 M1-M3 有正收益之后。

---

## 8. D1：Candidate-aware DIN Attention

现状：

- 当前 `_cross` 已经实现 candidate → history attention；
- 每个候选的 query 对两条历史做 attention，已经是 candidate-aware；
- DIN 的“local activation”在数学上是候选对历史 token 的 attention 权重。

因此：

- **不建议**为了 DIN 名称再实现一套重复 attention；
- 只有在引入 side/behavior 后，需要“候选属性 × 历史行为属性”的显式交互时，
  可考虑 DIN-style gate/local activation 作为可选 M5；
- M5 不作为第一轮计划。

---

## 9. 参数量与显存预估

Baseline（Phase6）：

```
item ID 1,417,809×64 = 90.74M
user 64,062×64      = 4.10M
other               ≈ 0.34M
total               ≈ 95.18M
```

新增（第一轮，dim32 side tables）：

| 模块 | 参数量 |
|---|---:|
| Course (2,329×32) | 0.075M |
| Exercise (383,695×32) | 12.28M |
| Video Concept (217,038×32) | 6.95M（条件） |
| Behavior buckets (<10×64×4) | <0.003M |
| Time-gap (<8×64×2) | <0.001M |
| Fusion MLP | <0.02M |

- M1a：Course + Exercise + behavior ≈ **107.6M**（+12.4M）；
- M1b：+Concept ≈ **114.6M**（+6.95M）；
- dim64 side tables：M1a≈120M，M1b≈134M；
- M4 query projection：+0.004M。

显存：

- Phase6 baseline GPU reserved ≈2.3GB（batch128）；
- +12M 参数 + AdamW 状态/梯度约 +0.15GB；
- +7M Concept 约 +0.08GB；
- 估计 M1a/M1b 训练 reserved ≈2.5–2.7GB；
- GTX 1650 4GB 仍可尝试，但余量小；必须监控 OOM，**不得降低 batch size**。

训练时间：

- baseline 3 epochs ≈1.32h（GPU）；
- side/behavior 预计 +5–15%，M1a/M1b 约 1.4–1.6h/run；
- 不作为 Phase8A 承诺，Phase8B 实测。

---


### 9.1 当前代码结构与 Phase 8B 改动边界

现有代码位置（`src/model_v3/uniedurec.py`）：

| 组件 | 行 | 说明 |
|---|---|---|
| item/type/user embeddings | 55–57 | 公共资源/用户表示 |
| v_pos/p_pos | 58–59 | 两条流独立位置编码 |
| query_proj | 60 | Candidate ID → query |
| v_encoder/p_encoder | 69–70 | 2 层 TransformerEncoder |
| fusion/score_head | 71–74 | unified head |
| item_representation | 76–78 | 历史/候选共同表示 hook |
| `_encode` | 80–93 | right padding、mask、last-valid、empty dummy |
| `_cross` | 95–105 | candidate→history stable attention |
| score_candidates | 112–124 | 两条历史同时查询、统一打分 |

当前 Multi-Query 已经使用 **Candidate ID 表示**（`e_r`）；D2 的增量是把 side info
加入 `e_r`，不是从“无候选 query”到“有候选 query”。

Phase 8B 新增：

```
src/model_v3/phase8/
  resource_encoder.py
  time_features.py
  sequence_encoder.py
  candidate_query.py
  uniedurec_phase8.py
scripts/phase8_features.py
configs/phase8/*.yaml
```

不修改：
- `src/model_v3/uniedurec.py` 的 baseline 默认行为；
- Phase6 checkpoints；
- 冻结数据/候选池/负采样/评估器。

初始化：

1. 以同一 seed 构造 Baseline 公共参数；
2. 显式复制 63 个公共 state keys 到 Phase8 模型（Phase6.6 方式）；
3. 新增 side/time embedding 在复制后创建，unknown/zero 初始化，不消耗公共 RNG；
4. 进行 max abs diff=0 的初始化审计。

测量方案：

- 参数量：按模块分组 `sum(p.numel())`；
- 训练显存：单 batch128 forward/backward/AdamW，`max_memory_allocated`/`reserved`；
- 推理：20 步平均 step time + 全量 Validation scorer 时间；
- 基线对照：95.18M params，Phase6.6 GPU reserved 2302MiB。

## 10. 模型变体（逐步升级）

| 变体 | 模块 | 目的 |
|---|---|---|
| M0 Baseline | 现有 UniEduRec | 统一对照 |
| **M1a Safe Side Info + Time** | Course + Exercise + target_relative_age | 第一优先；无未验证行为 |
| M1b + Video Concept | M1a + multi-label Concept | 条件；Concept 30% 覆盖 |
| M1c + Causal Behavior | strict segment-level Video watch；Problem behavior 仅当逐次日志可用 | 数据工程后 |
| M2 Feature Interaction | M1a/b + concat/MLP/gate | 验证显式交互 |
| M3 Inter-event/Time Encoding | M2 + inter_event_gap + time fusion | 时间编码；不重复 SASRec |
| M4 Candidate Feature-aware Query | M3 + full candidate rep query | 重点候选感知升级 |
| M5 DIN Attention | optional | 暂不推荐；与现有 cross-attn 重复 |

### 推荐实验顺序

1. M0 baseline（已有 Phase6.6 结果；统一评估）
2. **M1a**（Course+Exercise+target_relative_age；安全、最高概率稳定）
3. M1b（+Concept；仅在 M1a 有正收益后）
4. M1c（strict causal behavior；需要新的 segment cache，暂不训练）
5. M2（feature interaction）
6. M3（inter-event/time encoding）
7. M4（candidate feature-aware query）
8. M5（仅当结构分析证明非重复）

单 Seed 先验证收敛/NaN/显存/验证指标；有潜力再配对多 Seed。
完整 Validation 选 checkpoint，Test 只最终评估。

---

## 11. 实现模块建议（Phase 8B，未执行）

```
models/phase8/
  resource_encoder.py     # ID + Course + Exercise + optional Concept
  behavior_encoder.py     # watched_union/n_segments/correctness/attempts buckets
  sequence_encoder.py     # reuse TransformerEncoder + time-gap
  candidate_query.py      # D2 candidate-aware multi-query
  uniedurec_phase8.py     # compose variants via config
configs/phase8/
  m0_baseline.yaml
  m1a_course_exercise_time.yaml
  m1b_plus_video_concept.yaml
  m1c_causal_behavior.yaml
  m2_feature_interaction.yaml
  m3_timegap.yaml
  m4_candidate_query.yaml
```

统一接口：

```
score_candidates(user_idx, video_seq, problem_seq, candidates, config)
```

缺失处理：

- unknown index 0；
- Concept 空列表 → zero/unknown；
- Exercise/Course 缺失 → unknown；
- behavior 缺失 → bucket 0/unknown；
- time gap 首事件 → bucket 0。

---

## 12. 风险与停止条件

- Video Concept 覆盖 30.5%，可能只帮助有 Concept 的子集；必须单独报告 coverage slice；
- Exercise 383k，参数大且稀疏；若验证无收益，应回退到 Course+time；
- Video entry-level watch 和 Problem 汇总 attempts/correctness **不进入 M1a**；
- Problem Score 缺失 72.7%，不作为第一轮；
- 当前 encoder 已接近 SASRec；不要再包装一个重复模块；
- GPU 4GB 余量小；OOM 时先报告，不降低 batch 或改协议；
- 本阶段不训练；Phase 8B 等 review。
