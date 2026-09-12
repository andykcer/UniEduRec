# uniedurec-model Specification

## Purpose

UniEduRec V1 模型架构契约：Q/L/E 三序列与 user context 在统一 backbone 中编码，
candidate-aware 的 sequence-specific query 从各序列检索证据，输出候选评分。

核心主张：三条序列保持 domain 独立（不 timestamp merge），但共享统一 backbone；
candidate 不进 backbone（V1），在 readout 阶段作为 query 条件实现 target-aware retrieval。

参考实现：`E:\TAAC\TAAC_Baseline`（PCVRHyFormer）。复用其 RoPEMHA/FFN/CrossAttention
等基础组件，不复用 per-sequence encoder、RankMixer、MultiSeqQueryGenerator。

V1 不追求效果，只要求信息流正确。

## ADDED Requirements

### Requirement: Tokenization

系统 SHALL 按以下规则构造 token：

- Historical Q token = question_id embedding + correctness embedding + Question domain embedding + Q 位置 embedding；
- L token = lecture_id embedding + Lecture domain embedding + L 位置 embedding；
- E token = explanation_id embedding + Explanation domain embedding + E 位置 embedding；
- Context token（V1 唯一）= user_id embedding。

Historical Q 与 candidate SHALL 共享同一张 question_id embedding 表。
每个 domain 使用独立的 position embedding 表（各 domain 内部位置从 1 起计）。

#### Scenario: domain identity

- **WHEN** 模型对 Q/L/E 任一 token 编码
- **THEN** token 携带显式 domain embedding，不同 domain 的 token 可区分

#### Scenario: V1 token 内容边界

- **WHEN** V1 构造 Q token
- **THEN** 仅包含 question_id + correctness + domain + position，不含 bundle/part/tags

### Requirement: Unified Backbone

系统 SHALL 将 token 按 `[user] + [Q] + [L] + [E]` 顺序拼接为单一 tensor，
输入共享的 TransformerEncoder 堆叠层（V1 初始配置：2 层，d_model=64，4 heads），
使用双向 attention + 统一 padding mask（非 causal）。

系统 SHALL NOT 使用 per-sequence 独立 encoder 或 RankMixer 结构。
输出 SHALL 按段切回 H_user、H_Q、H_L、H_E。
V1 不使用 RoPE。

#### Scenario: 跨序列交互

- **WHEN** backbone 编码过程中
- **THEN** Q/L/E/user 任意 token 对之间允许 self-attention 交互

#### Scenario: padding 屏蔽

- **WHEN** 任一序列存在 padding 位置
- **THEN** padding 位置在 attention 中被屏蔽，不参与输出

### Requirement: Candidate Representation

系统 SHALL 用 question_id 的 raw embedding 表示 candidate：

- 与历史 Q 共享同一张 embedding 表；
- 不携带 correctness、domain、position 信息；
- V1 中不进入 unified backbone，仅在 readout 阶段作为 query 条件使用。

#### Scenario: 区分历史与候选

- **WHEN** 同一 question 同时出现在历史 Q 序列与 candidate 中
- **THEN** 历史 token 含 correctness/domain/position，candidate 表示为纯净 id embedding，
  二者在概念与实现上可区分

### Requirement: Candidate-aware Sequence-specific Query

系统 SHALL 构造三个 query：

```
q_Q = MLP_Q(concat(candidate_emb, H_user))
q_L = MLP_L(concat(candidate_emb, H_user))
q_E = MLP_E(concat(candidate_emb, H_user))
```

MLP_Q/L/E 参数 SHALL NOT 共享。
V1 中 context 仅含 user token，H_user 直接作为 H_context（无需 mean pooling）。

系统 SHALL 分别计算：

```
h_Q = CrossAttention(q_Q, H_Q)
h_L = CrossAttention(q_L, H_L)
h_E = CrossAttention(q_E, H_E)
```

复用 TAAC_Baseline 的 CrossAttention 组件。
V1 每个 query 只作用于自己对应的序列，不做跨序列 query。

#### Scenario: candidate 感知

- **WHEN** 同一用户历史下评估不同 candidate question
- **THEN** q_Q/q_L/q_E 随 candidate 变化而变化（禁止 fixed learnable token / global pooling 语义）

#### Scenario: 序列特异性

- **WHEN** 构造 NS-Q（或 NS-L/NS-E）
- **THEN** 使用各自独立的 MLP 参数，语义为"从对应行为历史中检索证据"

### Requirement: 空序列语义

系统 SHALL 对每条序列显式区分：

- 有效序列（valid length > 0）→ cross-attention representation；
- 空序列（valid length = 0）→ h_* = 全零向量。

系统 SHALL NOT 依赖 attention residual 机制兜底；空序列不得产生 NaN 或报错。
必要时在 CrossAttention 外层显式判断 valid length。

#### Scenario: 空 Lecture 序列

- **WHEN** S_L 为空（用户无 lecture 历史）
- **THEN** h_L = zeros，forward 正常完成，loss 可计算

#### Scenario: 空 Explanation 序列

- **WHEN** S_E 为空
- **THEN** h_E = zeros，行为同上

### Requirement: Scoring Head

系统 SHALL 计算：

```
h = concat(candidate_emb, h_Q, h_L, h_E) → MLP → score（标量 logit）
```

V1 不使用 gating / MoE / auxiliary loss / 复杂 fusion。

#### Scenario: 输出

- **WHEN** 输入一个样本
- **THEN** 输出该样本的单一 score，用于 BCE

### Requirement: 实验开关接口

系统 SHALL 在 config/model 接口层预留三个实验开关：

- `enable_domains` ⊆ {Q, L, E}（序列消融，Q1）
- `query_mode` ∈ {pool, seq_specific}（Q2）
- `query_conditioning` ∈ {global, candidate}（Q3）

V1 仅实现 `enable_domains={Q,L,E}`、`query_mode=seq_specific`、`query_conditioning=candidate`。
其余分支不实现，但接口设计 SHALL NOT 阻塞后续实验通过配置开关实现，无需重写模型主体。

#### Scenario: 接口预留

- **WHEN** 后续实验需要开启 pool 或 global 分支
- **THEN** 可通过配置开关实现，不改变模型主结构

### Requirement: 信息泄漏禁止

系统 SHALL NOT 将 correct_answer/correctness 作为 candidate 的输入特征；
candidate 只使用 prediction time 可获得的元数据（V1 中仅 question_id）。

#### Scenario: 候选泄漏检查

- **WHEN** 构造任一 candidate 的输入
- **THEN** 输入中不含该 question 的 correct_answer 或任何未来行为信息
