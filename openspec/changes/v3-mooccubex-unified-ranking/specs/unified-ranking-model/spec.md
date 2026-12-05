# unified-ranking-model Specification

## Purpose

UniEduRec V3 模型契约：Video / Problem 双流独立编码，跨序列交互，
候选感知多查询从两类历史分别检索证据，并在统一候选空间输出单一分数。

## ADDED Requirements

### Requirement: 双流历史编码

系统 SHALL 分别编码：

```
H_V = Encoder_V(v_1, ..., v_m)
H_P = Encoder_P(p_1, ..., p_n)
```

- Video 与 Problem 保留各自的输入特征与序列语义；
- 可以复用通用 Transformer/Attention 组件，但 SHALL NOT 未经验证直接使用完全相同的输入映射；
- 空序列 SHALL 产生零向量且不产生 NaN。

#### Scenario: 空历史

- **WHEN** 用户没有 Video 或 Problem 历史
- **THEN** 对应 `H_*` 为零向量，forward 正常完成

### Requirement: 跨序列交互

系统 SHALL 允许 Video 与 Problem 历史之间的信息交互，
同时保留两类的类型身份（不得简单交错成一条无类型区分的序列）。

#### Scenario: 交互与类型区分

- **WHEN** 模型编码双流历史
- **THEN** 两类 token 可相互 attention，但各自仍携带类型/位置语义

### Requirement: Candidate-aware Multi-Query

对每个候选资源 r，系统 SHALL：

```
q_r = Embedding(r)
h_{r,V} = Attention(q_r, H_V)
h_{r,P} = Attention(q_r, H_P)
```

**无论候选是 Video 还是 Problem，都必须同时检索两类历史。**

系统 SHALL NOT 让 Video 候选只查询 Video 历史、Problem 候选只查询 Problem 历史。

#### Scenario: 跨类型检索

- **WHEN** 候选是 Video
- **THEN** 同时得到 `h_{r,V}` 与 `h_{r,P}`

#### Scenario: 候选感知

- **WHEN** 同一用户下更换候选
- **THEN** query 与检索结果随候选变化，不得使用固定 learnable token 代替

### Requirement: 统一打分

系统 SHALL 计算：

```
z_{u,r} = MLP(e_r, z_u, h_{r,V}, h_{r,P})
s(u,r) = MLP(z_{u,r})
```

输出为单一标量分数，用于统一候选池排序。
Video 与 Problem 候选 SHALL 使用同一打分空间。

#### Scenario: 同一空间

- **WHEN** 对 `C_V ∪ C_P` 打分
- **THEN** 两类资源的分数可直接比较

### Requirement: 长度处理

系统 SHALL 分别处理两类序列长度：

- Video 历史参考中位数约 9、P99 约 62；
- Problem 历史参考中位数约 129、P99 约 1,325；
- SHALL 支持最近 N 条截断与长序列截断/短序列完整保留；
- SHALL NOT 对两类序列强制使用同一长度上限。

#### Scenario: 长度差异

- **WHEN** Video 序列很短、Problem 序列很长
- **THEN** 两者按各自策略截断/padding，不产生 NaN 或越界

### Requirement: 资源表示

系统 SHALL 以以下信息为主：

- user ID；
- resource ID（Video ccid / Problem ID）；
- resource type；
- 可用的结构化属性（course/chapter/题型）。

内容特征、Course 上下文、`context_id` SHALL 作为可选扩展，SHALL NOT 成为主模型必要依赖。
`context_id` SHALL NOT 被称为 Concept。

#### Scenario: 最小输入

- **WHEN** 仅提供 ID + type + 结构化属性
- **THEN** 模型仍可训练与打分

### Requirement: 消融开关

系统 SHALL 支持以下开关，且只改变一个变量：

- `history_mode`：Video-only / Problem-only / Video+Problem；
- `interaction_mode`：independent / shared / cross-attention；
- `query_mode`：global / single-query / multi-query；
- `knowledge_mode`：none / context_id（可选，需注明语义未验证）。

#### Scenario: 消融一致性

- **WHEN** 运行任一消融
- **THEN** 仅该开关变化，数据、候选、负例、seed 保持不变
