# kt3-data-processing Specification

## Purpose

将 EdNet-KT3 原始交互日志（per-user CSV）与 EdNet Contents（questions.csv / lectures.csv）
加工为 UniEduRec 的行式训练/评估数据（Parquet）。

V1 范围：Q/L/E 三序列提取、correctness 推导、next-observed-question 样本构造、
K=1 全局负采样、5k~10k 用户确定性子集。

数据位置：`E:\Recsystem\UniEduRec_Data`（`KT3/*.csv` 原始日志 + `contents/` 元数据）。

## ADDED Requirements

### Requirement: 三序列提取规则

系统 SHALL 按 item_id 前缀与 action_type 从 KT3 日志提取三条独立历史序列：

- S_Q（Question Sequence）= item_id 前缀为 `q` 的 respond 事件（携带 user_answer），按 timestamp 升序；
- S_L（Lecture Sequence）= item_id 前缀为 `l` 的 enter 事件，按 timestamp 升序；
- S_E（Explanation Sequence）= item_id 前缀为 `e` 的 enter 事件，按 timestamp 升序。

系统 SHALL NOT 将三条序列按 timestamp 交错合并（interleaving）；三个 domain 必须保持语义边界。
`b`（bundle）前缀 SHALL NOT 作为第四条序列；submit/quit 事件在 V1 中丢弃。

#### Scenario: 提取三条独立序列

- **WHEN** 读取一个用户的原始日志
- **THEN** 输出三个独立的 item 列表 S_Q、S_L、S_E，各自按 timestamp 升序，且互相不交错

#### Scenario: bundle 与 submit/quit 事件

- **WHEN** 日志中出现 `b` 前缀 item 或 submit/quit 事件
- **THEN** 它们不进入任何序列，且不影响其他序列的构造

### Requirement: correctness 推导

系统 SHALL 对每个 respond 事件推导 binary correctness：

```
correct = (user_answer == questions.csv 中该 question 的 correct_answer)
```

correctness SHALL 仅作为历史 Question 的 side information 存在，禁止用于 candidate（见
uniedurec-model 的信息泄漏禁止要求）。

#### Scenario: 推导正确性

- **WHEN** respond 事件的 user_answer 为 a/b/c/d 且该 question 存在于 contents/questions.csv
- **THEN** 输出 0/1 correctness 与该 respond 事件关联

#### Scenario: 元数据缺失

- **WHEN** question 不在 contents 中或 user_answer 缺失/非法
- **THEN** 丢弃该 respond 事件（不进入 S_Q、不产生样本）并记录日志

### Requirement: next-observed-question 样本构造

系统 SHALL 为每个 respond 事件构造样本，当且仅当该事件 timestamp 之前的 S_Q 长度 ≥ 10：

- positive 样本：target question = 当前 respond 的 question，label = 1；
- 历史序列 = 该事件 timestamp 之前的所有 Q/L/E 事件（严格早于 target，不含任何未来信息）；
- 每个 positive 额外生成 K=1 个负样本：从全局 question 池（contents 全部 question）随机采样，
  negative ≠ positive，label = 0，共享同一份历史序列列。

系统 SHALL NOT 对 negative 是否出现在历史中做过滤；同一 question 的重复 respond 保留。

#### Scenario: 历史不足

- **WHEN** 某 respond 事件之前的 S_Q 长度 < 10
- **THEN** 不为该事件生成任何样本

#### Scenario: 负采样

- **WHEN** 生成一个 positive 样本
- **THEN** 额外生成 1 个 label=0 的负样本行，其 candidate question 与 positive 不同，
  历史序列列与 positive 完全相同

### Requirement: 行式 Parquet 输出

系统 SHALL 将样本输出为行式 Parquet，每行一个独立样本（positive 或 negative），包含：

- user_id、label；
- 三条序列的 item id 列表 + Q 序列的 correctness 列表 + 各序列 timestamp 列表；
- candidate question 的输入特征（V1 仅 question_id）。

candidate 相关列 SHALL NOT 包含 correctness / correct_answer 或任何预测时刻不可得的信息。

Contents 中除 correct_answer 外的字段（bundle_id / part / tags / explanation_id / deployed_at）
SHALL 保留在预处理产物中（或可低成本再加工获得），供后续 feature enrichment 使用，
但 V1 不进入模型输入。

#### Scenario: 行结构

- **WHEN** 读取输出的 Parquet
- **THEN** 每行是独立样本，candidate 特征列不含任何 correctness/answer 信息

### Requirement: V1 子集规模

系统 SHALL 提供确定性抽样（固定 seed）选取 5k~10k 用户作为 V1 数据子集。

#### Scenario: 子集抽样

- **WHEN** 运行 V1 预处理
- **THEN** 使用固定 seed 抽取 5k~10k 用户，抽样结果可复现
