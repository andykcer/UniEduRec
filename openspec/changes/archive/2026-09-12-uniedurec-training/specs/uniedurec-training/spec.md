# uniedurec-training Specification

## Purpose

UniEduRec V1 训练闭环：BCE 目标、sparse/dense 双优化、确定性可复现、V1 子集规模。
V1 的唯一目标是验证信息流完整运行，不追求推荐效果、不调参。

## ADDED Requirements

### Requirement: 训练目标

系统 SHALL 使用 BCEWithLogits 作为 V1 损失（binary logit vs 0/1 label）。

#### Scenario: 单批训练

- **WHEN** 输入一个 batch
- **THEN** 前向得到每个样本的 score，BCE loss 可计算并正常反向传播

### Requirement: 优化器

系统 SHALL 继承 TAAC_Baseline 的双优化策略：

- 所有 nn.Embedding 权重（sparse 参数）→ Adagrad；
- 其余参数（dense 参数）→ AdamW。

#### Scenario: 参数分组

- **WHEN** 模型初始化后
- **THEN** Embedding 权重归入 sparse 组，其余归入 dense 组，分别用对应优化器更新

### Requirement: 可复现性

系统 SHALL 使用固定 seed 保证数据抽样、模型初始化、batch 顺序可复现。

#### Scenario: 两次运行

- **WHEN** 使用相同 seed 与配置运行两次
- **THEN** 得到相同的 loss 曲线

### Requirement: V1 验收标准

V1 SHALL 仅要求以下闭环跑通：

- one batch forward；
- one batch backward（loss 可计算）；
- one validation step（计算一次 loss/AUC）。

V1 SHALL NOT 追求推荐效果、不做超参数搜索、不调参。

#### Scenario: V1 完成判据

- **WHEN** 上述三步均正常完成且无 NaN/报错
- **THEN** V1 information flow 视为跑通

### Requirement: 范围排除

V1 SHALL NOT 实现以下模块：adaptive fusion、MoE、cross-sequence query、
contrastive learning、辅助 loss、复杂知识追踪、大规模超参数搜索。

#### Scenario: 范围控制

- **WHEN** 实现过程中出现上述模块的需求
- **THEN** 记入后续 change，不纳入 V1
