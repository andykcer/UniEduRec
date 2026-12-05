# unified-ranking-training Specification

## Purpose

UniEduRec V3 训练与评估集成契约：BCE 目标、固定负例、可复现训练、统一打分接口。

## ADDED Requirements

### Requirement: 训练目标

系统 SHALL 使用 `BCEWithLogitsLoss` 作为主训练目标：

- 每个训练样本包含 1 个 positive + 99 个 negative；
- label：positive=1，negative=0；
- 输出为统一候选空间中的标量 logit。

#### Scenario: 单批训练

- **WHEN** 输入一个 batch（positive + negatives）
- **THEN** 前向得到 logits，BCE loss 可计算并反向传播

### Requirement: 负例固定

系统 SHALL 使用落盘保存的负例文件，保证：

- 所有模型共用同一份负例；
- 同一 seed 下可复现；
- 训练与评估不重新随机采样。

#### Scenario: 跨模型一致

- **WHEN** 训练两个不同模型
- **THEN** 它们读取相同的负例文件

### Requirement: 优化器

系统 SHALL 复用 V1 的双优化策略：

- `nn.Embedding` 权重 → Adagrad；
- 其余参数 → AdamW。

#### Scenario: 参数分组

- **WHEN** 模型初始化后
- **THEN** Embedding 与 dense 参数分别进入对应优化器

### Requirement: 可复现性

系统 SHALL 固定：

- 数据切分与负例；
- 模型初始化 seed；
- batch 顺序；
- 训练配置（写入 manifest）。

#### Scenario: 重复运行

- **WHEN** 使用相同 seed 与配置运行两次
- **THEN** loss 曲线与评估结果可复现

### Requirement: 统一打分接口

系统 SHALL 提供：

```
score_candidates(model, user_history, candidate_items) -> Tensor[B, |C|]
```

所有模型（baseline 与 UniEduRec）实现同一接口，供评估器统一调用。

#### Scenario: 评估器解耦

- **WHEN** 评估器对任意模型打分
- **THEN** 通过 `score_candidates` 调用，不写死具体模型 forward

### Requirement: 无测试期泄漏

训练 SHALL 只使用训练部分：

- 不使用 validation/test target；
- 不使用测试期事件计算资格、流行度、词表或负例分布；
- 资源统计遵循 `mooccubex-data-processing` 的方案 B。

#### Scenario: 训练期边界

- **WHEN** 构造训练 batch
- **THEN** 所有输入事件均来自该用户的训练部分

### Requirement: 评估集成

系统 SHALL 在训练后输出：

- checkpoint；
- validation 指标；
- test 指标（All / VV / VP / PV / PP，Natural + Type-balanced）；
- 实际负例数（若不足 99）。

#### Scenario: 完整评估

- **WHEN** 训练结束
- **THEN** 生成 validation/test 结果表，且可追溯到配置与负例文件
