# uniedurec-train-loop Specification

## Purpose

UniEduRec 正式训练循环：多 epoch 迭代、时间序切分防泄漏、checkpoint 可恢复、训练后自动接正式评估。
把 training 的单步冒烟扩展为真正可训练、可评估的闭环。

## ADDED Requirements

### Requirement: 多 epoch 训练

系统 SHALL 提供多 epoch 训练循环：对训练集迭代 N 个 epoch，每个 epoch 遍历训练样本并更新参数，
逐 epoch 输出训练/验证 loss。

#### Scenario: 训练 N epoch

- **WHEN** 运行正式训练并指定 epochs=N
- **THEN** 循环遍历训练集 N 次，每个 epoch 输出 loss，loss 有限且无 NaN

### Requirement: 时间序切分（防泄漏）

系统 SHALL 将每个用户最后 min(5, N) 个 respond 事件对应的样本排除在训练集之外，
训练集 SHALL NOT 包含任何 test 样本。

#### Scenario: 切分

- **WHEN** 构建正式训练集
- **THEN** 每个用户的 test 样本（最后 min(5, N) 个 respond 事件）不进入训练集

### Requirement: Checkpoint 保存与加载

系统 SHALL 支持保存与恢复训练状态：模型权重、稀疏/稠密优化器状态、当前 epoch。

#### Scenario: 恢复训练

- **WHEN** 从 checkpoint 恢复
- **THEN** 模型与双优化器状态复原，可从保存的 epoch 继续训练

### Requirement: 训练后正式评估

系统 SHALL 在训练完成后，对 test holdout 运行正式评估（1:99 候选池 + HR/NDCG/MRR/AUC）。

#### Scenario: 评估

- **WHEN** 训练结束
- **THEN** 输出 test 集上的 HR@k、NDCG@k、MRR、AUC

### Requirement: 可复现

系统 SHALL 使用固定 seed 保证切分、模型初始化、batch 顺序可复现。

#### Scenario: 两次运行

- **WHEN** 使用相同 seed 与配置运行两次
- **THEN** 得到相同的 loss 曲线与评估结果
