# uniedurec-evaluation Specification

## Purpose

UniEduRec 的评估约定，分两级：

- **V1 验收评估**：validation 子集上完成一次 loss/AUC 计算即可，满足 V1 最小闭环验收；
- **正式实验评估**：per-user 时间序 holdout + 1:99 候选池 + 排序指标，属于后续 change 的评估标准。

## ADDED Requirements

### Requirement: V1 验收评估

系统 SHALL 在 validation 子集上完成一次 loss 与 AUC 计算即可满足 V1 验收。
V1 不要求完整 test 评估。

#### Scenario: 验证步骤

- **WHEN** 训练循环执行一次 validation
- **THEN** 输出 validation loss 与 AUC

### Requirement: 正式评估数据切分

系统 SHALL 采用 per-user 时间序 holdout（正式实验阶段启用）：

- 每个用户最后 min(5, N) 个 respond 事件作为 test 样本（N 为该用户 respond 总数）；
- 其余 respond 事件用于训练/验证；
- test 样本的历史为各自 target 时刻之前的所有行为（严格早于 target）。

#### Scenario: 切分

- **WHEN** 生成正式评估数据
- **THEN** 每个用户的 test 样本时间不早于其训练样本，test 数量 = min(5, N)

### Requirement: 候选池与指标

系统 SHALL 对每个 test 样本构造候选池 = 1 个 positive + 99 个全局随机 negative，
计算以下指标：

- HR@1 / HR@5 / HR@10
- NDCG@1 / NDCG@5 / NDCG@10
- MRR
- AUC

#### Scenario: 排名评估

- **WHEN** 评估一个 test 样本
- **THEN** 对 100 个候选打分并排序，计算 HR/NDCG/MRR；AUC 基于候选池二分类分数计算

### Requirement: 评估独立性

系统 SHALL 保证 test 候选池的负采样使用固定 seed，且 test 样本不参与训练。

#### Scenario: 防污染

- **WHEN** 运行正式评估
- **THEN** 训练集不包含任何 test 样本的历史或 target，负采样可复现
