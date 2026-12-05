# mooccubex-data-processing Specification

## Purpose

将 MOOCCubeX 的 `user-video.json` / `user-problem.json` 与实体、关系表加工为
UniEduRec V3 的事件表、cohort、切分、候选资格、流行度与负采样。

数据契约见 `docs/V3_data_contract.md`（V3.0 已冻结）。

## ADDED Requirements

### Requirement: Video 事件抽取

系统 SHALL 将 `user-video.json` 中 `seq` 的每个 entry 作为一次观看记录：

- `watched = union([start_point, end_point])`；
- 有效事件 `valid30` 要求 `watched >= 30s`；
- 事件时间取 entry 内最早的有效 `local_start_time`；
- 主实验采用 **UTC+8 操作口径** 与 `submit_time` 对齐；
- 原始时间戳 SHALL 保留、不得覆盖；
- 原始 entry（含 <30s）SHALL NOT 进入主历史。

#### Scenario: 有效事件阈值

- **WHEN** 一个 entry 的 union 时长 ≥30s
- **THEN** 它成为一个 Video 事件；否则不进入事件宇宙

#### Scenario: 时间口径

- **WHEN** 合并 Video 与 Problem 时间线
- **THEN** Video epoch 按 UTC+8 解释；manifest 记录该操作口径
- **AND** 原始时间戳仍保存在原始数据中

### Requirement: Problem 事件抽取

系统 SHALL 将 `user-problem.json` 的每条 `(user, problem)` 记录作为一个事件：

- `attempts` 为聚合字段，SHALL NOT 展开为多条事件；
- 保留 `is_correct`、`attempts`、`score`、`context_id`；
- 时间排序以 `submit_time` 为准，不得使用文件顺序；
- 同一时间戳按 `(timestamp, type_order, item_id)` 确定性 tie-break。

#### Scenario: attempts 不展开

- **WHEN** 一条记录的 `attempts > 1`
- **THEN** 仍只产生一个事件，`attempts` 作为 side info 保留

### Requirement: Cohort

系统 SHALL 构造主 cohort S0：

```
valid30 >= 5 且 problem rows >= 10
```

参考规模：64,062 用户（以最终预处理产物为准）。

#### Scenario: cohort 过滤

- **WHEN** 用户 video valid30 或 problem rows 不满足阈值
- **THEN** 该用户不进入 S0

### Requirement: Leave-Last-10 切分

系统 SHALL 对每个 S0 用户：

1. 按时间严格排序合并事件（Video + Problem）；
2. 最后 5 条作为 test target；
3. 倒数第 6–10 条作为 validation target；
4. 其余为训练部分；
5. 每个 target 的历史严格早于该 target。

#### Scenario: 严格时间序

- **WHEN** 构造任一 target 的历史
- **THEN** 历史中不含该 target 及其之后的任何事件

### Requirement: 重复与已消费资源

系统 SHALL：

- 历史中保留真实重复交互；
- 主评估使用**首次消费 target**；
- 候选池排除目标时刻前用户已消费的资源；
- 视频"已消费"按 valid30 事件判定；做题按全部行为判定。

#### Scenario: 重复 target

- **WHEN** 一个 test target 是用户已消费资源的重复交互
- **THEN** 它不进入主评估 target 集合，但仍保留在历史中

### Requirement: 资格与流行度（方案 B）

系统 SHALL 仅使用**所有用户的训练样本**计算：

- `eligibility_video` / `eligibility_problem`；
- `popularity_video` / `popularity_problem`；
- `candidate_pool_video` / `candidate_pool_problem`。

每类统计 SHALL 分别保存，不得合并为同一字段。
计算 SHALL 排除每个用户自己的 validation 与 test target。

#### Scenario: 无自身 target 泄漏

- **WHEN** 计算某用户的候选资格
- **THEN** 该用户的 validation/test target 不参与统计

#### Scenario: 跨用户时间局限被记录

- **WHEN** 生成数据 manifest
- **THEN** manifest 记录"用户级离线评估，非严格全局时间因果；跨用户时间不对齐"

### Requirement: 候选池

系统 SHALL 定义：

```
C(u,t) = C_V ∪ C_P
       - Consumed(u,t)
       - 训练期无交互资源
       - 无有效 ID 映射资源
```

主实验 k=1；k=3/5/10/20 作为鲁棒性。
Video 与 Problem SHALL 进入同一候选空间。

#### Scenario: 同一排序空间

- **WHEN** 对候选池打分
- **THEN** Video 与 Problem 在同一空间内排序，不拆分 typed ranking

### Requirement: 负采样

系统 SHALL 为每个正样本构造 99 个负样本：

- 从 eligible 池采样；
- 排除用户已消费资源与正样本自身；
- Natural：按候选池类型比例（参考 video 4.95%）；
- Type-balanced：Video/Problem 各 50%；
- Event-ratio：按训练样本事件比例，作补充；
- 固定 seed、落盘保存、所有模型共用。

若可用负例不足 99，系统 SHALL 报告实际数量，SHALL NOT 重复采样凑数。

#### Scenario: 负例不足

- **WHEN** 某用户可用负例 <99
- **THEN** 输出实际负例数并记录告警，不得伪造

### Requirement: 数据完整性与可复现

系统 SHALL：

- 使用已校验的 plain 文件与 CRC 通过的 zip 成员；
- 为每个中间产物生成 checksum；
- 在 manifest 中记录时间口径、seed、代码版本、输入 checksum；
- 保留原始数据，不删除。

#### Scenario: manifest

- **WHEN** 数据管线完成
- **THEN** 生成 manifest，包含输入 SHA256、时间口径、seed、输出列表
