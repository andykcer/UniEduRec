# unified-ranking-evaluation Specification

## Purpose

UniEduRec V3 的统一排序评估契约：同一候选空间、两种候选协议、明确的资源级 baseline、
per-type 指标与切片，禁止用类型预测准确率替代资源排序指标。

## ADDED Requirements

### Requirement: 统一候选空间

系统 SHALL 在 `C = C_V ∪ C_P` 上对每个 test 样本排序：

- 不得先预测类型再只在类型内排序（除类型先验 baseline 本身）；
- Video 与 Problem 必须共同进入候选池；
- 候选构造细节见 `mooccubex-data-processing`。

#### Scenario: 统一排序

- **WHEN** 评估一个 test 样本
- **THEN** 对该样本的所有候选（Video + Problem）统一打分并排序

### Requirement: 候选协议

系统 SHALL 报告两类主协议：

- **Natural**：负例按候选池类型比例（参考 video 4.95%）；
- **Type-balanced**：Video/Problem 各 50%。

系统 SHOULD 额外报告 Event-ratio（按训练样本事件比例）作为补充。
所有协议 SHALL 保持 Video 与 Problem 在同一排序空间。

#### Scenario: 协议独立

- **WHEN** 切换 Natural / Type-balanced
- **THEN** 只改变负例类型构成，不改变模型或数据切分

### Requirement: 资源级 baseline

所有 baseline SHALL 能对单个资源输出分数 `s(u,r)`：

- Always-Problem：Problem 按训练样本流行度，Video 给固定 floor；
- Same-as-Previous-Type：优先类型内按流行度，另一类型 floor；
- Type-Prior：`log P(type|ctx) + log popularity(r|type)`；
- Video-only / Problem-only：只对各自类型打分，另一类型 floor；
- Dual-stream（无跨序列交互）；
- SASRec（交错序列）；
- UniEduRec。

#### Scenario: 类型先验 baseline

- **WHEN** 评估 Same-as-Previous-Type
- **THEN** 它输出资源级分数并参与统一排序，而不是只输出类型

### Requirement: 指标

系统 SHALL 报告：

- `HR@5`、`HR@10`、`NDCG@5`、`NDCG@10`、`MRR`；
- All / VV / VP / PV / PP 切片；
- Video 正例与 Problem 正例的 per-type 指标。

类型预测准确率 SHALL 仅作为辅助诊断，SHALL NOT 替代资源排序指标。

#### Scenario: 切片

- **WHEN** 汇总结果
- **THEN** 按目标前一个事件类型 → 目标类型输出 VV/VP/PV/PP

### Requirement: Typed 与 Unified 分离报告

Video-only / Problem-only SHALL 同时报告：

- `typed pool`：各自类型候选池内排序；
- `unified pool`：统一候选池内排序（另一类型 floor）。

两组结果 SHALL NOT 混在同一列比较。

#### Scenario: typed-only

- **WHEN** Video-only 在 typed pool 上评估
- **THEN** 该结果只说明单类型能力，不得与 unified 结果混报

### Requirement: 公平性

系统 SHALL 保证：

- 所有模型使用同一 cohort、split、候选资格、负样本文件与 seed；
- 负例不足 99 时报告实际数量，不得重复采样；
- 资源资格/流行度/类型先验只用所有用户训练样本，排除自身 valid/test；
- 论文说明跨用户时间不对齐的局限。

#### Scenario: 负例不足

- **WHEN** 某样本可用负例 <99
- **THEN** 输出实际数量并在结果中标注
