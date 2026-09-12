## Why

UniEduRec 的第一块地基：把 EdNet-KT3 的 per-user 原始日志（~29.8 万 CSV）与 EdNet Contents 元数据
加工成模型可直接消费的行式 Parquet。没有这一步，后续 model / training / evaluation 三个 change 都无从启动。

## What Changes

- 新建数据预处理模块（Python 3.12 + pyarrow 流式管线），并首次确立项目代码目录结构。
- 从 KT3 日志提取三条独立历史序列 S_Q / S_L / S_E（不 timestamp merge）。
- 基于 questions.csv 推导 respond 事件的历史 correctness。
- 构造 next-observed-question 样本（positive + K=1 全局负采样）。
- 输出行式 Parquet（每行一个样本），并确定性地抽取 5k~10k 用户作为 V1 子集。

## Capabilities

### New Capabilities

- `kt3-data-processing`: EdNet-KT3 原始日志到行式 Parquet 的加工管线。
  （注：该 capability 的 requirements 已在 `openspec/specs/kt3-data-processing/spec.md`
  完整定义并拍板。本 change 的 delta spec 以 ADDED 形式回填同一组 requirements，
  使 change 自包含，便于独立 review 与归档。）

### Modified Capabilities

（无 —— 本 change 不改变任何已拍板 requirement 的语义，纯实现落地。）

## Impact

- 新增代码目录 `src/data/`（及 `tests/`），引入依赖 pyarrow、pandas。
- 读入 `E:\Recsystem\UniEduRec_Data\KT3\*.csv` 与 `contents\questions.csv`，
  产出 Parquet 至 `E:\Recsystem\UniEduRec_Data\processed\`。
- 参考实现 `E:\TAAC\TAAC_Baseline\dataset.py` 的流式读取思路；不复用其与 PCVRHyFormer 模型耦合的部分。
- 不触碰 model / training / evaluation 的代码（分别由后续 change 落地）。
