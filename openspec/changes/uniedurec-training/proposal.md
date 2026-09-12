## Why

第三块：训练闭环。数据层（kt3-data-processing）产出样本、模型层（uniedurec-model）产出可前向/反传的
nn.Module，现在需要把两者接起来——建词表、切 batch、双优化器、BCE 损失、一次 validation。
V1 的唯一目标是验证信息流完整跑通（one batch forward + backward + 一次 validation loss/AUC），
不调参、不追求效果。

## What Changes

- 新建 `src/training/` 包：vocab 建表、Dataset/collate、双优化器、训练/验证闭环。
- 读取 `processed/samples.parquet` + `contents` 元数据，映射 string id → 1-based int index（index 0 保留为 pad）。
- 双优化器：nn.Embedding 参数 → Adagrad，其余 → AdamW（继承 TAAC 策略）。
- BCEWithLogits 损失 + 固定 seed 可复现 + 随机切 train/val + 一次 validation（loss + AUC）。
- 预留接口给正式评估（holdout + 排序指标归 uniedurec-evaluation change）。

## Capabilities

### New Capabilities

- `uniedurec-training`: UniEduRec V1 训练闭环（vocab / dataset / 双优化器 / BCE / 复现 / V1 验收）。
  （注：requirements 已在 `openspec/specs/uniedurec-training/spec.md` 完整定义并拍板；
  delta 以 ADDED 回填，保持 change 自包含。）

### Modified Capabilities

（无）

## Impact

- 新增 `src/training/` 包 + `tests/`；复用 `src/data`（读 parquet）与 `src/model`（UniEduRecModel）。
- 依赖：torch、pyarrow、pandas（均已具备）。
- 数据源：`E:\Recsystem\UniEduRec_Data\processed\samples.parquet` + `contents_meta.parquet` + `contents/*.csv`。
- 不触碰 data / model / evaluation 的代码。
