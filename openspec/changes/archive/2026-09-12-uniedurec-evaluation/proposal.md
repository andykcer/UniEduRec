## Why

第四块：正式评估。V1 的训练闭环只做了「validation 子集一次 loss/AUC」的最小验收；正式实验需要一套
可复现的评估协议——per-user 时间序 holdout、1:99 候选池、排序指标（HR/NDCG/MRR/AUC）。
本 change 落地这套评估基础设施，V1 以「评估管道跑通、指标合法」为验收，不追求指标好坏（V1 模型未训练）。

## What Changes

- 新建 `src/evaluation/` 包：holdout 切分、候选池构造、排序指标、评估器、CLI。
- per-user 时间序 holdout：每个用户最后 `min(5, N)` 个 respond 事件作 test，其余作 train/val。
- 候选池 = 1 positive + 99 全局随机 negative（固定 seed），评分后算 HR@1/5/10、NDCG@1/5/10、MRR、AUC。
- 复用 `src.data.extract`（重读原始日志提取序列）与 `src.training.vocab`（词表一致）。

## Capabilities

### New Capabilities

- `uniedurec-evaluation`: UniEduRec 评估约定（per-user holdout + 1:99 候选池 + 排序指标）。
  （注：requirements 已在 `openspec/specs/uniedurec-evaluation/spec.md` 完整定义并拍板；
  delta 以 ADDED 回填，保持 change 自包含。）

### Modified Capabilities

（无）

## Impact

- 新增 `src/evaluation/` 包 + `tests/`；复用 `src.data`（extract/subset）、`src.training`（vocab）、`src.model`（UniEduRecModel）。
- 数据源：`E:\Recsystem\UniEduRec_Data\KT3\*.csv` 原始日志（重读，因 samples.parquet 受 history≥10 门控且无 target timestamp）。
- 不触碰 data / model / training 的既有代码。
