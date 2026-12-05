## Why

V1 基于 EdNet-KT3 的 Q/L/E 三序列模型已归档为 V1-historical。V3 转向 MOOCCubeX，
研究目标变为 **Video + Problem 异构教育资源统一排序**（Unified Heterogeneous
Educational Resource Ranking）。

数据审计（2026-11-21，见 `docs/V3_audit_report.md`）已确认：

- 主 cohort：**64,062** 用户（valid30≥5 且 problem rows≥10）；
- 视频有效事件 **1,635,401**；问题行 **133,384,333**；
- k=1 候选池：**71,419 video + 1,371,695 problem**；
- Leave-Last-10 **100% 可行**；重复 target **0.60%**；
- 训练期资格采用**方案 B**（所有用户训练样本，排除自身 valid/test）；
- 视频 epoch 采用 **UTC+8 操作口径**（原始无时区元数据）。

现有 5 个 V1 spec 与 EdNet 代码不再适用，需要新的 change 承载 V3 数据、模型、训练与评估契约。

## What Changes

- 新建 MOOCCubeX 数据管线：视频/问题事件抽取、cohort、Leave-Last-10、资格与流行度、负采样、manifest。
- 新建双流模型：Video/Problem 独立编码 + 跨序列交互 + candidate-aware multi-query + 统一打分。
- 新建统一排序评估：Natural / Type-balanced 候选、VV/VP/PV/PP 切片、类型先验 baseline、per-type 指标。
- 复用通用训练基础设施（optimizer / train loop / trainer / metrics）；V1 数据/模型/评估池重写。
- 将 V1 specs 与 EdNet 代码归档为 V1-historical（不删除）。
- 更新 OpenSpec 项目 context 到 V3。

## Capabilities

### New Capabilities

- `mooccubex-data-processing`：MOOCCubeX 事件、cohort、切分、资格、流行度、负采样与完整性契约。
- `unified-ranking-model`：双流编码 + 跨序列交互 + candidate-aware multi-query + 统一打分。
- `unified-ranking-evaluation`：统一候选池、两种候选协议、baseline、指标与切片。
- `unified-ranking-training`：训练目标、批次构造、可复现性与评估集成。

### Modified Capabilities

（无 —— V1 specs 归档为历史，不修改其语义。）

## Impact

- 新增 `src/data_mooccubex/`、`src/model_v3/`、`src/baselines/`、`src/evaluation_v3/`。
- 复用 `src/model/components.py`、`src/training/optimizer.py`、`src/training/train_loop.py`、
  `src/training/trainer.py`、`src/evaluation/metrics.py`。
- 重写 `src/data/*`、`src/model/{embeddings,backbone,uniedurec}.py`、
  `src/evaluation/{pool,split}.py`、`src/training/split.py`。
- 数据契约见 `docs/V3_data_contract.md`（V3.0 已冻结）。
- 不删除原始数据；不覆盖 V1 历史。
