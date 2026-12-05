## Context

- **数据源**：`data/MOOCCubeX`。`user-video.json`（3.18GB）与 `user-problem.json`
  （22.45GB）已从官方源重下并通过 SHA256 校验；源 zip 有 3 个成员损坏（已记录）。
- **审计**：`docs/V3_audit_report.md`；**数据契约**：`docs/V3_data_contract.md`（V3.0 冻结）。
- **V1**：EdNet-KT3 的 Q/L/E 模型、5 个 spec、5 个 archived change 保留为 V1-historical。
- **可复用代码**：`src/model/components.py`（MHA/CrossAttention/TransformerEncoder）、
  `src/training/optimizer.py`、`src/training/train_loop.py`、`src/training/trainer.py`、
  `src/evaluation/metrics.py`。

关键数据事实：

| 项 | 值 |
|---|---:|
| 主 cohort | 64,062 |
| 视频有效事件（≥30s union） | 1,635,401 |
| 问题行 | 133,384,333 |
| 候选池 k=1 | 71,419 video + 1,371,695 problem |
| 完整历史 P50 / P90 / P99 | 141 / 491 / 1,347 |
| 视频历史 P50 | 9 |
| 问题历史 P50 | 129 |
| 重复 target | 0.60%（全部视频） |
| 排序后 target tie | 0.049% |
| 可用负例 p10 | 52,830 |

## Goals / Non-Goals

**Goals**

- 构建可复现的 MOOCCubeX 数据管线与数据契约（cohort、切分、资格、负采样、manifest）。
- 实现 Video/Problem 双流统一排序模型，并验证 H1/H2/H3。
- 建立统一排序评估协议（Natural / Type-balanced、per-type 切片、类型先验 baseline）。
- 所有统计与实验结果可追溯到脚本、原始文件、checksum 和口径。

**Non-Goals**

- 不实现 Course / Concept / Comment / Reply / Xiaomu 作为核心输入。
- 不做严格的全局时间因果评估（见 D1 局限）。
- 不把类型预测准确率当作资源排序指标。
- 不在本 change 中调参或追求 SOTA；先保证协议与信息流正确。

## Decisions

### D1. 训练期资格：方案 B（训练样本集合）

资格、流行度、候选池仅使用**所有用户的训练样本**；排除每个用户自己的 valid/test target。
`eligibility_*`、`popularity_*`、`candidate_pool_*` 分开统计、分开保存。

- **理由**：全局 10-01 截止仅覆盖 67.3% test 正样本；11-01 仅 51.2% target 在其后；
  11–12 月仅 1 条视频 target；用户自身历史候选池过小。
- **局限**：用户级离线评估，不是严格全局时间因果；跨用户时间不对齐。论文必须如实说明，
  不得声称完全消除跨用户时间泄漏。

### D2. 视频时间口径：UTC+8 操作约定

视频 epoch 转换为 UTC+8 后与 `submit_time` 排序；原始时间戳保留、不覆盖；manifest 记录口径。

- **理由**：小时分布证据（+8 后视频低谷 2–7、峰值 9–11/15–17，与做题作息一致）。
- **局限**：原始数据无时区元数据；UTC+8 不是数据源确认的原始时区。
- **敏感性**：UTC 口径的重复率/类型转移统计保留。

### D3. 事件定义

- Video：`seq` 每个 entry；`union([start,end]) ≥ 30s`；时间取 entry 内最早有效 `local_start_time`。
- Problem：一条 `(user, problem)`；`attempts` 聚合不展开。
- 历史保留重复交互；主评估只用首次消费 target。

### D4. Cohort 与切分

- Cohort：valid30 ≥ 5 且 problem rows ≥ 10 → **64,062**。
- Leave-Last-10：last 5 test，previous 5 validation；每个 target 历史严格早于 target。
- 截断建议：video 最近 100；problem 最近 200–500（鲁棒性扫描）。

### D5. 候选池与负采样

- k=1（有训练样本交互的 observed items）；k=3/5/10/20 作鲁棒性。
- 排除用户已消费资源、训练期无交互资源、无有效 ID 映射资源。
- 每个正样本 99 负例；Natural（候选池比例，video 4.95%）与 Type-balanced（50/50）都报；
  Event-ratio 作补充；负例落盘、固定 seed、所有模型共用。

### D6. 模型结构

```
H_V ── Encoder_V ──┐
                   ├── 跨序列交互（shared backbone / cross-attention）
H_P ── Encoder_P ──┘
                   ↓
Candidate r ── q_r ── Attention(·, H_V) → h_{r,V}
                   └─ Attention(·, H_P) → h_{r,P}
                   ↓
        MLP(e_r, z_u, h_{r,V}, h_{r,P}) → score
```

- 无论候选类型，都同时检索 Video 与 Problem 历史。
- 视频序列短、问题序列长，分别处理长度/截断。
- 主表示：user ID + resource ID + type + 结构化属性；content/course 可选。

### D7. 评估

- 主指标：HR@5/10、NDCG@5/10、MRR；All / VV / VP / PV / PP。
- 类型预测准确率仅辅助诊断。
- 必做 baseline：Always-Problem、Same-as-Previous-Type、Type-Prior、Video-only、
  Problem-only、Dual-stream（无跨序列）、SASRec（交错）、UniEduRec。
- 可选：BERT4Rec、GRU4Rec、DIN、MBHT、TOME。

### D8. 归档与复用

- V1 specs/changes/EdNet 代码标记为 V1-historical，不删除。
- 复用通用训练基础设施；数据层、模型组装、评估池、切分重写。

## Risks

| 风险 | 影响 | 缓解 |
|---|---|---|
| Type prior 主导 | 统一排序指标被 always-problem 打平 | Type-balanced + per-type + 类型先验 baseline |
| 跨用户时间不对齐 | 离线评估的解释力受限 | 论文如实说明；全局切分仅 Problem-only |
| 时区假设 | 序列顺序可能偏移 | UTC+8 操作口径 + UTC 敏感性 |
| 视频稀疏 | 视频历史短、样本少 | 长度处理、per-type 指标、A1 历史互补消融 |
| 知识层覆盖薄 | concept 不可作核心 | `context_id` 仅可选 A6；不称 Concept |
| 大数据处理 | 22GB 流式管线 OOM/超时 | 流式读取、分块、落盘中间结果 |

## Migration

1. 归档 V1 specs/changes（不删除）。
2. 新建 V3 代码目录；不改 V1 文件。
3. 先落数据契约与审计产物，再实现数据管线。
4. 每阶段小步提交，可回滚。
