# UniEduRec V3 — 实施计划

状态：可执行（数据契约 V3.0 已冻结）
最后更新：2026-11-21

**对应 OpenSpec change**：`openspec/changes/v3-mooccubex-unified-ranking`
**数据契约**：`docs/V3_data_contract.md`（2026-11-21 冻结）
**前置条件**：无阻塞项；U9–U14 可选扩展默认不纳入主实验。

---

## 阶段 0：工程基线与归档

**输入**：现有 `src/`、`tests/`、`openspec/`

**输出**
- V1 代码与规格标记为 `V1-historical`（不删除）
- 新目录骨架：`src/data_mooccubex/`、`src/model_v3/`、`src/evaluation_v3/`
- `docs/audit/checksums.json` 与 manifest

**涉及文件**
- `openspec/specs/*` → 归档说明
- `openspec/changes/archive/*` → 标记 V1-historical
- `docs/V3_*.md`

**验收**
- `git status` 可回滚；旧代码未被删除
- checksum manifest 可复现

**依赖**：无
**风险**：误改 V1 代码。措施：新目录、不删旧文件、小步提交。

---

## 阶段 1：数据预处理

**状态：已完成（2026-11-21）** — 产物见 `docs/V3_phase1_output.md`，
输出目录 `data/processed/v3`。

**输入**：`data/MOOCCubeX\relations\user-video.json`、`user-problem.json`、
`entities/*`、`relations/*`

**输出**
- 标准化视频事件表：`user_id, video_id, ccid, timestamp, watched_union, n_segments`
- 标准化问题事件表：`user_id, problem_id, timestamp, is_correct, attempts, score`
- 资源表：`video_id → ccid`、`problem → exercise → course`、`context_id`
- **时间口径**：UTC+8 操作约定；原始时间戳保留、不覆盖；manifest 记录
- 数据统计报告

**涉及文件**
- 新建 `src/data_mooccubex/extract_video.py`
- 新建 `src/data_mooccubex/extract_problem.py`
- 新建 `src/data_mooccubex/build_catalog.py`
- 新建 `src/data_mooccubex/manifest.py`

**验收**
- 行数、事件数与审计报告一致
- **视频事件宇宙 = valid30（union ≥30s）**；原始 entry 不进入主历史
- 无未来信息进入特征
- 输出可复现（固定配置 + checksum）

**依赖**：阶段 0
**风险**：22GB 文件处理内存/时间。措施：流式读取 + 分块 + 落盘中间结果。
**U2 结论**：原始 entry 的极端账号在 valid30 口径下自然消解（valid30>200 仅 6 人）；无需按 entry 数大规模删用户。

---

## 阶段 2：数据集与时间切分

**输入**：阶段 1 的事件表

**输出**
- 用户 cohort
- Leave-Last-10：train / valid / test 目标
- 每个目标的用户历史索引
- 全局时间切分（**仅 Problem-only 补充**；11–12 月无视频 target，不能作统一主实验）

**涉及文件**
- 新建 `src/data_mooccubex/cohort.py`
- 新建 `src/data_mooccubex/split.py`
- 新建 `src/data_mooccubex/dataset.py`
- 重写 `src/training/split.py`（或新版本）

**验收**
- 每个目标的 history 严格早于 target
- 训练/验证/测试无重叠
- 重复 target 的处理符合数据契约

**依赖**：阶段 1 + 数据契约
**风险**：重复 target 与候选排除冲突。措施：按契约执行，并单独报告重复样本。

---

## 阶段 3：候选池与负采样

**状态：已完成（2026-11-27）** — 产物见 `docs/V3_phase3_output.md`，
输出目录 `data/processed/v3\phase3`。

**输入**：阶段 1 资源表 + 阶段 2 split

**输出**
- `C_V`, `C_P`（**所有用户训练样本集合**资格；排除每个用户自己的 valid/test）
- `eligibility_*` 与 `popularity_*` **分开保存**
- 每个 test 样本的负样本文件（Natural / Type-balanced / Event-ratio）
- 候选池统计报告

**涉及文件**
- 新建 `src/data_mooccubex/pool.py`
- 新建 `src/data_mooccubex/negative.py`
- 替换 `src/evaluation/pool.py`

**验收**
- 负样本不包含用户已消费资源
- 所有模型共用同一份负样本
- 负例不足 99 时明确报告实际数量

**依赖**：阶段 2
**风险**：流行度/资格统计泄漏测试期信息。措施：只用**所有用户训练样本**（排除每个用户自己的 valid/test）；冻结词表；论文说明跨用户时间不对齐的局限。

---

## 阶段 4：核心 Baseline

**状态：已完成（2026-11-28）** — 启发式 baselines、MF v1/v2、SASRec、Dual-stream
全部完成。产物见 `docs/V3_phase4_output.md` 与 `docs/V3_phase5_output.md`。

**输入**：阶段 2/3 数据

**输出**
- B1 Always-Problem
- B2 Same-as-Previous-Type
- B3 Type-Prior
- B4 Video-only
- B5 Problem-only
- B6 SASRec（交错）
- B7 Dual-stream（无跨序列交互）

**涉及文件**
- 新建 `src/baselines/`（每个 baseline 一个文件）
- 复用 `src/evaluation/metrics.py`
- 新建统一的 `score_candidates` 接口

**验收**
- 每个 baseline 能对单个资源打分
- typed/unified 两种评估都跑通
- 与 UniEduRec 使用同一负样本

**依赖**：阶段 3
**风险**：baseline 适配不公平。措施：先定义统一打分接口，再实现。

---

## 阶段 5：UniEduRec 双流编码

**状态：首轮完成（2026-11-28）** — 见 `docs/V3_phase6_output.md`。

**输入**：阶段 2/3 数据

**输出**
- Video encoder
- Problem encoder
- 长度处理（截断/最近优先）
- 用户表示

**涉及文件**
- 新建 `src/model_v3/embeddings.py`
- 新建 `src/model_v3/encoders.py`
- 复用 `src/model/components.py`（TransformerEncoder / FFN）
- 新建 `src/model_v3/uniedurec.py`

**验收**
- 两条序列独立编码
- 长度差异被处理
- 空序列不产生 NaN

**依赖**：阶段 4（接口）
**风险**：直接复用 Q/L/E 结构导致语义错误。措施：新建 model_v3，不复用旧组装。

---

## 阶段 6：Candidate-aware Multi-Query

**状态：首轮完成（2026-11-28）** — 单元测试 + 300k 训练验证。

**输入**：阶段 5

**输出**
- 每个候选分别检索 H_V / H_P
- 融合层
- 统一打分头

**涉及文件**
- 新建 `src/model_v3/query.py`
- 新建 `src/model_v3/readout.py`
- 复用 `src/model/components.py` 的 CrossAttention（需检查 mask/空序列语义）

**验收**
- Video 候选和 Problem 候选都同时检索两类历史
- 消融开关：global / single-query / multi-query

**依赖**：阶段 5
**风险**：cross-attention 掩码/空序列 bug。措施：单测覆盖空序列与 padding。

---

## 阶段 7：训练与评估

**状态：首轮完成（2026-11-28）** — 自定义训练/评估入口已跑通。

**输入**：阶段 4/6 模型 + 阶段 3 数据

**输出**
- 训练入口
- 评估入口
- checkpoint
- 结果表

**涉及文件**
- 复用 `src/training/optimizer.py`
- 复用 `src/training/train_loop.py`
- 复用 `src/training/trainer.py`
- 修改 `src/training/run_train.py`
- 修改 `src/evaluation/evaluator.py`（抽象打分接口）
- 复用 `src/evaluation/metrics.py`（增加 per-type）

**验收**
- one batch forward/backward
- 完整 train/valid/test
- 所有 baseline 与主模型同协议可复现

**依赖**：阶段 4/6
**风险**：评估接口仍写死旧模型。措施：先抽象 `score_candidates`。

---

## 阶段 8：消融实验

**输入**：阶段 7

**输出**
- A1 历史互补
- A2 结构保留
- A3 candidate-aware multi-query
- A4 资源表示
- A5 序列长度
- A6 知识层（可选）

**涉及文件**
- 配置开关（不需要复制模型）
- `scripts/experiments/ablation_*.sh` 或 Python 入口

**验收**
- 每个消融只改一个变量
- 固定 seed 与负样本

**依赖**：阶段 7
**风险**：消融开关实现不一致。措施：统一 config schema。

---

## 阶段 9：鲁棒性与效率

**输入**：阶段 7/8

**输出**
- 阈值/过滤/负采样/长度/种子敏感性
- 参数量、训练时间、显存、打分延迟

**涉及文件**
- `scripts/experiments/robustness_*.py`
- `docs/audit/` 结果

**验收**
- 所有数字可复现
- 报告 mean ± std

**依赖**：阶段 8
**风险**：实验量过大。措施：先做主表 + 核心消融，再补敏感性。

---

## 代码复用与替换总表

| 文件 | 动作 |
|---|---|
| `src/model/components.py` | 复用 |
| `src/model/readout.py` | 参考思路，新建 `model_v3/readout.py` |
| `src/model/embeddings.py` | 替换 |
| `src/model/backbone.py` | 替换 |
| `src/model/uniedurec.py` | 替换 |
| `src/training/optimizer.py` | 复用 |
| `src/training/train_loop.py` | 复用 |
| `src/training/trainer.py` | 复用 |
| `src/training/run_train.py` | 修改 |
| `src/training/dataset.py` | 修改/重写 |
| `src/training/split.py` | 重写 |
| `src/training/vocab.py` | 修改 |
| `src/evaluation/metrics.py` | 复用 + 扩展 |
| `src/evaluation/evaluator.py` | 修改（抽象接口） |
| `src/evaluation/pool.py` | 重写 |
| `src/evaluation/split.py` | 重写 |
| `src/data/*` | 全部替换 |
| `tests/` | 重写数据/模型测试，保留 smoke 结构 |

---

## 建议的提交粒度

```
commit 1: docs + audit scripts + audit results
commit 2: data contract + open decisions closed
commit 3: preprocessing pipeline
commit 4: split + cohort
commit 5: pool + negatives
commit 6: baseline B1-B5
commit 7: baseline B6-B7
commit 8: model_v3 dual-stream
commit 9: candidate-aware multi-query
commit 10: training/eval integration
commit 11: ablations
commit 12: robustness
```

每步保持可回滚；不删除 V1 代码。
