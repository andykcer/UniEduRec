## Context

- 原始数据：`E:\Recsystem\UniEduRec_Data\KT3\*.csv`（297,915 个 per-user 文件），列
  `timestamp,action_type,item_id,source,user_answer,platform`；`timestamp` 为毫秒 epoch。
- 元数据：`contents\questions.csv`（含 `correct_answer`）、`lectures.csv`、`coupons.csv`、`payments.csv`。
  无独立 explanations.csv —— explanation 元数据仅以 `questions.csv.explanation_id` 存在。
- item_id 前缀约定：`q`(question) / `l`(lecture) / `e`(explanation) / `b`(bundle)。
- 参考实现：`E:\TAAC\TAAC_Baseline`（PCVRHyFormer），其 dataset.py 与模型强耦合，仅借鉴流式读取思路。
- 上游约束（已拍板，见 `openspec/specs/kt3-data-processing/spec.md`）：三序列禁止 merge；
  min_history(S_Q)=10；K=1 负采样；candidate 不得携带 correctness/correct_answer。

## Goals / Non-Goals

**Goals:**

- 产出两份 Parquet：`samples.parquet`（行式样本）+ `contents_meta.parquet`（question 元数据，供后续 feature enrichment）。
- 流式处理，内存占用与全量规模解耦（V1 只跑子集，但管线为全量设计）。
- 全流程可复现（固定 seed）。

**Non-Goals:**

- 不建 vocab / id→index 映射（推迟到 model change 的 dataset 层）。
- 不做 feature enrichment（bundle/part/tags 只落盘，不进样本列）。
- 不处理 bundle 序列、不启用 lecture/explanation 元数据（仅落盘 question 元数据）。
- 不做正式评估切分（holdout 属于 evaluation change）。

## Decisions

### D1. 代码目录结构

```
src/data/
  __init__.py
  config.py      # 路径、seed、V1 子集大小、min_history=10、K=1
  contents.py    # questions.csv → correct_answer 映射 + contents_meta 表
  extract.py     # 单用户 CSV → S_Q/S_L/S_E（含 correctness）
  sample.py      # 三序列 → positive/negative 样本行
  subset.py      # 固定 seed 抽 V1 用户子集
  build.py       # CLI 编排入口：遍历 → 采样 → 写 Parquet
tests/
  test_extract.py / test_sample.py / test_subset.py
```

- **理由**：首次 change 奠定骨架；数据层与模型层物理隔离，后续 change 各自扩展，互不污染。
- **备选**：根目录平铺脚本（贴近参考实现的"7 文件自包含"）。否决 —— 本项目多 step，需包结构承载增量。

### D2. 流式管线

逐用户处理：`subset.py` 先确定性选出 V1 用户清单 → `build.py` 逐个读 CSV → 抽序列 → 构造样本 →
用 `pyarrow.parquet.ParquetWriter` 边算边写，不一次性 materialize 全部样本。

- **理由**：297,915 用户全量时无法全内存；子集 8k 用户虽可全内存，但设计成全量可复用。
- **备选**：全量 `pandas` concat 后一次 `to_parquet`。否决 —— 无法扩展、峰值内存不可控。

### D3. correctness 推导与丢弃规则

读 questions.csv 建 `question_id → correct_answer` 内存映射。对每个 `respond` + `q` 前缀事件：
`user_answer ∈ {a,b,c,d}` 且 question 在映射中 → `correct = (user_answer == correct_answer)`；
否则丢弃该 respond 事件（不进 S_Q、不产生样本）并 `logging.warning` 计数。

- **理由**：严格符合 spec 的「元数据缺失丢弃」scenario；correct_answer 只存在于 build 内存映射，不进任何落盘产物。
- **备选**：把 correct_answer 落盘进 contents_meta。否决 —— 增加泄漏面。

### D4. 三序列提取规则（精确实现）

单用户日志按 `timestamp` 显式升序排序后，一次遍历：

| action_type | item_id 前缀 | 去向 |
|---|---|---|
| respond | q | S_Q 追加 `(qid, correctness, ts)` |
| enter | l | S_L 追加 `(lid, ts)` |
| enter | e | S_E 追加 `(eid, ts)` |
| 其余任意组合 | — | 丢弃（b 前缀、submit/quit、非法 respond） |

- **理由**：spec 明确 `enter` 事件才入 L/E 序列；b 前缀与 submit/quit 一律丢弃。显式 sort 防原始文件乱序。
- **备选**：信任原文件已按时间排序而跳过 sort。否决 —— 数据事实不可依赖文件物理顺序，sort 成本可忽略。

### D5. 样本构造与历史切分

对 S_Q 每个 respond 事件（按 ts 升序），设 `target_ts`：
- 前置历史 = 所有 `ts < target_ts` 的 Q/L/E 事件（严格早于 target，不含未来信息）；
- 仅当前置历史中 S_Q 长度 ≥ 10 才生成样本；
- positive：`candidate_qid = target qid`，`label=1`；
- negative：从全局 question 池（questions.csv 全部 question_id）`random` 采 1 个 `≠ target`，
  `label=0`，**共享同一份前置历史列**；不过滤其是否出现在历史中。
- 同一 question 的重复 respond 保留，各自成样本。

- **理由**：严格对应 spec 的「next-observed-question」与「负采样」scenario；历史列共享避免重复计算。
- **备选**：负样本构造独立历史（每次重新切）。否决 —— 浪费且与 spec「共享同一份历史序列列」冲突。

### D6. Parquet schema（行式，每行一个样本）

```
user_id          string      # 原始 user id（如 "u1"）
label            int8        # 0/1
candidate_qid    string      # V1 唯一 candidate 特征（"q5012"）
hist_q_ids       list<string>
hist_q_correct   list<int8>
hist_q_ts        list<int64>
hist_l_ids       list<string>
hist_l_ts        list<int64>
hist_e_ids       list<string>
hist_e_ts        list<int64>
```

candidate 相关列（`candidate_qid`）SHALL NOT 含 correctness / correct_answer / 未来行为信息。

- **理由**：变长序列用 pyarrow `list` 类型天然承载；domain 由列名显式编码。
- **备选**：长表（每个历史 item 一行）。否决 —— 与 model 的序列张量化不匹配，行式更贴合。

### D7. id 表示：保留原始字符串（含前缀）

user_id、item_id（candidate_qid、hist_*_ids）均保留原始字符串（如 `"u1"`、`"q5012"`）。

- **理由**：数据层保持中性、可追溯；vocab 建表（strip 前缀 + 建 id→index）推迟到 model change 的 dataset 层。
- **备选**：数据层即 strip 前缀转 int。否决 —— 把 vocab 决策提前到数据层，损失调试信息且越界。

### D8. V1 子集与确定性

`subset.py` 用 `random.Random(seed=42)` 对全部用户文件名确定性排序后抽 **8000** 用户（落在 5k~10k 区间）。
`seed` 与子集大小可经 config 覆盖。

- **理由**：固定 seed 保证可复现（spec 要求）；8000 在区间内且规模足以训练。
- **备选**：抽样前不排序直接 sample。否决 —— `random.sample` 本身可复现，但显式排序使子集对文件列表顺序不敏感，更稳。

### D9. contents 元数据产物

`contents_meta.parquet` 输出 questions.csv 的 `question_id, bundle_id, explanation_id, part, tags, deployed_at`
—— **不含 correct_answer**（该字段只在 build 内存中用于 correctness 推导）。

- **理由**：spec 要求「除 correct_answer 外的字段保留供后续 enrichment」；不落 correct_answer 消除泄漏面。
- **备选**：连同 lectures.csv 一起落盘。V1 不需要 lecture 元数据，留待后续 change 再补。

## Risks / Trade-offs

- **[R1] 负样本命中真实负例的概率分布未知** → V1 不调效果，spec 已明确不做历史过滤；记录为后续 evaluation change 再考察。
- **[R2] 8000 用户子集代表性未验证** → V1 只验信息流，不代表全量分布；正式实验前需全量数据。
- **[R3] 流式逐文件 read_csv 的 I/O 开销** → 子集 8k 文件可接受；全量时考虑并行/多进程，留待优化。
- **[R4] correct_answer 映射内存占用** → 仅 13,169 questions，dict 内存可忽略。
- **[R5] 归档时 delta spec 与已存在的主 spec 内容重复** → 本 change 的 ADDED 与 `openspec/specs/` 已拍板内容一致；
  归档/sync 时需确认幂等（不产生重复 requirement），见 Open Questions。

## Migration Plan

- 纯离线管线，无部署/回滚问题。重跑 `build.py` 即可重新生成产物。
- 产物写入 `E:\Recsystem\UniEduRec_Data\processed\`，与原始数据分离，互不覆盖。

## Open Questions

- **[O1] 归档策略**：主 spec `kt3-data-processing/spec.md` 已完整存在，本 change delta 以 ADDED 回填。
  归档（archive/sync）时是幂等合并还是需先清理主 spec，待归档前确认。
- **[O2] 负采样池**：全局 question 池是否应排除 `deployed_at` 晚于 target 时刻的 question（严格时序一致性）？
  V1 按 spec 从全量池采样；若后续要收紧时序，属 requirement 变更，另起 change。
- **[O3] 子集规模**：8000 为默认，是否微调待冒烟后确认。
