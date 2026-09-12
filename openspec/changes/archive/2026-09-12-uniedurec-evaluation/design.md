## Context

- 上游：`kt3-data-processing` 产出 samples.parquet（受 history≥10 门控、无 target timestamp）；
  `uniedurec-model` 产出 `UniEduRecModel`（forward 批量评分）；`uniedurec-training` 产出 vocab 与 V1 验收。
- 评估协议（已拍板，见 `openspec/specs/uniedurec-evaluation/spec.md`）：per-user 时间序 holdout、
  test = 最后 min(5,N) 个 respond 事件、候选池 1:99、HR/NDCG/MRR/AUC。
- 关键事实：test 样本历史 = target 之前**所有**行为（无 ≥10 门控），且需知道每个 respond 事件的
  timestamp 才能做时间序切分 → samples.parquet 不满足，需重读原始日志。

## Goals / Non-Goals

**Goals:**

- 落地可复现的正式评估协议：holdout 切分 + 1:99 候选池 + 排序指标。
- V1 验收 = 评估管道在小子集上跑通，指标值合法（有限、在 [0,1]）。

**Non-Goals:**

- 不追求指标好坏（V1 模型未训练，指标≈随机是预期）。
- 不做显著性检验、不做多轮评估、不实现 checkpoint 加载（后续实验）。

## Decisions

### D1. 数据来源：重读原始日志

复用 `src.data.extract.extract_sequences` + `src.data.subset`，重新读取 V1 子集用户的 KT3 原始日志，
得到带 timestamp 的完整三序列（无 ≥10 门控）。test 样本历史 = target 之前所有事件。

- **理由**：samples.parquet 既受 ≥10 门控、又无 target timestamp，无法支撑时间序 holdout；
  复用 extract 保证三序列提取规则与 data 层一致。
- **备选**：改 data 层新增 target_ts 列。否决 —— 会改动已完成的 kt3-data-processing，且 test 的
  无门控全历史语义本就需重提取。

### D2. Holdout 切分（respond 事件粒度）

对每个用户，按 timestamp 升序排列 respond 事件（S_Q），test = 最后 `min(5, N)` 个（N = respond 总数），
其余为 train/val。切分在 respond 事件粒度，产出「test 目标清单」与「train 目标清单」。

- **理由**：严格对应 spec 的「最后 min(5,N) 个 respond 事件」；切分对象是 respond 事件而非样本。

### D3. 候选池构造

每个 test target 构造候选池 = `[target] + 99` 个全局随机 negative（从 questions.csv 全量池采、
`≠ target`、不过滤是否出现在历史中，固定 seed）。

- **理由**：与 data 层负采样语义一致（不过滤历史），但池大小为 99（spec 的 1:99）。

### D4. 指标实现（rank-based）

对每个 test 样本，把候选池 100 个候选按 score 降序排名，记 positive 的 1-based rank `r`：

```
HR@k  = mean(r ≤ k)
NDCG@k = mean(1/log2(r+1) if r ≤ k else 0)     # 单 positive 的二元相关
MRR   = mean(1/r)
AUC   = mean(binary_auc(100 scores, [1,0×99]))   # 复用 training 的 rank-based AUC
```

- **理由**：单 positive + 99 negative 下这些公式是标准且自洽的；AUC 复用 training 的实现避免重复。

### D5. 评分批量化

每个 test 样本构造 B=100 的 batch（同一份历史复制 100 次 + 100 个不同 candidate_qid），一次 forward
得 100 个 score。逐 test 样本循环（V1 简单实现）。

- **理由**：模型 forward 批量友好；100 个候选共享同一历史，复制历史即得 batch。
- **备选**：跨 test 样本拼大 batch。否决 —— 各样本历史长度不同，padding 复杂，V1 不必要。

### D6. 文件结构

```
src/evaluation/
  __init__.py
  split.py       # holdout 切分（respond 事件粒度）
  pool.py        # 1:99 候选池构造
  metrics.py     # HR@k / NDCG@k / MRR / AUC
  evaluator.py   # 评分 + 排名 + 聚合指标
  run_eval.py    # CLI：subset → 提取 → 切分 → 评估 → 打印指标
```

### D7. 词表一致性

question/lecture/explanation/user 词表复用 `src.training.vocab.build_vocabs` 的逻辑（question 从
contents 全量 sorted），保证 eval 与 train 的 id→index 一致。

### D8. V1 验收

`run_eval.py` 在小子集上跑通：提取 → holdout → 1:99 → 评分 → 指标，打印 HR/NDCG/MRR/AUC。
未训练模型下 HR@1≈1/100、AUC≈0.5、MRR≈0.01 属预期（随机）；验收只看「管道跑通、指标合法」。

## Risks / Trade-offs

- **[R1] 重读日志 I/O** → 复用 subset 抽子集，V1 冒烟小规模；全量放服务器。
- **[R2] 未训练模型指标≈随机** → 明确为预期；指标合法性（有限、∈[0,1]）才是验收点。
- **[R3] vocab 一致性** → D7 复用同一 build_vocabs 逻辑，question 全量 sorted 保证一致。
- **[R4] 逐样本 B=100 forward 慢** → V1 简单实现；后续实验可按历史长度分桶批量优化。

## Open Questions

- **[O1] 是否持久化 split 清单**（train/test respond 事件列表）供训练复用：V1 不落盘，
  后续正式实验训练需用时间序 train 集时再定。
- **[O2] 指标显著性/多次评估**：后续实验阶段再考虑。
- **[O3] 归档策略**：与前三个 change 相同，主 spec 已存在，delta 以 ADDED 回填，归档时确认幂等。
