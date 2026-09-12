## Why

第二块地基：UniEduRec V1 的模型架构。数据层（kt3-data-processing）已能产出行式 Parquet 样本，
现在需要一个模型把 Q/L/E 三序列 + user context 统一编码、用 candidate-aware 的 sequence-specific
query 检索证据、输出候选评分。V1 只要求信息流正确（forward + backward 跑通），不追求推荐效果、不调参。

## What Changes

- 新建 `src/model/` 包，实现 UniEduRec V1 模型（nn.Module）。
- 复用（vendor）TAAC_Baseline 的 MHA / FFN / CrossAttention 基础组件，剥离 RoPE（V1 不用）。
- Tokenization：Q/L/E/user 各 domain token + 各自独立 position embedding；历史 Q 与 candidate 共享 question embedding 表。
- Unified backbone：`[user]+[Q]+[L]+[E]` 拼接 → 2 层共享 TransformerEncoder（双向 attention、非 causal、无 RoPE）。
- Candidate-aware sequence-specific query + 空序列显式 zeros + 评分头。
- 预留实验开关接口（enable_domains / query_mode / query_conditioning），V1 仅实现默认分支。

## Capabilities

### New Capabilities

- `uniedurec-model`: UniEduRec V1 模型架构契约（tokenization / backbone / readout / scoring / 开关）。
  （注：requirements 已在 `openspec/specs/uniedurec-model/spec.md` 完整定义并拍板；
  delta 以 ADDED 形式回填，保持 change 自包含。）

### Modified Capabilities

（无 —— 本 change 不改变任何已拍板 requirement 的语义，纯实现落地。）

## Impact

- 新增 `src/model/` 包 + `tests/`，引入依赖 torch。
- 复用（vendor）`E:\TAAC\TAAC_Baseline\model.py` 的 MHA/FFN/CrossAttention/TransformerEncoder。
- 定义 forward 输入契约（padded ids + valid lengths + candidate_qid），供 uniedurec-training 的 dataset 实现。
- 不触碰 `src/data/` 与 training/evaluation 的代码。
