## Context

- 上游：`kt3-data-processing` 已产出 `samples.parquet`（行式，含 hist_q_ids/hist_q_correct/hist_l_ids/hist_e_ids/candidate_qid/label/user_id）。
- 参考实现：`E:\TAAC\TAAC_Baseline\model.py`（PCVRHyFormer）。可复用基础组件：
  `RoPEMultiheadAttention`(L118)、`CrossAttention`(L245)、`TransformerEncoder`(L593，GELU FFN)。
  三者均在 `rope_cos/rope_sin=None` 时退化为无 RoPE，正好契合「V1 不使用 RoPE」。
- 不复用：RankMixerBlock、MultiSeqQueryGenerator、SwiGLUEncoder、LongerEncoder、GroupNSTokenizer、
  RankMixerNSTokenizer、RotaryEmbedding（RoPE 本体）。
- 上游约束（已拍板，见 `openspec/specs/uniedurec-model/spec.md`）：d_model=64、2 层、4 heads；
  三序列禁止 merge；历史 Q 与 candidate 共享 embedding；空序列显式 zeros 不靠 residual。

## Goals / Non-Goals

**Goals:**

- 纯 nn.Module 落地：tokenization → backbone → readout → scoring 的 forward 信息流正确。
- forward + backward 跑通（synthetic batch，无 NaN），backward 有梯度。
- 定义清晰的 forward 输入契约，供 training change 的 dataset 直接实现。

**Non-Goals:**

- 不做 dataset / vocab 建表 / 训练循环 / 优化器（归 uniedurec-training change）。
- 不实现 pool / global 分支（仅预留接口）。
- 不做效果调参、不追求指标。

## Decisions

### D1. 边界：本 change 只做 nn.Module

`uniedurec-model` = 模型模块 + tokenization + 单测（synthetic batch）。词表建表、Dataset、DataLoader、
优化器、训练循环全部归 `uniedurec-training`。但 **forward 输入契约在本 change 定义**，training 的 dataset 据此实现。

- **理由**：四 capability 各司其职，模型可脱离真实数据独立验证；词表大小由数据决定，模型只收参。
- **备选**：模型 change 顺带写最小 Dataset。否决 —— 会把 vocab/padding 决策提前，与 training 职责重叠。

### D2. 文件结构

```
src/model/
  __init__.py
  components.py   # vendor 自 TAAC：MultiheadAttention / CrossAttention / TransformerEncoder（剥离 RoPE）
  embeddings.py   # 各 embedding 表 + token 组合
  backbone.py     # UnifiedBackbone：拼接 + padding mask + 2 层 + 段切回
  readout.py      # candidate-aware query + CrossAttention + 空序列 zeros + 评分头
  uniedurec.py    # UniEduRecModel 组装 + forward 契约 + ModelConfig
```

### D3. 复用（vendor）策略：剥离 RoPE

vendor `RoPEMultiheadAttention`→`MultiheadAttention`、`CrossAttention`、`TransformerEncoder` 三个类，
**删除 RoPE 相关参数与分支**（`rope_cos/rope_sin` 及 `apply_rope_to_tensor` 调用），保留其核心逻辑：
多头投影/reshape、`F.scaled_dot_product_attention`、`torch.nan_to_num(nan=0)`、`W_g` sigmoid 门控、
CrossAttention 的 pre-LN residual、TransformerEncoder 的 pre-LN self-attn + GELU FFN。

- **理由**：V1 明确不用 RoPE（spec），剥离后无死代码；核心注意力逻辑仍是 TAAC 原样（复用精神）。
- **备选 A**：连同 RotaryEmbedding 一起 vendor 原样保留。否决 —— 带入 ~100 行永不调用代码。
- **备选 B**：用 `nn.TransformerEncoderLayer`。否决 —— 丢弃 TAAC 已验证的 gating/nan_to_num 细节，违背「复用」。

### D4. Tokenization 组合（逐 token embedding 求和）

```
Q token = question_emb[qid] + correctness_emb[correct] + domain_emb[Q] + pos_emb_q[1..Lq]
L token = lecture_emb[lid]  + domain_emb[L] + pos_emb_l[1..Ll]
E token = explanation_emb[eid] + domain_emb[E] + pos_emb_e[1..Le]
Context token = user_emb[uid]          （V1 context 仅 user，无 domain/pos）
```

- question_emb 表被历史 Q 与 candidate 共享（同一张表）。
- domain_emb：3 行（Q/L/E）；position 表三张独立，各 domain 位置从 1 起计（index 0 留给 padding/占位）。

### D5. Unified Backbone 拼接与 mask

```
X = [user(B,1,d) | Q(B,Lq,d) | L(B,Ll,d) | E(B,Le,d)]   → (B, 1+Lq+Ll+Le, d)
```

各序列 pad 到 batch 内该 domain 的 max；段内 padding 由 valid length 决定。构造统一 bool padding mask
（True=pad），喂给 2 层 `TransformerEncoder`（双向 self-attn，非 causal）。输出按段边界切回
`H_user(B,d)`、`H_Q(B,Lq,d)`、`H_L`、`H_E`。空段长度 0，占 0 个 token。

### D6. Candidate 表示（防泄漏）

`candidate_emb = question_emb[candidate_qid]`，**不叠加** correctness/domain/position。与历史 Q 共享表，
但二者在语义与实现上区分（历史带 side info，candidate 纯净 id embedding）。

### D7. Candidate-aware Sequence-specific Query 与 readout

```
q_X = MLP_X(concat(candidate_emb, H_user))   # X ∈ {Q,L,E}，参数不共享，(B, d)
h_X = CrossAttention_X(q_X.unsqueeze(1), H_X)  # → (B, 1, d) → (B, d)
```

`H_user` 直接作为 H_context（V1 context 仅 user，无需 mean pooling）。MLP_X：`Linear(2d→d)+ReLU+Linear(d→d)`。

**空序列显式处理**：`valid length == 0` 时 `h_X = zeros(B, d)`，**跳过 CrossAttention**，不依赖其 residual 兜底。

### D8. 评分头

```
h = concat(candidate_emb, h_Q, h_L, h_E)  → (B, 4d)
score = Linear(4d→d) + ReLU + Linear(d→1)  → (B, 1)
```

### D9. forward 输入契约

```python
def forward(self, user_id, q_ids, q_correct, l_ids, e_ids, candidate_qid,
            q_len, l_len, e_len) -> (B, 1)
```

- `user_id (B,)`；`q_ids/q_correct (B, Lq)`、`l_ids (B, Ll)`、`e_ids (B, Le)` 已 pad（pad index = 0）；
- `q_len/l_len/e_len (B,)` 为各序列 valid 长度（≥0，含 0 = 空序列）；
- `candidate_qid (B,)`；
- 输出 `(B, 1)` logit（接 BCEWithLogits）。

pad index 统一用 0，因此所有 embedding 表的 index 0 为 reserved（真实 id 从 1 起，由 training 的 vocab 保证）。

### D10. 默认配置

`ModelConfig(d_model=64, num_layers=2, num_heads=4, dropout=0.0, max_len=512)`。
max_len 为 position 表长度上限；超长序列由 training 层截断（本 change 不处理截断，仅声明 position 表容量）。

### D11. 实验开关接口

```python
@dataclass
class ModelConfig:
    enable_domains: tuple = ("Q", "L", "E")       # Q1 序列消融
    query_mode: str = "seq_specific"              # Q2 ∈ {pool, seq_specific}
    query_conditioning: str = "candidate"         # Q3 ∈ {global, candidate}
```

V1 仅实现 `("Q","L","E")` / `seq_specific` / `candidate`；其余取值 raise `NotImplementedError`，
但接口字段已存在，后续实验无需改模型主体即可扩展。

## Risks / Trade-offs

- **[R1] 空序列在 backbone 中为 0 长段** → D7 显式 zeros + 跳过 cross-attn；单测覆盖 L/E 空。
- **[R2] vendor 剥离 RoPE 后与 TAAC 原实现有偏差** → 保留 gating/SDPA/nan_to_num 核心；单测验证无 NaN。
- **[R3] `W_g` 门控为 TAAC 特有，V1 未在 spec 中提及** → 初始化 gate 偏置=1（近似恒等），对信息流无副作用；记为已知取舍。
- **[R4] padding mask 与 CrossAttention key_padding_mask 一致性** → 统一由 valid lengths 派生，单测覆盖。
- **[R5] 词表大小由数据决定** → 模型只收参，training 的 vocab 建表负责保证 index 0 reserved 且连续。

## Open Questions

- **[O1] max_len=512 是否够**：EdNet 单用户历史可能超 512；若超需截断策略（保留最近 512 还是采样），
  属 training change 的 dataset 决策，此处仅定 position 表容量。
- **[O2] `W_g` 门控是否移除**：V1 信息流优先、保留 TAAC 原样；若后续要更纯粹的 standard attention，可再开 change。
- **[O3] 归档策略**：与 kt3-data-processing 相同 —— 主 spec 已完整存在，delta 以 ADDED 回填，归档/sync 时需确认幂等。
