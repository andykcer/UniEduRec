## 1. 复用组件 vendor 与依赖

- [x] 1.1 `src/model/components.py` vendor `MultiheadAttention` / `CrossAttention` / `TransformerEncoder`（剥离 RoPE，保留 SDPA + gating + nan_to_num）
- [x] 1.2 声明 torch 依赖，确认可复现环境

## 2. Tokenization / Embeddings

- [x] 2.1 `src/model/embeddings.py` 建 question/lecture/explanation/user/correctness/domain 与三张独立 position 表
- [x] 2.2 实现各 domain token 组合（Q: qid+correct+domain+pos；L: lid+domain+pos；E: eid+domain+pos；user: uid）

## 3. Unified Backbone

- [x] 3.1 `src/model/backbone.py` `[user]+[Q]+[L]+[E]` 拼接 + 统一 padding mask + 2 层 TransformerEncoder + 段切回 H_user/H_Q/H_L/H_E

## 4. Readout 与 Scoring

- [x] 4.1 `src/model/readout.py` candidate-aware query（`MLP_X(concat(candidate_emb, H_user))`，参数不共享）
- [x] 4.2 CrossAttention readout + 空序列显式 zeros（跳过 cross-attn，不靠 residual）
- [x] 4.3 评分头 `concat(candidate_emb, h_Q, h_L, h_E) → MLP → logit`

## 5. 模型组装与开关

- [x] 5.1 `src/model/uniedurec.py` 组装 `UniEduRecModel` + 定义 forward 输入契约
- [x] 5.2 `ModelConfig` 实验开关（enable_domains/query_mode/query_conditioning），非默认分支 raise NotImplementedError

## 6. 验证

- [x] 6.1 单测：synthetic batch forward 输出 shape 正确、无 NaN，backward 产生梯度
- [x] 6.2 单测：L/E 空序列不报错且 h_*=zeros、candidate 不含 correctness/domain/pos、历史与 candidate 共享 question 表、非默认开关抛错
