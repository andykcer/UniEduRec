"""UniEduRec V1 模型组装 + forward 契约 + ModelConfig。"""
from dataclasses import dataclass

import torch.nn as nn

from .backbone import UnifiedBackbone
from .embeddings import UniEduRecEmbeddings
from .readout import CandidateAwareQuery, ScoringHead, SequenceReadout


@dataclass
class ModelConfig:
    d_model: int = 64
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.0
    max_len: int = 512
    enable_domains: tuple = ("Q", "L", "E")       # Q1 序列消融
    query_mode: str = "seq_specific"              # Q2 ∈ {pool, seq_specific}
    query_conditioning: str = "candidate"         # Q3 ∈ {global, candidate}


class UniEduRecModel(nn.Module):
    def __init__(self, num_questions, num_lectures, num_explanations, num_users, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        self._validate_config(self.config)
        d = self.config.d_model

        self.embeddings = UniEduRecEmbeddings(
            num_questions, num_lectures, num_explanations, num_users,
            d_model=d, max_len=self.config.max_len,
        )
        self.backbone = UnifiedBackbone(d, self.config.num_layers, self.config.num_heads, self.config.dropout)
        self.query = CandidateAwareQuery(d)
        self.readout = SequenceReadout(d, self.config.num_heads)
        self.head = ScoringHead(d)

    @staticmethod
    def _validate_config(config):
        if tuple(config.enable_domains) != ("Q", "L", "E"):
            raise NotImplementedError("V1 仅实现 enable_domains=('Q','L','E')")
        if config.query_mode != "seq_specific":
            raise NotImplementedError("V1 仅实现 query_mode='seq_specific'")
        if config.query_conditioning != "candidate":
            raise NotImplementedError("V1 仅实现 query_conditioning='candidate'")

    def forward(self, user_id, q_ids, q_correct, l_ids, e_ids, candidate_qid,
                q_len, l_len, e_len):
        """forward 输入契约（pad index 统一 0，id 从 1 起由 training 的 vocab 保证）：

        - user_id (B,)；candidate_qid (B,)；
        - q_ids/q_correct (B, Lq)、l_ids (B, Ll)、e_ids (B, Le) 已 pad 到各自 batch max；
        - q_len/l_len/e_len (B,) 为各序列 valid 长度（≥0，0 表示空序列）。

        返回 (B, 1) logit（接 BCEWithLogits）。
        """
        ctx, q_tok, l_tok, e_tok = self.embeddings.tokenize(
            q_ids, q_correct, l_ids, e_ids, user_id, q_len, l_len, e_len)
        h_user, h_q, h_l, h_e = self.backbone(ctx, q_tok, l_tok, e_tok, q_len, l_len, e_len)

        # candidate：与历史 Q 共享 question_emb 表，但不叠 correctness/domain/position
        candidate_emb = self.embeddings.question_emb(candidate_qid)  # (B, d)

        q_q, q_l, q_e = self.query(candidate_emb, h_user)
        h_q_r, h_l_r, h_e_r = self.readout(q_q, q_l, q_e, h_q, h_l, h_e, q_len, l_len, e_len)

        score = self.head(candidate_emb, h_q_r, h_l_r, h_e_r)  # (B, 1)
        return score
