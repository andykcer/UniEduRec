"""Candidate-aware sequence-specific query + CrossAttention readout + 评分头。"""
import torch
import torch.nn as nn

from .components import CrossAttention


class CandidateAwareQuery(nn.Module):
    """q_X = MLP_X(concat(candidate_emb, H_user))，Q/L/E 三套参数不共享。"""

    def __init__(self, d_model):
        super().__init__()
        self.mlp_q = self._mlp(d_model)
        self.mlp_l = self._mlp(d_model)
        self.mlp_e = self._mlp(d_model)

    @staticmethod
    def _mlp(d_model):
        return nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, candidate_emb, h_user):
        """candidate_emb/h_user: (B,d)。返回 q_q/q_l/q_e，各 (B,1,d)。"""
        inp = torch.cat([candidate_emb, h_user], dim=-1)  # (B, 2d)
        return self.mlp_q(inp).unsqueeze(1), self.mlp_l(inp).unsqueeze(1), self.mlp_e(inp).unsqueeze(1)


class SequenceReadout(nn.Module):
    """对每条序列做 cross-attention；空序列显式返回 zeros（不依赖 residual 兜底）。"""

    def __init__(self, d_model, num_heads=4):
        super().__init__()
        self.ca_q = CrossAttention(d_model, num_heads)
        self.ca_l = CrossAttention(d_model, num_heads)
        self.ca_e = CrossAttention(d_model, num_heads)

    def forward(self, q_q, q_l, q_e, h_q, h_l, h_e, q_len, l_len, e_len):
        hq = self._readout(self.ca_q, q_q, h_q, q_len)
        hl = self._readout(self.ca_l, q_l, h_l, l_len)
        he = self._readout(self.ca_e, q_e, h_e, e_len)
        return hq, hl, he

    def _readout(self, ca, query, h_x, lengths):
        """query:(B,1,d)；h_x:(B,L,d)；lengths:(B,)。返回 (B,d)，空序列样本为全零。"""
        B = query.shape[0]
        d = query.shape[-1]
        device = query.device
        L = h_x.shape[1]

        nonempty = lengths > 0  # (B,)
        if not nonempty.any():
            # 整批全空 → 直接 zeros，跳过 cross-attention
            return torch.zeros(B, d, device=device)

        pad = torch.arange(L, device=device).unsqueeze(0) >= lengths.unsqueeze(1)  # (B,L)，True=pad
        out = ca(query=query, key_value=h_x, key_padding_mask=pad).squeeze(1)  # (B,d)
        # 显式清零空序列样本（覆盖 CrossAttention 的 residual 兜底）
        out = out * nonempty.unsqueeze(-1).to(out.dtype)
        return out


class ScoringHead(nn.Module):
    """h = concat(candidate_emb, h_Q, h_L, h_E) → MLP → logit。"""

    def __init__(self, d_model):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(4 * d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, candidate_emb, h_q, h_l, h_e):
        h = torch.cat([candidate_emb, h_q, h_l, h_e], dim=-1)  # (B, 4d)
        return self.mlp(h)  # (B, 1)
