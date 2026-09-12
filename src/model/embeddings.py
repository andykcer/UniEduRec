"""Embedding 表与各 domain token 组合。"""
import torch
import torch.nn as nn


class UniEduRecEmbeddings(nn.Module):
    """Q/L/E/user 各 domain 的 embedding 表 + token 组合。

    id 表（question/lecture/explanation）padding_idx=0（pad index 统一 0）。
    correctness/domain 无 padding_idx（0 是合法值：incorrect / Q）。
    position 表 index 0 保留给 padding，有效位置从 1 起计。
    """

    def __init__(self, num_questions, num_lectures, num_explanations, num_users,
                 d_model=64, max_len=512):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len

        self.question_emb = nn.Embedding(num_questions, d_model, padding_idx=0)
        self.lecture_emb = nn.Embedding(num_lectures, d_model, padding_idx=0)
        self.explanation_emb = nn.Embedding(num_explanations, d_model, padding_idx=0)
        self.user_emb = nn.Embedding(num_users, d_model)  # user 恒有效，无 padding
        self.correctness_emb = nn.Embedding(2, d_model)   # 0=incorrect, 1=correct
        self.domain_emb = nn.Embedding(3, d_model)        # 0=Q, 1=L, 2=E

        self.pos_emb_q = nn.Embedding(max_len + 1, d_model, padding_idx=0)
        self.pos_emb_l = nn.Embedding(max_len + 1, d_model, padding_idx=0)
        self.pos_emb_e = nn.Embedding(max_len + 1, d_model, padding_idx=0)

    def _valid_mask(self, lengths, L):
        """(B, L, 1) float 掩码，valid=1 / padding=0。"""
        valid = torch.arange(L, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)  # (B, L)
        return valid.unsqueeze(-1).to(torch.float32)

    def _pos_idx(self, lengths, L):
        """(B, L) 1-based 位置索引，padding → 0。"""
        arange = torch.arange(1, L + 1, device=lengths.device)  # (L,)
        valid = torch.arange(L, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)  # (B, L)
        return arange.unsqueeze(0) * valid.long()

    def tokenize(self, q_ids, q_correct, l_ids, e_ids, user_id, q_len, l_len, e_len):
        """组合各 domain token（均 pad 到各自 max），padding 位置置零。

        返回: (ctx, q_tok, l_tok, e_tok)，ctx=(B,1,d)，其余 (B,Lx,d)。
        """
        device = user_id.device
        ctx = self.user_emb(user_id).unsqueeze(1)  # (B,1,d)

        q_tok = (
            self.question_emb(q_ids)
            + self.correctness_emb(q_correct)
            + self.domain_emb(torch.tensor(0, device=device))
            + self.pos_emb_q(self._pos_idx(q_len, q_ids.shape[1]))
        ) * self._valid_mask(q_len, q_ids.shape[1])

        l_tok = (
            self.lecture_emb(l_ids)
            + self.domain_emb(torch.tensor(1, device=device))
            + self.pos_emb_l(self._pos_idx(l_len, l_ids.shape[1]))
        ) * self._valid_mask(l_len, l_ids.shape[1])

        e_tok = (
            self.explanation_emb(e_ids)
            + self.domain_emb(torch.tensor(2, device=device))
            + self.pos_emb_e(self._pos_idx(e_len, e_ids.shape[1]))
        ) * self._valid_mask(e_len, e_ids.shape[1])

        return ctx, q_tok, l_tok, e_tok
