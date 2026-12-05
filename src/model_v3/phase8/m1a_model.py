"""M1a: UniEduRec + Video Course / Problem Exercise / target-relative-age."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..uniedurec import UniEduRecConfig, UniEduRecModel


class UniEduRecM1aModel(UniEduRecModel):
    def __init__(self, n_items: int, n_users: int, cfg: UniEduRecConfig,
                 video_course_idx: torch.Tensor, problem_exercise_idx: torch.Tensor,
                 n_courses: int, n_exercises: int, side_dim: int = 32,
                 n_age_buckets: int = 10):
        super().__init__(n_items, n_users, cfg)
        self.register_buffer("video_course_idx", video_course_idx.long())
        self.register_buffer("problem_exercise_idx", problem_exercise_idx.long())
        self.course_emb = nn.Embedding(n_courses + 1, side_dim, padding_idx=0)
        self.exercise_emb = nn.Embedding(n_exercises + 1, side_dim, padding_idx=0)
        nn.init.normal_(self.course_emb.weight, std=0.02)
        nn.init.normal_(self.exercise_emb.weight, std=0.02)
        with torch.no_grad():
            self.course_emb.weight[0].zero_()
            self.exercise_emb.weight[0].zero_()
        self.course_proj = nn.Linear(side_dim, cfg.d, bias=False)
        self.exercise_proj = nn.Linear(side_dim, cfg.d, bias=False)
        self.age_emb = nn.Embedding(n_age_buckets, cfg.d, padding_idx=0)
        nn.init.normal_(self.age_emb.weight, std=0.02)
        with torch.no_grad():
            self.age_emb.weight[0].zero_()

    def resource_representation(self, items, types):
        base = self.item_emb(items)
        ci = self.video_course_idx[items]
        ei = self.problem_exercise_idx[items]
        t = types.long()
        cm = (t == 0) & (ci > 0)
        pm = (t == 1) & (ei > 0)
        if cm.any():
            base = base + self.course_proj(self.course_emb(ci)) * cm.unsqueeze(-1)
        if pm.any():
            base = base + self.exercise_proj(self.exercise_emb(ei)) * pm.unsqueeze(-1)
        return base

    def _encode_side(self, items, types, mask, age, pos_emb, encoder):
        B, L = items.shape
        valid_lengths = mask.long().sum(dim=1)
        empty = valid_lengths == 0
        if empty.any():
            mask = mask.clone(); mask[empty, 0] = True
        pos_ids = torch.arange(L, device=items.device).unsqueeze(0).expand(B, L)
        x = (self.resource_representation(items, types)
             + self.age_emb(age) + self.type_emb(types.long()) + pos_emb(pos_ids))
        h = encoder(x, src_key_padding_mask=~mask)
        if empty.any():
            h = h.clone(); h[empty] = 0.0
        return h, mask, empty

    def encode_streams(self, v_items, v_types, v_mask, v_age,
                       p_items, p_types, p_mask, p_age):
        H_v = self._encode_side(v_items, v_types, v_mask, v_age, self.v_pos, self.v_encoder)
        H_p = self._encode_side(p_items, p_types, p_mask, p_age, self.p_pos, self.p_encoder)
        return H_v + H_p

    def score_candidates(self, user_idx, v_items, v_types, v_mask, v_age,
                         p_items, p_types, p_mask, p_age, cand_items, cand_types):
        H_v, mv, ev, H_p, mp, ep = self.encode_streams(
            v_items, v_types, v_mask, v_age, p_items, p_types, p_mask, p_age)
        e_r = self.resource_representation(cand_items, cand_types) + self.type_emb(cand_types.long())
        q_r = self.query_proj(e_r)
        h_v = self._cross(q_r, H_v, mv, ev)
        h_p = self._cross(q_r, H_p, mp, ep)
        B, K, d = e_r.shape
        z_u = self.user_emb(user_idx).unsqueeze(1).expand(B, K, d)
        z_r = self.fusion(torch.cat([e_r, z_u, h_v, h_p], dim=-1))
        return self.score_head(z_r).squeeze(-1)
