"""Course-enhanced UniEduRec: e_v = e_v_ID + alpha * e_course(v).

Only Video item representations change. Problem representations and all other
structure are inherited unchanged from UniEduRecModel.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .uniedurec import UniEduRecConfig, UniEduRecModel


class UniEduRecCourseModel(UniEduRecModel):
    def __init__(self, n_items: int, n_users: int, cfg: UniEduRecConfig,
                 course_idx: torch.Tensor, n_courses: int, alpha: float = 0.1):
        super().__init__(n_items, n_users, cfg)
        self.register_buffer("course_idx", course_idx.long())
        self.course_emb = nn.Embedding(n_courses + 1, cfg.d, padding_idx=0)
        nn.init.zeros_(self.course_emb.weight)
        self.n_courses = int(n_courses)
        self.alpha = float(alpha)

    def item_representation(self, items, types):
        base = self.item_emb(items)
        ci = self.course_idx[items]
        mask = (types.long() == 0) & (ci > 0)
        if mask.any():
            add = self.course_emb(ci) * self.alpha
            base = base + add * mask.unsqueeze(-1).to(base.dtype)
        return base
