"""Phase 8D feature-switch model: side and target-relative-age are real switches."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from ..uniedurec import UniEduRecConfig, UniEduRecModel


@dataclass
class FeatureConfig:
    use_side: bool
    use_age: bool = False
    use_video_time: bool | None = None
    use_problem_time: bool | None = None

    def __post_init__(self):
        # Backward compatibility with Phase 8D checkpoints: the legacy
        # use_age flag enabled the same target-relative-age feature on BOTH
        # history streams.
        if self.use_video_time is None:
            self.use_video_time = bool(self.use_age)
        if self.use_problem_time is None:
            self.use_problem_time = bool(self.use_age)


class FlexUniEduRecModel(UniEduRecModel):
    """UniEduRec with optional Course/Exercise and target-relative-age embeds.

    Feature flags are structural: disabled features have no embeddings and no
    representation path. No post-hoc masking is used.
    """

    def __init__(self, n_items: int, n_users: int, cfg: UniEduRecConfig,
                 feature: FeatureConfig,
                 video_course_idx=None, problem_exercise_idx=None,
                 n_courses: int = 0, n_exercises: int = 0,
                 side_dim: int = 32, n_age_buckets: int = 10,
                 extra_seed: int = 0):
        super().__init__(n_items, n_users, cfg)
        self.use_side = bool(feature.use_side)
        self.use_video_time = bool(feature.use_video_time)
        self.use_problem_time = bool(feature.use_problem_time)
        # Legacy alias: "age" is enabled on at least one history stream.
        self.use_age = self.use_video_time or self.use_problem_time
        self.n_courses = int(n_courses)
        self.n_exercises = int(n_exercises)
        self.side_dim = int(side_dim)
        self.n_age_buckets = int(n_age_buckets)
        gen = torch.Generator(device="cpu"); gen.manual_seed(int(extra_seed) + 100003)
        if self.use_side:
            if video_course_idx is None or problem_exercise_idx is None:
                raise ValueError("side enabled but side indices missing")
            self.register_buffer("video_course_idx", video_course_idx.long())
            self.register_buffer("problem_exercise_idx", problem_exercise_idx.long())
            self.course_emb = nn.Embedding(self.n_courses + 1, self.side_dim, padding_idx=0)
            self.exercise_emb = nn.Embedding(self.n_exercises + 1, self.side_dim, padding_idx=0)
            with torch.no_grad():
                self.course_emb.weight.normal_(0, 0.02, generator=gen)
                self.exercise_emb.weight.normal_(0, 0.02, generator=gen)
                self.course_emb.weight[0].zero_(); self.exercise_emb.weight[0].zero_()
            self.course_proj = nn.Linear(self.side_dim, cfg.d, bias=False)
            self.exercise_proj = nn.Linear(self.side_dim, cfg.d, bias=False)
        if self.use_video_time or self.use_problem_time:
            self.age_emb = nn.Embedding(self.n_age_buckets, cfg.d, padding_idx=0)
            with torch.no_grad():
                self.age_emb.weight.normal_(0, 0.02, generator=gen)
                self.age_emb.weight[0].zero_()

    def extra_parameter_names(self):
        names = []
        if self.use_side:
            names += ["course_emb.weight", "exercise_emb.weight",
                      "course_proj.weight", "exercise_proj.weight",
                      "video_course_idx", "problem_exercise_idx"]
        if self.use_video_time or self.use_problem_time:
            names += ["age_emb.weight"]
        return names

    def resource_representation(self, items, types):
        base = self.item_emb(items)
        if not self.use_side:
            return base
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

    def _encode_side(self, items, types, mask, age, pos_emb, encoder, use_time):
        B, L = items.shape
        valid_lengths = mask.long().sum(dim=1)
        empty = valid_lengths == 0
        if empty.any():
            mask = mask.clone(); mask[empty, 0] = True
        pos_ids = torch.arange(L, device=items.device).unsqueeze(0).expand(B, L)
        x = self.resource_representation(items, types) + self.type_emb(types.long()) + pos_emb(pos_ids)
        if use_time:
            x = x + self.age_emb(age)
        h = encoder(x, src_key_padding_mask=~mask)
        if empty.any():
            h = h.clone(); h[empty] = 0.0
        return h, mask, empty

    def encode_streams(self, v_items, v_types, v_mask, v_age,
                       p_items, p_types, p_mask, p_age):
        H_v = self._encode_side(v_items, v_types, v_mask, v_age, self.v_pos,
                                self.v_encoder, self.use_video_time)
        H_p = self._encode_side(p_items, p_types, p_mask, p_age, self.p_pos,
                                self.p_encoder, self.use_problem_time)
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
