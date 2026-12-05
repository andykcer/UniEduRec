"""Scorer for M1a (side info + target-relative-age)."""
from __future__ import annotations

import numpy as np
import torch

from ..uniedurec import UniEduRecScorer
from ...baselines.training_data import typed_key
from .side_features import dual_seq_m1a


class M1aScorer(UniEduRecScorer):
    name = "m1a"

    def __init__(self, model, key2idx, events, user2idx, device, max_len=50, zero_age=False):
        super().__init__(model, key2idx, events, user2idx, device, max_len)
        self.zero_age = zero_age

    def score(self, user_ids, prev_types, event_idxs, item_ids, item_types):
        keys = list(zip(user_ids, event_idxs))
        uniq = []; seen = set()
        for k in keys:
            if k not in seen:
                uniq.append(k); seen.add(k)
        C = len(item_ids) // len(uniq)
        L = self.L; B = len(uniq)
        vi = np.zeros((B, L), dtype=np.int64); vt = np.zeros((B, L), dtype=np.int64)
        vmask = np.zeros((B, L), dtype=bool); va = np.zeros((B, L), dtype=np.int64)
        pi = np.zeros((B, L), dtype=np.int64); pt = np.zeros((B, L), dtype=np.int64)
        pmask = np.zeros((B, L), dtype=bool); pa = np.zeros((B, L), dtype=np.int64)
        uidx = np.zeros(B, dtype=np.int64)
        for b, (u, e) in enumerate(uniq):
            ev = self.events.get(u)
            uidx[b] = self.user2idx.get(u, 0)
            if ev is None: continue
            target_epoch = float(ev[4][int(e)])
            (a, b1, m1, a1), (c, d1, m2, a2) = dual_seq_m1a(ev, int(e), target_epoch, L)
            vi[b] = a; vt[b] = b1; vmask[b] = m1; va[b] = a1
            pi[b] = c; pt[b] = d1; pmask[b] = m2; pa[b] = a2
        if self.zero_age:
            va[:] = 0; pa[:] = 0
        cand_idx = np.zeros((B, C), dtype=np.int64)
        cand_t = np.zeros((B, C), dtype=np.int64)
        for b in range(B):
            lo = b * C; hi = lo + C
            cand_idx[b] = [self.key2idx.get(typed_key(x, int(t)), 0)
                           for x, t in zip(item_ids[lo:hi], item_types[lo:hi])]
            cand_t[b] = [int(t) for t in item_types[lo:hi]]
        with torch.no_grad():
            s = self.model.score_candidates(
                torch.from_numpy(uidx).to(self.device),
                torch.from_numpy(vi).to(self.device), torch.from_numpy(vt).to(self.device),
                torch.from_numpy(vmask).to(self.device), torch.from_numpy(va).to(self.device),
                torch.from_numpy(pi).to(self.device), torch.from_numpy(pt).to(self.device),
                torch.from_numpy(pmask).to(self.device), torch.from_numpy(pa).to(self.device),
                torch.from_numpy(cand_idx).to(self.device),
                torch.from_numpy(cand_t).to(self.device),
            ).cpu().numpy()
        return s.reshape(-1)
