"""Scorer for arbitrary per-target candidate sets (Phase 8C)."""
from __future__ import annotations

import numpy as np
import torch

from ...baselines.sequence_models import _dual_seq
from ...baselines.training_data import typed_key
from .side_features import dual_seq_m1a


class MatchedScorer:
    """M0 or M1a scorer over per-target candidate lists.

    targets: list of dicts with user_id/event_idx.
    cand_lists: list of lists [(item_key, item_type), ...]; positive is first.
    """

    def __init__(self, model, key2idx, events, user2idx, device, max_len=50, kind="m1a"):
        self.model = model; self.key2idx = key2idx; self.events = events
        self.user2idx = user2idx; self.device = device; self.L = max_len
        self.kind = kind
        self.model.eval()

    def score_targets(self, targets, cand_lists, batch_size=128):
        assert len(targets) == len(cand_lists)
        scores = [None] * len(targets)
        groups = {}
        for i, c in enumerate(cand_lists):
            groups.setdefault(len(c), []).append(i)
        for C, ids in groups.items():
            bs = max(1, min(batch_size, 32768 // max(1, C)))
            for start in range(0, len(ids), bs):
                sel = ids[start:start + bs]
                B = len(sel)
                vi = np.zeros((B, self.L), dtype=np.int64)
                vt = np.zeros((B, self.L), dtype=np.int64)
                vm = np.zeros((B, self.L), dtype=bool)
                va = np.zeros((B, self.L), dtype=np.int64)
                pi = np.zeros((B, self.L), dtype=np.int64)
                pt = np.zeros((B, self.L), dtype=np.int64)
                pm = np.zeros((B, self.L), dtype=bool)
                pa = np.zeros((B, self.L), dtype=np.int64)
                uidx = np.zeros(B, dtype=np.int64)
                ci = np.zeros((B, C), dtype=np.int64)
                ct = np.zeros((B, C), dtype=np.int64)
                for b, i in enumerate(sel):
                    t = targets[i]; u = t["user_id"]; e = int(t["event_idx"])
                    uidx[b] = self.user2idx.get(u, 0)
                    ev = self.events.get(u)
                    if ev is not None:
                        if self.kind == "m1a":
                            target_epoch = float(ev[4][e])
                            (a, b1, m1, a1), (c, d1, m2, a2) = dual_seq_m1a(ev, e, target_epoch, self.L)
                        else:
                            (a, b1, m1), (c, d1, m2) = _dual_seq(ev, e, self.L)
                            a1 = np.zeros(self.L, dtype=np.int64); a2 = np.zeros(self.L, dtype=np.int64)
                        vi[b] = a; vt[b] = b1; vm[b] = m1; va[b] = a1
                        pi[b] = c; pt[b] = d1; pm[b] = m2; pa[b] = a2
                    for j, (item, typ) in enumerate(cand_lists[i]):
                        ci[b, j] = self.key2idx.get(typed_key(str(item), int(typ)), 0)
                        ct[b, j] = int(typ)
                with torch.no_grad():
                    if self.kind == "m1a":
                        s = self.model.score_candidates(
                            torch.from_numpy(uidx).to(self.device),
                            torch.from_numpy(vi).to(self.device), torch.from_numpy(vt).to(self.device),
                            torch.from_numpy(vm).to(self.device), torch.from_numpy(va).to(self.device),
                            torch.from_numpy(pi).to(self.device), torch.from_numpy(pt).to(self.device),
                            torch.from_numpy(pm).to(self.device), torch.from_numpy(pa).to(self.device),
                            torch.from_numpy(ci).to(self.device), torch.from_numpy(ct).to(self.device),
                        ).cpu().numpy()
                    else:
                        s = self.model.score_candidates(
                            torch.from_numpy(uidx).to(self.device),
                            torch.from_numpy(vi).to(self.device), torch.from_numpy(vt).to(self.device),
                            torch.from_numpy(vm).to(self.device),
                            torch.from_numpy(pi).to(self.device), torch.from_numpy(pt).to(self.device),
                            torch.from_numpy(pm).to(self.device),
                            torch.from_numpy(ci).to(self.device), torch.from_numpy(ct).to(self.device),
                        ).cpu().numpy()
                for b, i in enumerate(sel):
                    scores[i] = s[b, :len(cand_lists[i])]
        return scores
