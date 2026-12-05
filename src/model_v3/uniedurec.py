"""UniEduRec Phase 6 core model.

Dual independent history encoders + candidate-aware multi-query:

    H_V = Encoder_V(Video history)
    H_P = Encoder_P(Problem history)
    q_r = W_q e_r
    h_V^r = Attention(q_r, H_V)
    h_P^r = Attention(q_r, H_P)
    z_r = MLP([e_r, z_u, h_V^r, h_P^r])
    s(u,r) = MLP(z_r)

Every candidate (Video or Problem) queries BOTH histories. A single scoring
head is used for both resource types.
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..baselines.sequence_models import (
    _dual_seq, _pad_seq, load_events, load_id_maps, load_pairs,
)
from ..baselines.training_data import typed_key


@dataclass
class UniEduRecConfig:
    d: int = 64
    layers: int = 2
    heads: int = 4
    max_len: int = 50
    epochs: int = 2
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-6
    seed: int = 2026
    max_train_records: int = 20_000
    val_records: int = 10_000


class UniEduRecModel(nn.Module):
    def __init__(self, n_items: int, n_users: int, cfg: UniEduRecConfig):
        super().__init__()
        self.cfg = cfg
        self.item_emb = nn.Embedding(n_items, cfg.d, padding_idx=0)
        self.type_emb = nn.Embedding(2, cfg.d)
        self.user_emb = nn.Embedding(n_users, cfg.d)
        self.v_pos = nn.Embedding(cfg.max_len, cfg.d)
        self.p_pos = nn.Embedding(cfg.max_len, cfg.d)
        self.query_proj = nn.Linear(cfg.d, cfg.d)
        for e in (self.item_emb, self.type_emb, self.user_emb, self.v_pos, self.p_pos):
            nn.init.normal_(e.weight, std=0.02)
        mk = lambda: nn.TransformerEncoder(
            nn.TransformerEncoderLayer(cfg.d, cfg.heads, 4 * cfg.d, 0.0,
                                       activation="gelu", batch_first=True,
                                       norm_first=True),
            num_layers=cfg.layers,
        )
        self.v_encoder = mk()
        self.p_encoder = mk()
        self.fusion = nn.Sequential(nn.Linear(4 * cfg.d, cfg.d), nn.GELU(),
                                    nn.Linear(cfg.d, cfg.d))
        self.score_head = nn.Sequential(nn.Linear(cfg.d, cfg.d), nn.GELU(),
                                        nn.Linear(cfg.d, 1))

    def item_representation(self, items, types):
        """Hook: video history and candidates share this representation."""
        return self.item_emb(items)

    def _encode(self, items, types, mask, pos_emb, encoder):
        B, L = items.shape
        valid_lengths = mask.long().sum(dim=1)
        empty = valid_lengths == 0
        if empty.any():
            mask = mask.clone(); mask[empty, 0] = True
        pos_ids = torch.arange(L, device=items.device).unsqueeze(0).expand(B, L)
        x = self.item_representation(items, types) + self.type_emb(types) + pos_emb(pos_ids)
        # bidirectional over past history; right padding
        h = encoder(x, src_key_padding_mask=~mask)
        if empty.any():
            h = h.clone(); h[empty] = 0.0
        return h, mask, empty

    @staticmethod
    def _cross(query, keys, mask, empty):
        """Stable candidate-to-history attention. query (B,K,d), keys (B,L,d)."""
        sqrt_d = math.sqrt(query.size(-1))
        scores = torch.einsum("bkd,bld->bkl", query, keys) / sqrt_d
        scores = scores.masked_fill(~mask[:, None, :], -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0, posinf=0.0, neginf=0.0)
        out = torch.einsum("bkl,bld->bkd", attn, keys)
        if empty.any():
            out = out.clone(); out[empty] = 0.0
        return out

    def encode_streams(self, v_items, v_types, v_mask, p_items, p_types, p_mask):
        H_v, mv, ev = self._encode(v_items, v_types, v_mask, self.v_pos, self.v_encoder)
        H_p, mp, ep = self._encode(p_items, p_types, p_mask, self.p_pos, self.p_encoder)
        return H_v, mv, ev, H_p, mp, ep

    def score_candidates(self, user_idx, v_items, v_types, v_mask,
                         p_items, p_types, p_mask, cand_items, cand_types):
        H_v, mv, ev, H_p, mp, ep = self.encode_streams(
            v_items, v_types, v_mask, p_items, p_types, p_mask)
        # candidate representation
        e_r = self.item_representation(cand_items, cand_types) + self.type_emb(cand_types.long())
        q_r = self.query_proj(e_r)
        h_v = self._cross(q_r, H_v, mv, ev)
        h_p = self._cross(q_r, H_p, mp, ep)
        B, K, d = e_r.shape
        z_u = self.user_emb(user_idx).unsqueeze(1).expand(B, K, d)
        z_r = self.fusion(torch.cat([e_r, z_u, h_v, h_p], dim=-1))
        return self.score_head(z_r).squeeze(-1)


def _bpr_loss(pos, neg):
    # pos (B,1), neg (B,N)
    return -F.logsigmoid(pos - neg).mean()


def train_uniedurec(root: Path, out_dir: Path, cfg: UniEduRecConfig | None = None) -> dict:
    cfg = cfg or UniEduRecConfig()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed); random.seed(cfg.seed)
    key2idx, _, n_items = load_id_maps(root)
    events = load_events(root, key2idx)
    users_map = __import__("pyarrow.parquet", fromlist=["read_table"]).read_table(
        root / "phase4" / "id_map_users.parquet").to_pylist()
    user2idx = {r["user_id"]: int(r["user_idx"]) for r in users_map}
    n_users = len(users_map)
    uids, eidx, pos, pos_types, neg, neg_types = load_pairs(root, key2idx)

    n = len(uids)
    rng = np.random.RandomState(cfg.seed)
    sel = rng.choice(n, min(cfg.max_train_records, n), replace=False)
    uids = [uids[i] for i in sel]; eidx = eidx[sel]; pos = pos[sel]
    pos_types = pos_types[sel]; neg = neg[sel]; neg_types = neg_types[sel]
    n = len(uids)
    print(f"[uniedurec] users={n_users:,} items={n_items:,} train_records={n:,}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UniEduRecModel(n_items, n_users, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    L = cfg.max_len
    stats = {"records": int(n), "device": str(device), "config": asdict(cfg),
             "loss": "BPR over 1 positive + 4 sampled negatives"}
    t0 = time.time()
    for epoch in range(cfg.epochs):
        order = np.random.RandomState(cfg.seed + epoch).permutation(n)
        total = 0.0; steps = 0
        for start in range(0, n, cfg.batch_size):
            idxs = order[start:start + cfg.batch_size]
            B = len(idxs)
            vi = np.zeros((B, L), dtype=np.int64); vt = np.zeros((B, L), dtype=np.int64)
            vmask = np.zeros((B, L), dtype=bool)
            pi = np.zeros((B, L), dtype=np.int64); pt = np.zeros((B, L), dtype=np.int64)
            pmask = np.zeros((B, L), dtype=bool)
            for b, j in enumerate(idxs):
                ev = events.get(uids[j])
                if ev is None:
                    continue
                (a, b1, m1), (c, d1, m2) = _dual_seq(ev, int(eidx[j]), L)
                vi[b] = a; vt[b] = b1; vmask[b] = m1
                pi[b] = c; pt[b] = d1; pmask[b] = m2
            uidx = torch.tensor([user2idx[u] for u in (uids[j] for j in idxs)], device=device)
            cand_pos = torch.from_numpy(pos[idxs]).unsqueeze(1).to(device)
            cand_neg = torch.from_numpy(neg[idxs]).to(device)
            cand = torch.cat([cand_pos, cand_neg], dim=1)
            ct = torch.cat([torch.from_numpy(pos_types[idxs]).unsqueeze(1).to(device),
                            torch.from_numpy(neg_types[idxs]).to(device)], dim=1)
            scores = model.score_candidates(
                uidx,
                torch.from_numpy(vi).to(device), torch.from_numpy(vt).to(device),
                torch.from_numpy(vmask).to(device),
                torch.from_numpy(pi).to(device), torch.from_numpy(pt).to(device),
                torch.from_numpy(pmask).to(device), cand, ct)
            loss = _bpr_loss(scores[:, :1], scores[:, 1:])
            opt.zero_grad(); loss.backward()
            # NaN/Inf guard
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch+1} step {steps+1}")
            opt.step()
            total += loss.item(); steps += 1
            if steps % 50 == 0:
                print(f"[uniedurec] epoch={epoch+1} step={steps} bpr={loss.item():.4f}", flush=True)
        stats[f"epoch_{epoch+1}_loss"] = total / max(1, steps)
        print(f"[uniedurec] epoch={epoch+1} mean_bpr={stats[f'epoch_{epoch+1}_loss']:.4f}", flush=True)
    stats["elapsed_seconds"] = round(time.time() - t0, 1)
    torch.save({"model": model.state_dict(), "n_items": n_items, "n_users": n_users,
                "config": asdict(cfg), "kind": "uniedurec"}, out_dir / "uniedurec.pt")
    with open(out_dir / "training_config_uniedurec.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return {"model": model, "key2idx": key2idx, "events": events, "user2idx": user2idx,
            "device": device, "config": asdict(cfg), "stats": stats}


class UniEduRecScorer:
    name = "uniedurec"

    def __init__(self, model, key2idx, events, user2idx, device, max_len=50):
        self.model = model; self.key2idx = key2idx; self.events = events
        self.user2idx = user2idx; self.device = device; self.L = max_len
        self.model.eval()

    def score(self, user_ids, prev_types, event_idxs, item_ids, item_types):
        keys = list(zip(user_ids, event_idxs))
        uniq = []; seen = set()
        for k in keys:
            if k not in seen:
                uniq.append(k); seen.add(k)
        C = len(item_ids) // len(uniq)
        L = self.L; B = len(uniq)
        vi = np.zeros((B, L), dtype=np.int64); vt = np.zeros((B, L), dtype=np.int64)
        vmask = np.zeros((B, L), dtype=bool)
        pi = np.zeros((B, L), dtype=np.int64); pt = np.zeros((B, L), dtype=np.int64)
        pmask = np.zeros((B, L), dtype=bool)
        uidx = np.zeros(B, dtype=np.int64)
        for b, (u, e) in enumerate(uniq):
            ev = self.events.get(u)
            uidx[b] = self.user2idx.get(u, 0)
            if ev is None:
                continue
            (a, b1, m1), (c, d1, m2) = _dual_seq(ev, int(e), L)
            vi[b] = a; vt[b] = b1; vmask[b] = m1
            pi[b] = c; pt[b] = d1; pmask[b] = m2
        # all candidates (B,C) per target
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
                torch.from_numpy(vmask).to(self.device),
                torch.from_numpy(pi).to(self.device), torch.from_numpy(pt).to(self.device),
                torch.from_numpy(pmask).to(self.device),
                torch.from_numpy(cand_idx).to(self.device),
                torch.from_numpy(cand_t).to(self.device),
            ).cpu().numpy()
        return s.reshape(-1)
