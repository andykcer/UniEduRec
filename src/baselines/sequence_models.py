"""SASRec and Dual-stream baselines on the unified Video+Problem space.

Both consume the audited Phase 4 training pairs and the type-qualified global
item ID map. Evaluation uses the frozen Phase 3 1:99 samples.

SASRec: one unified chronological sequence + item/type embeddings + causal
self-attention; candidate score = last hidden dot candidate representation.

Dual-stream: independent Video and Problem encoders, fused history
representation, then candidate scoring. It deliberately does NOT use
candidate-aware multi-query (that is the UniEduRec method).
"""
from __future__ import annotations

import collections
import json
import math
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from .training_data import typed_key


@dataclass
class SeqConfig:
    d: int = 64
    layers: int = 2
    heads: int = 4
    max_len: int = 50
    epochs: int = 2
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-6
    seed: int = 2026
    max_train_records: int = 300_000


def _causal_mask(L: int, device) -> torch.Tensor:
    return torch.triu(torch.ones(L, L, dtype=torch.bool, device=device), diagonal=1)


def _pool_last(hidden, valid_lengths):
    """Gather the last valid hidden; empty rows become zeros."""
    last = (valid_lengths - 1).clamp(min=0)
    out = hidden[torch.arange(hidden.size(0), device=hidden.device), last].clone()
    out[valid_lengths == 0] = 0.0
    return out


def _pad_seq(seq: list[int], types: list[int], L: int):
    n = len(seq)
    if n >= L:
        seq, types = seq[-L:], types[-L:]
        n = L
    # right padding: valid tokens first, then padding
    items = list(seq) + [0] * (L - n)
    tps = list(types) + [0] * (L - n)
    mask = [True] * n + [False] * (L - n)
    return items, tps, mask


class SASRecModel(nn.Module):
    def __init__(self, n_items: int, cfg: SeqConfig):
        super().__init__()
        self.cfg = cfg
        self.item_emb = nn.Embedding(n_items, cfg.d, padding_idx=0)
        self.type_emb = nn.Embedding(2, cfg.d)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d)
        self.item_bias = nn.Embedding(n_items, 1)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.type_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        nn.init.zeros_(self.item_bias.weight)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d, nhead=cfg.heads, dim_feedforward=4 * cfg.d,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.layers)

    def encode(self, items, types, mask):
        B, L = items.shape
        valid_lengths = mask.long().sum(dim=1)
        empty = valid_lengths == 0
        if empty.any():
            mask = mask.clone(); mask[empty, 0] = True  # dummy token avoids all-masked queries
        pos_ids = torch.arange(L, device=items.device).unsqueeze(0).expand(B, L)
        x = self.item_emb(items) + self.type_emb(types) + self.pos_emb(pos_ids)
        x = self.encoder(x, mask=_causal_mask(L, items.device),
                         src_key_padding_mask=~mask)
        return _pool_last(x, valid_lengths)

    def score_candidates(self, hidden, cand_items, cand_types):
        # hidden: (N,d), candidates: (N,K)
        rep = self.item_emb(cand_items) + self.type_emb(cand_types.long())
        return (hidden.unsqueeze(1) * rep).sum(-1) + self.item_bias(cand_items).squeeze(-1)


class DualStreamModel(nn.Module):
    def __init__(self, n_items: int, cfg: SeqConfig):
        super().__init__()
        self.cfg = cfg
        self.item_emb = nn.Embedding(n_items, cfg.d, padding_idx=0)
        self.type_emb = nn.Embedding(2, cfg.d)
        self.v_pos = nn.Embedding(cfg.max_len, cfg.d)
        self.p_pos = nn.Embedding(cfg.max_len, cfg.d)
        self.item_bias = nn.Embedding(n_items, 1)
        for e in (self.item_emb, self.type_emb, self.v_pos, self.p_pos):
            nn.init.normal_(e.weight, std=0.02)
        nn.init.zeros_(self.item_bias.weight)
        mk = lambda: nn.TransformerEncoder(
            nn.TransformerEncoderLayer(cfg.d, cfg.heads, 4 * cfg.d, 0.0,
                                       activation="gelu", batch_first=True,
                                       norm_first=True),
            num_layers=cfg.layers,
        )
        self.v_encoder = mk()
        self.p_encoder = mk()
        self.fuse = nn.Sequential(nn.Linear(2 * cfg.d, cfg.d), nn.GELU(), nn.Linear(cfg.d, cfg.d))
        self.score_head = nn.Sequential(nn.Linear(2 * cfg.d, cfg.d), nn.GELU(), nn.Linear(cfg.d, 1))

    def _encode(self, items, types, mask, pos_emb, encoder):
        B, L = items.shape
        valid_lengths = mask.long().sum(dim=1)
        empty = valid_lengths == 0
        if empty.any():
            mask = mask.clone(); mask[empty, 0] = True
        pos_ids = torch.arange(L, device=items.device).unsqueeze(0).expand(B, L)
        x = self.item_emb(items) + self.type_emb(types) + pos_emb(pos_ids)
        x = encoder(x, mask=_causal_mask(L, items.device),
                    src_key_padding_mask=~mask)
        return _pool_last(x, valid_lengths)

    def encode(self, v_items, v_types, v_mask, p_items, p_types, p_mask):
        hv = self._encode(v_items, v_types, v_mask, self.v_pos, self.v_encoder)
        hp = self._encode(p_items, p_types, p_mask, self.p_pos, self.p_encoder)
        return self.fuse(torch.cat([hv, hp], dim=-1))

    def score_candidates(self, hidden, cand_items, cand_types):
        rep = self.item_emb(cand_items) + self.type_emb(cand_types.long())
        B, K, d = rep.shape
        h = hidden.unsqueeze(1).expand(B, K, d)
        return self.score_head(torch.cat([h, rep], dim=-1)).squeeze(-1) + \
            self.item_bias(cand_items).squeeze(-1)


def load_id_maps(root: Path):
    items = pq.read_table(root / "phase4" / "id_map_items.parquet").to_pylist()
    key2idx = {r["item_key"]: int(r["item_idx"]) for r in items}
    idx_type = np.zeros(len(items), dtype=np.int8)
    for r in items:
        idx_type[int(r["item_idx"])] = int(r["item_type"])
    return key2idx, idx_type, len(items)


def load_events(root: Path, key2idx) -> dict:
    """user_id -> (item_idx int32, type int8, event_idx int32), event_idx order."""
    out = {}
    cur_uid = None
    items, types, eidxs = [], [], []
    pf = pq.ParquetFile(root / "phase2" / "events_s0.parquet")

    def flush(uid):
        if uid is None:
            return
        out[uid] = (np.asarray(items, dtype=np.int32),
                    np.asarray(types, dtype=np.int8),
                    np.asarray(eidxs, dtype=np.int32))

    for batch in pf.iter_batches(batch_size=200_000,
                                 columns=["user_id", "event_idx", "event_type", "item_id"]):
        d = batch.to_pydict()
        for i in range(len(d["user_id"])):
            uid = d["user_id"][i]
            if uid != cur_uid:
                flush(cur_uid)
                cur_uid = uid
                items, types, eidxs = [], [], []
            typ = int(d["event_type"][i])
            k = typed_key(d["item_id"][i], typ)
            items.append(key2idx.get(k, 0))
            types.append(typ)
            eidxs.append(int(d["event_idx"][i]))
    flush(cur_uid)
    return out


def load_pairs(root: Path, key2idx):
    t = pq.read_table(root / "phase4" / "training_pairs.parquet")
    d = t.to_pydict()
    pos = np.asarray([key2idx.get(k, 0) for k in d["positive_key"]], dtype=np.int64)
    pos_t = np.asarray(d["positive_type"], dtype=np.int8)
    neg = np.asarray([[key2idx.get(k, 0) for k in row] for row in d["negative_keys"]], dtype=np.int64)
    neg_t = np.asarray(d["negative_types"], dtype=np.int8)
    eidx = np.asarray(d["event_idx"], dtype=np.int32)
    uids = d["user_id"]
    return uids, eidx, pos, pos_t, neg, neg_t


def _unified_seq(events, target_idx, L):
    items, types, eidx = events
    n = int(np.searchsorted(eidx, target_idx, side="left"))
    return _pad_seq(items[:n].tolist(), types[:n].tolist(), L)


def _dual_seq(events, target_idx, L):
    items, types, eidx = events
    n = int(np.searchsorted(eidx, target_idx, side="left"))
    it = items[:n]; ty = types[:n]
    v_items = it[ty == 0].tolist(); v_types = [0] * int((ty == 0).sum())
    p_items = it[ty == 1].tolist(); p_types = [1] * int((ty == 1).sum())
    return _pad_seq(v_items, v_types, L), _pad_seq(p_items, p_types, L)


def train_model(root: Path, out_dir: Path, kind: str, cfg: SeqConfig | None = None) -> dict:
    cfg = cfg or SeqConfig()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed); random.seed(cfg.seed)
    key2idx, idx_type, n_items = load_id_maps(root)
    events = load_events(root, key2idx)
    uids, eidx, pos, pos_types, neg, neg_t = load_pairs(root, key2idx)

    n = len(uids)
    if cfg.max_train_records and n > cfg.max_train_records:
        rng = np.random.RandomState(cfg.seed)
        sel = rng.choice(n, cfg.max_train_records, replace=False)
        uids = [uids[i] for i in sel]; eidx = eidx[sel]; pos = pos[sel]
        pos_types = pos_types[sel]; neg = neg[sel]; neg_t = neg_t[sel]
        n = len(uids)
    print(f"[{kind}] train records={n:,} items={n_items:,}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = (SASRecModel if kind == "sasrec" else DualStreamModel)(n_items, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    L = cfg.max_len
    stats = {"records": int(n), "device": str(device), "config": asdict(cfg)}
    t0 = time.time()
    for epoch in range(cfg.epochs):
        order = np.random.RandomState(cfg.seed + epoch).permutation(n)
        total = 0.0; steps = 0
        for start in range(0, n, cfg.batch_size):
            idxs = order[start:start + cfg.batch_size]
            B = len(idxs)
            v_items = np.zeros((B, L), dtype=np.int64)
            v_types = np.zeros((B, L), dtype=np.int64)
            v_mask = np.zeros((B, L), dtype=bool)
            p_items = np.zeros((B, L), dtype=np.int64)
            p_types = np.zeros((B, L), dtype=np.int64)
            p_mask = np.zeros((B, L), dtype=bool)
            for b, j in enumerate(idxs):
                ev = events.get(uids[j])
                if ev is None:
                    continue
                if kind == "sasrec":
                    it, ty, m = _unified_seq(ev, int(eidx[j]), L)
                    v_items[b] = it; v_types[b] = ty; v_mask[b] = m
                else:
                    (vi, vt, vm), (pi, pt, pm) = _dual_seq(ev, int(eidx[j]), L)
                    v_items[b] = vi; v_types[b] = vt; v_mask[b] = vm
                    p_items[b] = pi; p_types[b] = pt; p_mask[b] = pm
            pos_idx_b = torch.from_numpy(pos[idxs]).to(device)
            pos_types_b = torch.from_numpy(pos_types[idxs]).to(device)
            neg_t_idx = torch.from_numpy(neg[idxs]).to(device)
            neg_types = torch.from_numpy(neg_t[idxs]).to(device)
            if kind == "sasrec":
                h = model.encode(torch.from_numpy(v_items).to(device),
                                 torch.from_numpy(v_types).to(device),
                                 torch.from_numpy(v_mask).to(device))
            else:
                h = model.encode(torch.from_numpy(v_items).to(device),
                                 torch.from_numpy(v_types).to(device), torch.from_numpy(v_mask).to(device),
                                 torch.from_numpy(p_items).to(device),
                                 torch.from_numpy(p_types).to(device), torch.from_numpy(p_mask).to(device))
            pos_logits = model.score_candidates(h, pos_idx_b.unsqueeze(1),
                                                pos_types_b.unsqueeze(1)).squeeze(1)
            neg_logits = model.score_candidates(h, neg_t_idx, neg_types)
            logits = torch.cat([pos_logits.unsqueeze(1), neg_logits], dim=1)
            labels = torch.zeros_like(logits); labels[:, 0] = 1.0
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item(); steps += 1
            if steps % 200 == 0:
                print(f"[{kind}] epoch={epoch+1} step={steps} loss={loss.item():.4f}", flush=True)
        stats[f"epoch_{epoch+1}_loss"] = total / max(1, steps)
        print(f"[{kind}] epoch={epoch+1} mean_loss={stats[f'epoch_{epoch+1}_loss']:.4f}", flush=True)
    stats["elapsed_seconds"] = round(time.time() - t0, 1)
    torch.save({"model": model.state_dict(), "n_items": n_items, "kind": kind,
                "config": asdict(cfg)}, out_dir / f"{kind}.pt")
    with open(out_dir / f"training_config_{kind}.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return {"model": model, "key2idx": key2idx, "events": events, "device": device,
            "config": asdict(cfg), "stats": stats}


class BaseSeqScorer:
    kind = "seq"
    dual = False

    def __init__(self, model, key2idx, events, device, max_len=50):
        self.model = model; self.key2idx = key2idx; self.events = events
        self.device = device; self.L = max_len
        self.model.eval()

    def _hidden(self, uids, eidxs):
        B = len(uids); L = self.L
        vi = np.zeros((B, L), dtype=np.int64); vt = np.zeros((B, L), dtype=np.int64)
        vm = np.zeros((B, L), dtype=bool)
        pi = np.zeros((B, L), dtype=np.int64); pt = np.zeros((B, L), dtype=np.int64)
        pm = np.zeros((B, L), dtype=bool)
        for b, (u, e) in enumerate(zip(uids, eidxs)):
            ev = self.events.get(u)
            if ev is None:
                continue
            if self.dual:
                (a, b1, m1), (c, d1, m2) = _dual_seq(ev, int(e), L)
                vi[b] = a; vt[b] = b1; vm[b] = m1
                pi[b] = c; pt[b] = d1; pm[b] = m2
            else:
                a, b1, m = _unified_seq(ev, int(e), L)
                vi[b] = a; vt[b] = b1; vm[b] = m
        with torch.no_grad():
            if self.dual:
                return self.model.encode(torch.from_numpy(vi).to(self.device),
                                         torch.from_numpy(vt).to(self.device), torch.from_numpy(vm).to(self.device),
                                         torch.from_numpy(pi).to(self.device),
                                         torch.from_numpy(pt).to(self.device), torch.from_numpy(pm).to(self.device))
            return self.model.encode(torch.from_numpy(vi).to(self.device),
                                     torch.from_numpy(vt).to(self.device), torch.from_numpy(vm).to(self.device))

    def score(self, user_ids, prev_types, event_idxs, item_ids, item_types):
        # candidates are contiguous per target; all targets have 100 candidates
        keys = list(zip(user_ids, event_idxs))
        uniq = []
        seen = set()
        for k in keys:
            if k not in seen:
                uniq.append(k); seen.add(k)
        C = len(item_ids) // len(uniq)
        hidden = self._hidden([u for u, _ in uniq], [e for _, e in uniq])
        out = np.zeros(len(item_ids), dtype=np.float64)
        for j, (u, e) in enumerate(uniq):
            lo = j * C; hi = lo + C
            cand_idx = np.asarray([self.key2idx.get(typed_key(it, int(tp)), 0)
                                   for it, tp in zip(item_ids[lo:hi], item_types[lo:hi])],
                                  dtype=np.int64)
            cand_t = np.asarray([int(x) for x in item_types[lo:hi]], dtype=np.int64)
            with torch.no_grad():
                s = self.model.score_candidates(
                    hidden[j:j+1],
                    torch.from_numpy(cand_idx).unsqueeze(0).to(self.device),
                    torch.from_numpy(cand_t).unsqueeze(0).to(self.device),
                ).squeeze(0).cpu().numpy()
            out[lo:hi] = s
        return out


class SASRecScorer(BaseSeqScorer):
    kind = "sasrec"
    dual = False


class DualStreamScorer(BaseSeqScorer):
    kind = "dualstream"
    dual = True
