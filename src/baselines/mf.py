"""Simple Matrix Factorization baseline for V3 unified ranking.

Score(u, i) = <user_emb[u], item_emb[i]> + item_bias[i]

Training pairs are sampled from S0 training events (last N train events per
user) with uniform negatives from the unified candidate pool, excluding the
user's consumed history before the event and the positive itself.
"""
from __future__ import annotations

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

from ..data_mooccubex.phase3 import sample_items
from .training_data import typed_key


@dataclass
class MFConfig:
    dim: int = 64
    epochs: int = 3
    batch_size: int = 4096
    lr: float = 1e-3
    weight_decay: float = 1e-6
    n_train_neg: int = 4
    max_pos_per_user: int = 20
    seed: int = 2026


class MFModel(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        self.item_bias = nn.Embedding(n_items, 1)
        nn.init.normal_(self.user_emb.weight, std=0.02)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, u, i):
        return (self.user_emb(u) * self.item_emb(i)).sum(dim=-1) + self.item_bias(i).squeeze(-1)


def load_vocab(root: Path):
    pool = pq.read_table(root / "phase3" / "candidate_pool.parquet",
                         columns=["item_id", "item_type"]).to_pylist()
    items = ["<unk>"] + sorted(r["item_id"] for r in pool)
    item2idx = {x: i for i, x in enumerate(items)}
    cohort = pq.read_table(root / "phase2" / "cohort.parquet",
                           columns=["user_id", "is_s0"]).to_pylist()
    users = sorted(r["user_id"] for r in cohort if r["is_s0"])
    user2idx = {x: i for i, x in enumerate(users)}
    pool_v = [r["item_id"] for r in pool if int(r["item_type"]) == 0]
    pool_p = [r["item_id"] for r in pool if int(r["item_type"]) == 1]
    return items, item2idx, users, user2idx, pool_v, pool_p


def build_training_pairs(root: Path, item2idx, user2idx, pool_v, pool_p,
                         config: MFConfig, rng: random.Random):
    """Sample pairs with the consumed history *at each training event*.

    events_s0 is grouped by user; buffer one user's events (max ~22.7k) and
    process the last max_pos_per_user train events with correct snapshots.
    """
    pool_all = pool_v + pool_p
    u_idx, i_idx, labels = [], [], []
    t = pq.read_table(root / "phase2" / "events_s0.parquet",
                      columns=["user_id", "split", "event_type", "item_id"])
    uids = t.column("user_id").to_pylist()
    splits = t.column("split").to_pylist()
    types = t.column("event_type").to_pylist()
    items = t.column("item_id").to_pylist()

    cur_uid = None
    events: list[tuple[str, int, str]] = []

    def flush(uid):
        if uid is None or uid not in user2idx or not events:
            return
        ui = user2idx[uid]
        train_idx = [j for j, e in enumerate(events) if e[0] == "train"]
        selected = set(train_idx[-config.max_pos_per_user:])
        consumed_v: set[str] = set()
        consumed_p: set[str] = set()
        for j, (sp, ty, item) in enumerate(events):
            if j in selected:
                if item not in item2idx:
                    pass
                else:
                    neg = sample_items(rng, pool_all,
                                       consumed_v | consumed_p | {item},
                                       config.n_train_neg)
                    u_idx.append(ui); i_idx.append(item2idx[item]); labels.append(1.0)
                    for x in neg:
                        u_idx.append(ui); i_idx.append(item2idx[x]); labels.append(0.0)
            if ty == 0:
                consumed_v.add(item)
            else:
                consumed_p.add(item)

    for uid, sp, ty, item in zip(uids, splits, types, items):
        if uid != cur_uid:
            flush(cur_uid)
            cur_uid = uid
            events = []
        events.append((sp, int(ty), item))
    flush(cur_uid)
    return (np.asarray(u_idx, dtype=np.int64),
            np.asarray(i_idx, dtype=np.int64),
            np.asarray(labels, dtype=np.float32))


def train_mf(root: Path, out_dir: Path, config: MFConfig | None = None) -> dict:
    config = config or MFConfig()
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)

    items, item2idx, users, user2idx, pool_v, pool_p = load_vocab(root)
    print(f"[mf] users={len(users):,} items={len(items):,}", flush=True)
    t0 = time.time()
    u, i, y = build_training_pairs(root, item2idx, user2idx, pool_v, pool_p, config, rng)
    print(f"[mf] pairs={len(y):,} ({time.time()-t0:.0f}s)", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MFModel(len(users), len(items), config.dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    n = len(y)
    idx = np.arange(n)
    stats = {"pairs": int(n), "positives": int(y.sum()), "negatives": int((1 - y).sum()),
             "device": str(device), "config": asdict(config)}
    for epoch in range(config.epochs):
        rng_np = np.random.RandomState(config.seed + epoch)
        rng_np.shuffle(idx)
        total_loss = 0.0; steps = 0
        for start in range(0, n, config.batch_size):
            b = idx[start:start + config.batch_size]
            ub = torch.from_numpy(u[b]).to(device)
            ib = torch.from_numpy(i[b]).to(device)
            yb = torch.from_numpy(y[b]).to(device)
            logits = model(ub, ib)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item(); steps += 1
            if steps % 200 == 0:
                print(f"[mf] epoch={epoch+1} step={steps} loss={loss.item():.4f}", flush=True)
        stats[f"epoch_{epoch+1}_loss"] = total_loss / max(1, steps)
        print(f"[mf] epoch={epoch+1} mean_loss={stats[f'epoch_{epoch+1}_loss']:.4f}", flush=True)

    torch.save({"model": model.state_dict(),
                "n_users": len(users), "n_items": len(items), "dim": config.dim},
               out_dir / "mf.pt")
    with open(out_dir / "training_config.json", "w", encoding="utf-8") as f:
        json.dump({"config": asdict(config), "stats": stats,
                   "items": len(items), "users": len(users)}, f, ensure_ascii=False, indent=2)
    return {"model": model, "item2idx": item2idx, "user2idx": user2idx,
            "device": device, "config": asdict(config), "stats": stats}


class MFScorer:
    name = "mf"

    def __init__(self, model, item2idx, user2idx, device, typed: bool = False):
        self.model = model
        self.item2idx = item2idx
        self.user2idx = user2idx
        self.device = device
        self.typed = typed
        self.model.eval()

    def score(self, user_ids, prev_types, event_idxs, item_ids, item_types):
        u = np.asarray([self.user2idx.get(x, 0) for x in user_ids], dtype=np.int64)
        if self.typed:
            keys = [typed_key(x, int(t)) for x, t in zip(item_ids, item_types)]
        else:
            keys = item_ids
        i = np.asarray([self.item2idx.get(x, 0) for x in keys], dtype=np.int64)
        with torch.no_grad():
            ut = torch.from_numpy(u).to(self.device)
            it = torch.from_numpy(i).to(self.device)
            out = self.model(ut, it).detach().cpu().numpy()
        return out


def train_mf_v2(root: Path, out_dir: Path, config: MFConfig | None = None) -> dict:
    """Train MF on the audited, type-qualified training pairs."""
    config = config or MFConfig()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed); np.random.seed(config.seed)
    items = pq.read_table(root / "phase4" / "id_map_items.parquet").to_pylist()
    users = pq.read_table(root / "phase4" / "id_map_users.parquet").to_pylist()
    key2idx = {r["item_key"]: int(r["item_idx"]) for r in items}
    user2idx = {r["user_id"]: int(r["user_idx"]) for r in users}
    n_items, n_users = len(items), len(users)

    t = pq.read_table(root / "phase4" / "training_pairs.parquet")
    d = t.to_pydict()
    U, I, Y = [], [], []
    for uid, pk, nks in zip(d["user_id"], d["positive_key"], d["negative_keys"]):
        ui = user2idx[uid]
        U.append(ui); I.append(key2idx.get(pk, 0)); Y.append(1.0)
        for k in nks:
            U.append(ui); I.append(key2idx.get(k, 0)); Y.append(0.0)
    u = np.asarray(U, dtype=np.int64); i = np.asarray(I, dtype=np.int64)
    y = np.asarray(Y, dtype=np.float32)
    print(f"[mf_v2] users={n_users:,} items={n_items:,} pairs={len(y):,}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MFModel(n_users, n_items, config.dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    stats = {"pairs": int(len(y)), "positives": int(y.sum()),
             "negatives": int((1 - y).sum()), "device": str(device),
             "config": asdict(config)}
    n = len(y); idx = np.arange(n)
    for epoch in range(config.epochs):
        order = np.random.RandomState(config.seed + epoch).permutation(n)
        total = 0.0; steps = 0
        for start in range(0, n, config.batch_size):
            b = order[start:start + config.batch_size]
            ub = torch.from_numpy(u[b]).to(device)
            ib = torch.from_numpy(i[b]).to(device)
            yb = torch.from_numpy(y[b]).to(device)
            logits = model(ub, ib)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item(); steps += 1
        stats[f"epoch_{epoch+1}_loss"] = total / max(1, steps)
        print(f"[mf_v2] epoch={epoch+1} mean_loss={stats[f'epoch_{epoch+1}_loss']:.4f}", flush=True)
    torch.save({"model": model.state_dict(), "n_users": n_users,
                "n_items": n_items, "dim": config.dim}, out_dir / "mf_v2.pt")
    with open(out_dir / "training_config_mf_v2.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return {"model": model, "item2idx": key2idx, "user2idx": user2idx,
            "device": device, "config": asdict(config), "stats": stats}
