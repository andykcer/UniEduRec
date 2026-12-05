"""M1a training array builder (full training pairs, target-relative-age)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ...baselines.sequence_models import load_id_maps, load_pairs
from .side_features import dual_seq_m1a, load_events_ts


def build_m1a_arrays(root: Path, cfg):
    key2idx, _, n_items = load_id_maps(root)
    events = load_events_ts(root, key2idx)
    users = pq.read_table(root / "phase4" / "id_map_users.parquet").to_pylist()
    user2idx = {r["user_id"]: int(r["user_idx"]) for r in users}
    uids, eidx, pos, pos_types, neg, neg_types = load_pairs(root, key2idx)
    N = len(uids); L = cfg.max_len
    vi = np.zeros((N, L), dtype=np.int32); vt = np.zeros((N, L), dtype=np.int8)
    vm = np.zeros((N, L), dtype=bool); va = np.zeros((N, L), dtype=np.int8)
    pi = np.zeros((N, L), dtype=np.int32); pt = np.zeros((N, L), dtype=np.int8)
    pm = np.zeros((N, L), dtype=bool); pa = np.zeros((N, L), dtype=np.int8)
    uidx = np.zeros(N, dtype=np.int32)
    neg_age = 0
    t0 = time.time()
    for i, (u, e) in enumerate(zip(uids, eidx)):
        uidx[i] = user2idx[u]
        ev = events.get(u)
        if ev is None: continue
        target_epoch = float(ev[4][int(e)])
        (a, b, m, x), (c, d, n, y) = dual_seq_m1a(ev, int(e), target_epoch, L)
        vi[i] = a; vt[i] = b; vm[i] = m; va[i] = x
        pi[i] = c; pt[i] = d; pm[i] = n; pa[i] = y
        if (i + 1) % 200_000 == 0:
            print(f"[m1a arrays] {i+1:,}/{N:,} ({time.time()-t0:.0f}s)", flush=True)
    print(f"[m1a arrays] built {N:,} in {time.time()-t0:.0f}s", flush=True)
    return dict(key2idx=key2idx, events=events, user2idx=user2idx, n_items=n_items,
                n_users=len(users), uids=uids, eidx=eidx, pos=pos, pos_types=pos_types,
                neg=neg, neg_types=neg_types, uidx=uidx,
                vi=vi, vt=vt, vm=vm, va=va, pi=pi, pt=pt, pm=pm, pa=pa)
