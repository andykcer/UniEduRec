"""Shared training-sample construction for Phase 4/5 baselines.

Key properties:
  - Type-qualified global item keys: "V:<ccid>" / "P:<problem_id>".
  - Positives: last max_pos_per_user train events per S0 user.
  - Negatives: uniform from the unified candidate pool, excluding
      * items consumed before the positive event,
      * the positive itself,
      * (optionally) all future validation/test positives of that user.
  - The consumed snapshot is taken *at the positive event*, not at user end.
  - Audit metadata includes type distributions, false-negative rate, ID
    collisions and train-only leakage checks.
"""
from __future__ import annotations

import collections
import json
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ..data_mooccubex.phase3 import sample_items
from ..data_mooccubex.parquet_utils import ParquetBatchWriter, write_json


RECORD_SCHEMA = pa.schema([
    ("user_id", pa.string()),
    ("user_idx", pa.int32()),
    ("event_idx", pa.int32()),
    ("positive_key", pa.string()),
    ("positive_item", pa.string()),
    ("positive_type", pa.int8()),
    ("negative_keys", pa.list_(pa.string())),
    ("negative_types", pa.list_(pa.int8())),
])

ITEM_MAP_SCHEMA = pa.schema([
    ("item_key", pa.string()),
    ("item_idx", pa.int32()),
    ("item_type", pa.int8()),
])

USER_MAP_SCHEMA = pa.schema([
    ("user_id", pa.string()),
    ("user_idx", pa.int32()),
])


@dataclass
class TrainConfig:
    n_neg: int = 4
    max_pos_per_user: int = 20
    seed: int = 2026
    exclude_future_positives: bool = True
    typed_ids: bool = True


def typed_key(item: str, item_type: int) -> str:
    return f"V:{item}" if int(item_type) == 0 else f"P:{item}"


def load_pool_and_maps(root: Path, typed_ids: bool):
    pool = pq.read_table(root / "phase3" / "candidate_pool.parquet",
                         columns=["item_id", "item_type"]).to_pylist()
    key_type: dict[str, int] = {}
    key_item: dict[str, str] = {}
    pool_keys: list[str] = []
    for r in pool:
        item, typ = r["item_id"], int(r["item_type"])
        k = typed_key(item, typ) if typed_ids else item
        key_type[k] = typ
        key_item[k] = item
        pool_keys.append(k)
    cohort = pq.read_table(root / "phase2" / "cohort.parquet",
                           columns=["user_id", "is_s0"]).to_pylist()
    users = sorted(r["user_id"] for r in cohort if r["is_s0"])
    user2idx = {u: i for i, u in enumerate(users)}
    return pool_keys, key_type, key_item, users, user2idx


def build_records(root: Path, config: TrainConfig, save_path: Path | None = None):
    t0 = time.time()
    pool_keys, key_type, key_item, users, user2idx = load_pool_and_maps(root, config.typed_ids)
    rng = random.Random(config.seed)

    meta = {
        "config": asdict(config),
        "users": len(users),
        "pool_items": len(pool_keys),
        "all_train_type_counts": collections.Counter(),
        "selected_type_counts": collections.Counter(),
        "negative_type_counts": collections.Counter(),
        "future_positive_counts": collections.Counter(),
        "records": 0,
        "future_positive_hits": 0,
        "users_with_future_positive_hits": 0,
        "id_collision": None,
        "train_only_positive_events": True,
        "consumed_snapshot": "at positive event (chronological)",
        "selection": f"last {config.max_pos_per_user} train events per user",
    }

    # raw ID collision check (before prefixing)
    if not config.typed_ids:
        video_ids = {r["item_id"] for r in pq.read_table(
            root / "phase3" / "candidate_pool.parquet",
            columns=["item_id", "item_type"]).to_pylist() if int(r["item_type"]) == 0}
        problem_ids = {r["item_id"] for r in pq.read_table(
            root / "phase3" / "candidate_pool.parquet",
            columns=["item_id", "item_type"]).to_pylist() if int(r["item_type"]) == 1}
        meta["id_collision"] = len(video_ids & problem_ids)
    else:
        meta["id_collision"] = 0

    records = []
    cur_uid = None
    events: list[tuple[str, int, str, int]] = []  # split, type, item, event_idx

    def flush(uid):
        if uid is None or uid not in user2idx or not events:
            return
        uidx = user2idx[uid]
        train_positions = [j for j, e in enumerate(events) if e[0] == "train"]
        selected = set(train_positions[-config.max_pos_per_user:])
        future_keys = {
            (typed_key(item, typ) if config.typed_ids else item)
            for sp, typ, item, _ in events if sp in ("valid", "test")
        }
        for sp, typ, item, _ in events:
            k = typed_key(item, typ) if config.typed_ids else item
            meta["all_train_type_counts"][typ] += (sp == "train")
            meta["future_positive_counts"][typ] += (sp in ("valid", "test"))
        consumed: set[str] = set()
        user_hits = 0
        for j, (sp, typ, item, ev_idx) in enumerate(events):
            k = typed_key(item, typ) if config.typed_ids else item
            if j in selected:
                meta["selected_type_counts"][typ] += 1
                exclude = consumed | {k}
                if config.exclude_future_positives:
                    exclude |= future_keys
                neg_keys = sample_items(rng, pool_keys, exclude, config.n_neg)
                neg_types = [key_type[x] for x in neg_keys]
                hits = sum(1 for x in neg_keys if x in future_keys)
                if hits:
                    meta["future_positive_hits"] += hits
                    user_hits += 1
                meta["negative_type_counts"].update(neg_types)
                records.append({
                    "user_id": uid, "user_idx": uidx, "event_idx": ev_idx,
                    "positive_key": k, "positive_item": item, "positive_type": typ,
                    "negative_keys": neg_keys, "negative_types": neg_types,
                })
            consumed.add(k)
        if user_hits:
            meta["users_with_future_positive_hits"] += 1

    pf = pq.ParquetFile(root / "phase2" / "events_s0.parquet")
    for batch in pf.iter_batches(batch_size=200_000, columns=["user_id", "event_idx",
                                                               "split", "event_type", "item_id"]):
        d = batch.to_pydict()
        for i in range(len(d["user_id"])):
            uid = d["user_id"][i]
            if uid != cur_uid:
                flush(cur_uid)
                cur_uid = uid
                events = []
            events.append((d["split"][i], int(d["event_type"][i]),
                           d["item_id"][i], int(d["event_idx"][i])))
    flush(cur_uid)

    meta["records"] = len(records)
    neg_total = len(records) * config.n_neg
    meta["future_positive_hit_rate"] = (
        meta["future_positive_hits"] / neg_total if neg_total else 0.0
    )
    meta["elapsed_seconds"] = round(time.time() - t0, 1)
    meta["all_train_type_counts"] = dict(meta["all_train_type_counts"])
    meta["selected_type_counts"] = dict(meta["selected_type_counts"])
    meta["negative_type_counts"] = dict(meta["negative_type_counts"])
    meta["future_positive_counts"] = dict(meta["future_positive_counts"])

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with ParquetBatchWriter(save_path, RECORD_SCHEMA, 50_000) as w:
            for r in records:
                w.add((r["user_id"], r["user_idx"], r["event_idx"],
                       r["positive_key"], r["positive_item"], r["positive_type"],
                       r["negative_keys"], r["negative_types"]))
    return records, meta


def save_id_maps(root: Path, out_dir: Path, typed_ids: bool = True) -> None:
    pool_keys, key_type, key_item, users, user2idx = load_pool_and_maps(root, typed_ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    with ParquetBatchWriter(out_dir / "id_map_items.parquet", ITEM_MAP_SCHEMA, 200_000) as w:
        # index 0 is reserved for <unk>/padding; real items start at 1
        w.add(("<unk>", 0, 0))
        for i, k in enumerate(pool_keys, start=1):
            w.add((k, i, key_type[k]))
    with ParquetBatchWriter(out_dir / "id_map_users.parquet", USER_MAP_SCHEMA, 200_000) as w:
        for u in users:
            w.add((u, user2idx[u]))


def audit(root: Path, out_dir: Path) -> dict:
    """Produce v1-style audit (no future-positive exclusion) and v2 train pairs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_audit = TrainConfig(exclude_future_positives=False, typed_ids=True)
    records_audit, meta_audit = build_records(root, cfg_audit, out_dir / "training_pairs_audit.parquet")
    del records_audit
    cfg_train = TrainConfig(exclude_future_positives=True, typed_ids=True)
    records_train, meta_train = build_records(root, cfg_train, out_dir / "training_pairs.parquet")
    del records_train
    save_id_maps(root, out_dir, typed_ids=True)
    result = {
        "audit_without_future_exclusion": meta_audit,
        "training_config": meta_train,
        "findings": {
            "false_negative_rate_before_fix": meta_audit["future_positive_hit_rate"],
            "false_negative_users_before_fix": meta_audit["users_with_future_positive_hits"],
            "typed_global_id_space": True,
            "id_collision": meta_audit["id_collision"],
            "train_only_positives": meta_audit["train_only_positive_events"],
            "consumed_snapshot": meta_audit["consumed_snapshot"],
        },
    }
    write_json(out_dir / "mf_audit.json", result)
    return result
