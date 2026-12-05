"""Heuristic resource-level baselines for V3 unified ranking.

All scorers implement:
    score(user_ids, prev_types, item_ids, item_types) -> np.ndarray

Scores are resource-level; type heuristics assign a large type bonus/penalty
while retaining popularity ordering inside each type.
"""
from __future__ import annotations

import collections
import math
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

TYPE_BONUS = 1e6


def load_popularity(root: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    for name in ("popularity_video.parquet", "popularity_problem.parquet"):
        t = pq.read_table(root / "phase2" / name, columns=["item_id", "train_count"])
        for item, c in zip(t.column("item_id").to_pylist(), t.column("train_count").to_pylist()):
            out[item] = math.log1p(float(c))
    return out


def estimate_type_prior(root: Path) -> dict[int, dict[int, float]]:
    """log P(next_type | prev_type) from S0 training events."""
    counts = collections.Counter()
    totals = collections.Counter()
    t = pq.read_table(root / "phase2" / "events_s0.parquet",
                      columns=["user_id", "split", "event_type"])
    uids = t.column("user_id").to_pylist()
    splits = t.column("split").to_pylist()
    types = t.column("event_type").to_pylist()
    prev = None
    prev_uid = None
    for uid, sp, ty in zip(uids, splits, types):
        if uid != prev_uid:
            prev = None
            prev_uid = uid
        if sp == "train":
            if prev is not None:
                counts[(prev, int(ty))] += 1
                totals[prev] += 1
            prev = int(ty)
    global_counts = collections.Counter()
    for (p, c), v in counts.items():
        global_counts[c] += v
    g_total = sum(global_counts.values())

    def norm(c, tot):
        return math.log((c + 1.0) / (tot + 2.0))

    prior = {}
    for p in (0, 1):
        prior[p] = {c: norm(counts[(p, c)], totals[p]) for c in (0, 1)}
    prior[-1] = {c: norm(global_counts[c], g_total) for c in (0, 1)}
    return prior


class PopularityScorer:
    name = "popularity"

    def __init__(self, pop):
        self.pop = pop

    def score(self, user_ids, prev_types, event_idxs, item_ids, item_types):
        return np.asarray([self.pop.get(x, 0.0) for x in item_ids], dtype=np.float64)


class AlwaysProblemScorer:
    name = "always_problem"

    def __init__(self, pop):
        self.pop = pop

    def score(self, user_ids, prev_types, event_idxs, item_ids, item_types):
        return np.asarray([
            self.pop.get(x, 0.0) + (TYPE_BONUS if int(t) == 1 else -TYPE_BONUS)
            for x, t in zip(item_ids, item_types)
        ], dtype=np.float64)


class SameAsPrevScorer:
    name = "same_as_previous"

    def __init__(self, pop):
        self.pop = pop

    def score(self, user_ids, prev_types, event_idxs, item_ids, item_types):
        out = []
        for x, t, p in zip(item_ids, item_types, prev_types):
            p = -1 if p is None else int(p)
            bonus = TYPE_BONUS if p == int(t) else -TYPE_BONUS
            out.append(self.pop.get(x, 0.0) + bonus)
        return np.asarray(out, dtype=np.float64)


class TypePriorScorer:
    name = "type_prior"

    def __init__(self, pop, prior):
        self.pop = pop
        self.prior = prior

    def score(self, user_ids, prev_types, event_idxs, item_ids, item_types):
        out = []
        for x, t, p in zip(item_ids, item_types, prev_types):
            p = -1 if p is None else int(p)
            out.append(self.pop.get(x, 0.0) + self.prior.get(p, self.prior[-1])[int(t)])
        return np.asarray(out, dtype=np.float64)


class TypedScorer:
    """Video-only or Problem-only: only the target type gets a bonus."""

    def __init__(self, pop, wanted_type: int):
        self.pop = pop
        self.wanted = int(wanted_type)
        self.name = "video_only" if wanted_type == 0 else "problem_only"

    def score(self, user_ids, prev_types, event_idxs, item_ids, item_types):
        return np.asarray([
            self.pop.get(x, 0.0) + (TYPE_BONUS if int(t) == self.wanted else -TYPE_BONUS)
            for x, t in zip(item_ids, item_types)
        ], dtype=np.float64)


class RandomScorer:
    name = "random"

    def __init__(self, seed: int = 2026):
        self.rng = random.Random(seed)

    def score(self, user_ids, prev_types, event_idxs, item_ids, item_types):
        return np.asarray([self.rng.random() for _ in item_ids], dtype=np.float64)
