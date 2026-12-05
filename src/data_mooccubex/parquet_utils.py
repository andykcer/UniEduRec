"""Small Parquet batch writer and reproducibility helpers."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Sequence

import pyarrow as pa
import pyarrow.parquet as pq


class ParquetBatchWriter:
    """Column-oriented batch writer for streaming pipelines.

    Usage:
        w = ParquetBatchWriter(path, schema, batch_rows=200_000)
        w.add((...))          # values in schema field order
        w.close()
    """

    def __init__(self, path: Path, schema: pa.Schema, batch_rows: int = 200_000,
                 compression: str = "snappy") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.schema = schema
        self.batch_rows = batch_rows
        self.writer = pq.ParquetWriter(self.path, schema, compression=compression)
        self.columns: list[list] = [[] for _ in schema]
        self.n = 0

    def add(self, values: Sequence) -> None:
        if len(values) != len(self.columns):
            raise ValueError(f"expected {len(self.columns)} values, got {len(values)}")
        for col, v in zip(self.columns, values):
            col.append(v)
        self.n += 1
        if self.n >= self.batch_rows:
            self.flush()

    def flush(self) -> None:
        if self.n == 0:
            return
        table = pa.table(
            {field.name: self.columns[i] for i, field in enumerate(self.schema)},
            schema=self.schema,
        )
        self.writer.write_table(table)
        self.columns = [[] for _ in self.schema]
        self.n = 0

    def close(self) -> None:
        self.flush()
        self.writer.close()

    def __enter__(self) -> "ParquetBatchWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def sha256_file(path: Path, chunk: int = 4 << 20) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
            size += len(b)
    return h.hexdigest(), size


def git_commit(cwd: Path | None = None) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(cwd) if cwd else None, text=True
        ).strip()
    except Exception:
        return None


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
