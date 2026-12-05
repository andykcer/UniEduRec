"""Phase 1 configuration and constants."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Phase1Config:
    # raw data
    raw_root: Path = Path("data/MOOCCubeX")
    out_root: Path = Path("data/processed/v3")

    # event definitions
    video_min_seconds: float = 30.0
    video_sensitivity_seconds: float = 60.0
    utc_offset_hours: int = 8

    # io
    parquet_batch_rows: int = 200_000
    parquet_compression: str = "snappy"

    # dev limits (None = full run)
    max_video_users: int | None = None
    max_problem_rows: int | None = None

    # optional fields
    include_problem_content: bool = False
    include_context_in_events: bool = False

    # switches
    skip_video: bool = False
    skip_problem: bool = False
    reuse_catalogs: bool = False

    # derived
    user_video: Path = field(init=False)
    user_problem: Path = field(init=False)
    zip_path: Path = field(init=False)

    def __post_init__(self) -> None:
        self.raw_root = Path(self.raw_root)
        self.out_root = Path(self.out_root)
        self.user_video = self.raw_root / "relations" / "user-video.json"
        self.user_problem = self.raw_root / "relations" / "user-problem.json"
        self.zip_path = self.raw_root / "MOOCCubeX.zip"

    def ensure_out(self) -> None:
        self.out_root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.out_root / name
