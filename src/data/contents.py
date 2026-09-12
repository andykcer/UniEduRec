"""加载 EdNet Contents 元数据。"""
import logging
from pathlib import Path

import pandas as pd

from . import config

logger = logging.getLogger(__name__)


def load_question_correct_answer(questions_csv=None):
    """读取 questions.csv，返回 {question_id: correct_answer} 映射。"""
    path = questions_csv or config.QUESTIONS_CSV
    df = pd.read_csv(path)
    return dict(zip(df["question_id"], df["correct_answer"]))


def build_contents_meta(questions_csv=None):
    """返回 questions 元数据表（不含 correct_answer），供落盘 contents_meta.parquet。"""
    path = questions_csv or config.QUESTIONS_CSV
    df = pd.read_csv(path)
    return df[config.CONTENTS_META_COLUMNS]


def write_contents_meta(meta_df, output_path=None):
    """把 question 元数据落盘为 Parquet（不含 correct_answer）。"""
    path = Path(output_path) if output_path is not None else (config.OUTPUT_DIR / "contents_meta.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_df.to_parquet(path, index=False)
    logger.info("wrote %s (%d rows)", path, len(meta_df))
    return path
