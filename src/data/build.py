"""编排入口：遍历子集用户 → 构造样本 → 流式写行式 Parquet。"""
import argparse
import logging
import random
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import config
from . import contents
from . import extract
from . import sample
from . import subset

logger = logging.getLogger(__name__)

SCHEMA = pa.schema([
    ("user_id", pa.string()),
    ("label", pa.int8()),
    ("candidate_qid", pa.string()),
    ("hist_q_ids", pa.list_(pa.string())),
    ("hist_q_correct", pa.list_(pa.int8())),
    ("hist_q_ts", pa.list_(pa.int64())),
    ("hist_l_ids", pa.list_(pa.string())),
    ("hist_l_ts", pa.list_(pa.int64())),
    ("hist_e_ids", pa.list_(pa.string())),
    ("hist_e_ts", pa.list_(pa.int64())),
])


def build(users=None, seed=None, output_dir=None):
    """
    构造样本并落盘。

    参数:
        users: 待处理的用户 id 列表；None 时按默认子集（8000 用户）自动抽样。
        seed: 随机种子；None 时用 config.SEED。
        output_dir: 输出目录；None 时用 config.OUTPUT_DIR。

    返回: 生成的样本总数。
    """
    output_dir = output_dir or config.OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    correct_map = contents.load_question_correct_answer()
    meta_df = contents.build_contents_meta()
    contents.write_contents_meta(meta_df, output_dir / "contents_meta.parquet")

    question_pool = list(correct_map.keys())

    if users is None:
        users = subset.select_user_subset(subset.list_user_ids(), seed=seed)
    rng = random.Random(config.SEED if seed is None else seed)

    samples_path = output_dir / "samples.parquet"
    total = 0
    writer = pq.ParquetWriter(samples_path, schema=SCHEMA)
    try:
        for uid in users:
            csv_path = config.KT3_DIR / f"{uid}.csv"
            if not csv_path.exists():
                logger.warning("missing log file, skip: %s", csv_path)
                continue
            log_df = pd.read_csv(csv_path)
            s_q, s_l, s_e = extract.extract_sequences(log_df, correct_map)
            rows = sample.build_samples(s_q, s_l, s_e, uid, question_pool, rng)
            if rows:
                writer.write_table(_rows_to_table(rows))
                total += len(rows)
    finally:
        writer.close()

    logger.info("wrote %s (%d samples from %d users)", samples_path, total, len(users))
    return total


def _rows_to_table(rows):
    return pa.Table.from_pydict({name: [r[name] for r in rows] for name in SCHEMA.names}, schema=SCHEMA)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build UniEduRec samples Parquet from KT3 logs.")
    parser.add_argument("--users", type=int, default=config.V1_USER_COUNT, help="V1 子集用户数（默认 8000）")
    parser.add_argument("--seed", type=int, default=config.SEED, help="随机种子（默认 42）")
    parser.add_argument("--output-dir", type=str, default=None, help="输出目录（默认 processed/）")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    output_dir = Path(args.output_dir) if args.output_dir else config.OUTPUT_DIR
    selected = subset.select_user_subset(subset.list_user_ids(), seed=args.seed, n=args.users)
    total = build(users=selected, seed=args.seed, output_dir=output_dir)
    print(f"Done: {total} samples -> {output_dir / 'samples.parquet'}")


if __name__ == "__main__":
    main()
