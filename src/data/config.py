"""UniEduRec 数据预处理配置与路径常量。"""
import os
from pathlib import Path

# 数据根目录：默认取仓库同级目录的 UniEduRec_Data（跨平台，可用环境变量 UNIEDUREC_DATA_ROOT 覆盖）
_DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[3] / "UniEduRec_Data"
DATA_ROOT = Path(os.environ.get("UNIEDUREC_DATA_ROOT", _DEFAULT_DATA_ROOT))
KT3_DIR = DATA_ROOT / "KT3"
CONTENTS_DIR = DATA_ROOT / "contents"
QUESTIONS_CSV = CONTENTS_DIR / "questions.csv"
OUTPUT_DIR = DATA_ROOT / "processed"

# V1 子集与确定性
SEED = 42
V1_USER_COUNT = 8000  # 落在 spec 的 5k~10k 区间

# 样本构造
MIN_HISTORY = 10  # target 之前 S_Q 长度下限
K_NEGATIVE = 1    # 每个 positive 的负采样数

# KT3 原始列名
COL_TIMESTAMP = "timestamp"
COL_ACTION = "action_type"
COL_ITEM_ID = "item_id"
COL_USER_ANSWER = "user_answer"

# action_type 取值
ACTION_RESPOND = "respond"
ACTION_ENTER = "enter"

# item_id 前缀
PREFIX_QUESTION = "q"
PREFIX_LECTURE = "l"
PREFIX_EXPLANATION = "e"

# 合法 user_answer
VALID_ANSWERS = frozenset("abcd")

# 样本 Parquet 列顺序（与 build.py 的 SCHEMA 保持一致）
SAMPLE_COLUMNS = [
    "user_id",
    "label",
    "candidate_qid",
    "hist_q_ids",
    "hist_q_correct",
    "hist_q_ts",
    "hist_l_ids",
    "hist_l_ts",
    "hist_e_ids",
    "hist_e_ts",
]

# contents 元数据产物列（不含 correct_answer）
CONTENTS_META_COLUMNS = ["question_id", "bundle_id", "explanation_id", "part", "tags", "deployed_at"]
