"""单用户日志 → 三条独立历史序列 S_Q / S_L / S_E。"""
import logging

import pandas as pd

from . import config

logger = logging.getLogger(__name__)


def extract_sequences(log_df, correct_answer_map):
    """
    从单用户日志 DataFrame 提取三条独立历史序列。

    规则：
      - S_Q = item_id 前缀为 `q` 的 respond 事件（携带 user_answer），按 timestamp 升序；
      - S_L = item_id 前缀为 `l` 的 enter 事件，按 timestamp 升序；
      - S_E = item_id 前缀为 `e` 的 enter 事件，按 timestamp 升序；
      - 其余（b 前缀、submit/quit、非法 respond）一律丢弃。

    参数:
        log_df: 含 timestamp/action_type/item_id/user_answer 列的 DataFrame。
        correct_answer_map: {question_id: correct_answer}，用于 correctness 推导。

    返回:
        (S_Q, S_L, S_E)，均为 list of dict：
          S_Q: [{"qid": str, "correct": 0|1, "ts": int}, ...]
          S_L: [{"lid": str, "ts": int}, ...]
          S_E: [{"eid": str, "ts": int}, ...]
    """
    log_df = log_df.sort_values(config.COL_TIMESTAMP).reset_index(drop=True)

    s_q, s_l, s_e = [], [], []
    dropped = 0

    for row in log_df.itertuples(index=False):
        ts = getattr(row, config.COL_TIMESTAMP)
        action = getattr(row, config.COL_ACTION)
        item = getattr(row, config.COL_ITEM_ID)
        user_answer = getattr(row, config.COL_USER_ANSWER)

        if action == config.ACTION_RESPOND and str(item).startswith(config.PREFIX_QUESTION):
            correct = _derive_correctness(item, user_answer, correct_answer_map)
            if correct is None:
                dropped += 1
                continue
            s_q.append({"qid": str(item), "correct": correct, "ts": int(ts)})
        elif action == config.ACTION_ENTER and str(item).startswith(config.PREFIX_LECTURE):
            s_l.append({"lid": str(item), "ts": int(ts)})
        elif action == config.ACTION_ENTER and str(item).startswith(config.PREFIX_EXPLANATION):
            s_e.append({"eid": str(item), "ts": int(ts)})
        # 其余组合：b 前缀、submit/quit、非 q 的 respond 等 —— 丢弃

    if dropped:
        logger.warning("dropped %d respond events (missing/invalid correctness)", dropped)

    return s_q, s_l, s_e


def _derive_correctness(item, user_answer, correct_answer_map):
    """返回 0/1 correctness，或 None 表示该 respond 事件应丢弃。"""
    item = str(item)
    if user_answer is None or pd.isna(user_answer):
        return None
    ua = str(user_answer)
    if ua not in config.VALID_ANSWERS:
        return None
    correct = correct_answer_map.get(item)
    if correct is None:
        return None
    return 1 if ua == str(correct) else 0
