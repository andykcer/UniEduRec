"""string id → 1-based int index 词表（index 0 保留为 pad）。"""
import pandas as pd

_CHUNK = 20000


def build_vocab_from_universe(ids):
    """从 id 列表建 1-based 词表 {str(id): index}，index 从 1 起，0 保留给 pad。"""
    vocab = {}
    for i, item in enumerate(ids, start=1):
        vocab[str(item)] = i
    return vocab


def _unique_from_listcol(col):
    """从 pyarrow list 列分块收集去重（归一化为 str）。"""
    seen = set()
    n = len(col)
    for start in range(0, n, _CHUNK):
        rows = col.slice(start, min(_CHUNK, n - start)).to_pylist()
        for seq in rows:
            for x in seq:
                seen.add(str(x))
    return seen


def _unique_from_scalars(col):
    seen = set()
    n = len(col)
    for start in range(0, n, _CHUNK):
        vals = col.slice(start, min(_CHUNK, n - start)).to_pylist()
        seen.update(str(x) for x in vals)
    return seen


def build_vocabs(table, questions_csv, lectures_csv):
    """从 contents universe + samples 建四张词表与模型所需 num_* 大小。

    - question：questions.csv 全量（覆盖 hist_q 与任意 candidate_qid）；
    - lecture：lectures.csv ∪ samples.hist_l_ids；
    - explanation：questions.csv.explanation_id ∪ samples.hist_e_ids；
    - user：samples.user_id 去重。

    返回 (vocabs, sizes)，sizes 为含 index 0 保留位的表大小（len(vocab) + 1）。
    """
    questions = pd.read_csv(questions_csv)
    lectures = pd.read_csv(lectures_csv)

    question_ids = sorted(map(str, questions["question_id"].tolist()))
    lecture_ids = sorted(set(map(str, lectures["lecture_id"].tolist())) | _unique_from_listcol(table["hist_l_ids"]))
    expl_ids = sorted(set(map(str, questions["explanation_id"].dropna().tolist())) | _unique_from_listcol(table["hist_e_ids"]))
    user_ids = sorted(_unique_from_scalars(table["user_id"]))

    vocabs = {
        "question": build_vocab_from_universe(question_ids),
        "lecture": build_vocab_from_universe(lecture_ids),
        "explanation": build_vocab_from_universe(expl_ids),
        "user": build_vocab_from_universe(user_ids),
    }
    sizes = {
        "num_questions": len(vocabs["question"]) + 1,
        "num_lectures": len(vocabs["lecture"]) + 1,
        "num_explanations": len(vocabs["explanation"]) + 1,
        "num_users": len(vocabs["user"]) + 1,
    }
    return vocabs, sizes
