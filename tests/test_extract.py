import pandas as pd

from src.data import extract


def _log(rows):
    return pd.DataFrame(rows, columns=["timestamp", "action_type", "item_id", "user_answer"])


def test_extract_three_sequences_and_sorting():
    # 乱序输入，验证按 timestamp 升序输出
    df = _log([
        (300, "enter", "l1", None),
        (100, "respond", "q1", "a"),
        (400, "enter", "e1", None),
        (200, "respond", "q2", "b"),
        (500, "enter", "l2", None),
    ])
    cmap = {"q1": "a", "q2": "b"}
    s_q, s_l, s_e = extract.extract_sequences(df, cmap)

    assert [e["qid"] for e in s_q] == ["q1", "q2"]
    assert [e["correct"] for e in s_q] == [1, 1]
    assert [e["lid"] for e in s_l] == ["l1", "l2"]
    assert [e["eid"] for e in s_e] == ["e1"]


def test_bundle_and_submit_quit_dropped():
    df = _log([
        (100, "enter", "b1", None),
        (200, "respond", "q1", "a"),
        (300, "submit", "b1", None),
        (400, "quit", "b1", None),
        (500, "respond", "b2", "a"),  # respond 但 item 为 bundle → 丢弃
    ])
    cmap = {"q1": "a"}
    s_q, s_l, s_e = extract.extract_sequences(df, cmap)

    assert [e["qid"] for e in s_q] == ["q1"]
    assert s_l == []
    assert s_e == []


def test_missing_question_dropped():
    df = _log([
        (100, "respond", "q999", "a"),  # q999 不在 contents 中
        (200, "respond", "q1", "a"),
    ])
    cmap = {"q1": "a"}
    s_q, _, _ = extract.extract_sequences(df, cmap)

    assert [e["qid"] for e in s_q] == ["q1"]


def test_invalid_answer_dropped():
    df = _log([
        (100, "respond", "q1", ""),   # 空答案
        (200, "respond", "q2", "z"),  # 非法字母
        (300, "respond", "q3", "b"),
    ])
    cmap = {"q1": "a", "q2": "a", "q3": "b"}
    s_q, _, _ = extract.extract_sequences(df, cmap)

    assert [e["qid"] for e in s_q] == ["q3"]


def test_correctness_derivation():
    df = _log([
        (100, "respond", "q1", "a"),
        (200, "respond", "q2", "b"),
    ])
    cmap = {"q1": "a", "q2": "c"}
    s_q, _, _ = extract.extract_sequences(df, cmap)

    assert [e["correct"] for e in s_q] == [1, 0]
