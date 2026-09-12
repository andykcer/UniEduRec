"""per-user 时间序 holdout：test = 最后 min(holdout, N) 个 respond 事件。"""


def split_respond_events(s_q, holdout=5):
    """s_q 为按 timestamp 升序的 respond 事件列表（extract 的 S_Q）。

    返回 (train_s_q, test_s_q)，test = 最后 min(holdout, N) 个 respond 事件，其余为 train。
    """
    N = len(s_q)
    n_test = min(holdout, N)
    if n_test == 0:
        return s_q, []
    return s_q[:-n_test], s_q[-n_test:]
