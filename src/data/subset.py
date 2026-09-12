"""确定性 V1 用户子集抽样。"""
import os
import random

from . import config


def list_user_ids(kt3_dir=None):
    """列出 KT3 目录下所有用户 id（文件名去 .csv，保留原始字符串如 "u1"）。"""
    kt3_dir = kt3_dir or config.KT3_DIR
    if not kt3_dir.exists():
        raise FileNotFoundError(
            f"KT3 数据目录不存在：{kt3_dir}\n"
            f"请把数据放在仓库同级目录 UniEduRec_Data/KT3，"
            f"或设置环境变量 UNIEDUREC_DATA_ROOT 指向数据根目录。"
        )
    return sorted(fname[:-4] for fname in os.listdir(kt3_dir) if fname.endswith(".csv"))


def select_user_subset(user_ids, seed=None, n=None):
    """
    从 user_ids 中确定性抽取 n 个用户。

    返回: 排序后的子集列表（可复现：固定 seed + 对输入先排序）。
    """
    seed = config.SEED if seed is None else seed
    n = config.V1_USER_COUNT if n is None else n
    ordered = sorted(user_ids)
    if n >= len(ordered):
        return ordered
    rng = random.Random(seed)
    return sorted(rng.sample(ordered, n))
