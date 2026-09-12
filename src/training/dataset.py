"""UniEduRecDataset（内存高效：pyarrow 读取 + 扁平 numpy 编码）+ collate_fn。

序列以「扁平 int32 数组 + offsets」的 CSR 形式存储，避免 Python list-of-list-of-int
的内存爆炸；string id 在构造时一次性映射为 1-based int，截断在 __getitem__ 惰性完成。
"""
import numpy as np
import torch
from torch.utils.data import Dataset

_CHUNK = 20000  # 分块处理，限制峰值内存

# 训练所需列（时间戳列 list<int64> 内存大且模型用不到）
SAMPLE_COLUMNS = ["user_id", "label", "candidate_qid", "hist_q_ids", "hist_q_correct", "hist_l_ids", "hist_e_ids"]


class UniEduRecDataset(Dataset):
    def __init__(self, table, vocabs, max_len=512):
        """table: pyarrow.Table（samples.parquet）；vocabs: 四张 id→index 词表。"""
        self.max_len = max_len

        self.user_ids = self._encode_scalar(table["user_id"], vocabs["user"], np.int32)
        self.labels = np.asarray(table["label"].to_numpy(), dtype=np.float32)
        self.candidates = self._encode_scalar(table["candidate_qid"], vocabs["question"], np.int32)

        self.q_ids, self.q_off = self._encode_list(table["hist_q_ids"], vocabs["question"], np.int32)
        self.q_correct, _ = self._encode_list(table["hist_q_correct"], None, np.int8)
        self.l_ids, self.l_off = self._encode_list(table["hist_l_ids"], vocabs["lecture"], np.int32)
        self.e_ids, self.e_off = self._encode_list(table["hist_e_ids"], vocabs["explanation"], np.int32)

    def _encode_scalar(self, col, vocab, dtype):
        parts = []
        n = len(col)
        for start in range(0, n, _CHUNK):
            vals = col.slice(start, min(_CHUNK, n - start)).to_pylist()
            parts.append(np.asarray([vocab[str(x)] for x in vals], dtype=dtype))
        return np.concatenate(parts) if parts else np.empty(0, dtype=dtype)

    def _encode_list(self, col, vocab, dtype):
        n = len(col)
        offsets = np.empty(n + 1, dtype=np.int64)
        offsets[0] = 0
        parts = []
        for start in range(0, n, _CHUNK):
            rows = col.slice(start, min(_CHUNK, n - start)).to_pylist()
            for j, seq in enumerate(rows):
                offsets[start + j + 1] = offsets[start + j] + len(seq)
            if vocab is not None:
                flat = [vocab[str(x)] for seq in rows for x in seq]
            else:
                flat = [int(x) for seq in rows for x in seq]
            parts.append(np.asarray(flat, dtype=dtype))
        values = np.concatenate(parts) if parts else np.empty(0, dtype=dtype)
        return values, offsets

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        qs, qe = self.q_off[idx], self.q_off[idx + 1]
        ls, le = self.l_off[idx], self.l_off[idx + 1]
        es, ee = self.e_off[idx], self.e_off[idx + 1]
        return {
            "user_id": int(self.user_ids[idx]),
            "label": float(self.labels[idx]),
            "candidate_qid": int(self.candidates[idx]),
            "q_ids": self.q_ids[qs:qe][-self.max_len:],
            "q_correct": self.q_correct[qs:qe][-self.max_len:],
            "l_ids": self.l_ids[ls:le][-self.max_len:],
            "e_ids": self.e_ids[es:ee][-self.max_len:],
        }


def collate_fn(batch):
    """把 list of dict pad 成 batch tensor，算 q_len/l_len/e_len。pad index = 0。"""
    q_lens = torch.tensor([len(b["q_ids"]) for b in batch], dtype=torch.long)
    l_lens = torch.tensor([len(b["l_ids"]) for b in batch], dtype=torch.long)
    e_lens = torch.tensor([len(b["e_ids"]) for b in batch], dtype=torch.long)

    def pad(seqs, max_len):
        out = torch.zeros(len(batch), max_len, dtype=torch.long)
        for i, s in enumerate(seqs):
            n = len(s)
            if n:
                out[i, :n] = torch.as_tensor(s, dtype=torch.long)
        return out

    return {
        "user_id": torch.tensor([b["user_id"] for b in batch], dtype=torch.long),
        "candidate_qid": torch.tensor([b["candidate_qid"] for b in batch], dtype=torch.long),
        "label": torch.tensor([b["label"] for b in batch], dtype=torch.float32),
        "q_ids": pad([b["q_ids"] for b in batch], q_lens.max().item()),
        "q_correct": pad([b["q_correct"] for b in batch], q_lens.max().item()),
        "l_ids": pad([b["l_ids"] for b in batch], l_lens.max().item()),
        "e_ids": pad([b["e_ids"] for b in batch], e_lens.max().item()),
        "q_len": q_lens,
        "l_len": l_lens,
        "e_len": e_lens,
    }
