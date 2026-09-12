"""UniEduRecDataset + collate_fn。"""
import torch
from torch.utils.data import Dataset


class UniEduRecDataset(Dataset):
    """把 samples 载入内存，string id 经 vocab 映射为 1-based int，序列截断到 max_len。"""

    def __init__(self, samples, vocabs, max_len=512):
        self.max_len = max_len
        self.user_ids = [vocabs["user"][str(x)] for x in samples["user_id"]]
        self.labels = [float(x) for x in samples["label"]]
        self.candidates = [vocabs["question"][str(x)] for x in samples["candidate_qid"]]
        self.q_ids = [self._truncate([vocabs["question"][str(x)] for x in lst]) for lst in samples["hist_q_ids"]]
        self.q_correct = [self._truncate([int(x) for x in lst]) for lst in samples["hist_q_correct"]]
        self.l_ids = [self._truncate([vocabs["lecture"][str(x)] for x in lst]) for lst in samples["hist_l_ids"]]
        self.e_ids = [self._truncate([vocabs["explanation"][str(x)] for x in lst]) for lst in samples["hist_e_ids"]]

    def _truncate(self, lst):
        return lst[-self.max_len:] if len(lst) > self.max_len else lst

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "user_id": self.user_ids[idx],
            "label": self.labels[idx],
            "candidate_qid": self.candidates[idx],
            "q_ids": self.q_ids[idx],
            "q_correct": self.q_correct[idx],
            "l_ids": self.l_ids[idx],
            "e_ids": self.e_ids[idx],
        }


def collate_fn(batch):
    """把 list of dict pad 成 batch tensor，算 q_len/l_len/e_len。pad index = 0。"""
    q_lens = torch.tensor([len(b["q_ids"]) for b in batch], dtype=torch.long)
    l_lens = torch.tensor([len(b["l_ids"]) for b in batch], dtype=torch.long)
    e_lens = torch.tensor([len(b["e_ids"]) for b in batch], dtype=torch.long)

    def pad(seqs, max_len):
        out = torch.zeros(len(batch), max_len, dtype=torch.long)
        for i, s in enumerate(seqs):
            if s:
                out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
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
