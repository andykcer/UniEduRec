"""Trainer：train_step / validate / fit + seed + BCE + 手写 AUC + 设备管理。"""
import random

import numpy as np
import torch
import torch.nn as nn

from .optimizer import make_optimizers


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device=None):
    """解析设备：显式传入 > 自动检测 cuda > cpu。"""
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def binary_auc(scores, labels):
    """rank-based Mann-Whitney AUC；某类缺失时返回 0.5。"""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(scores)
    sorted_scores = scores[order]

    ranks = np.empty(len(scores), dtype=float)
    i = 0
    while i < len(scores):
        j = i
        while j < len(scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0  # 平均秩（1-based，并列取平均）
        i = j

    pos_rank_sum = ranks[labels == 1].sum()
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


class Trainer:
    def __init__(self, model, seed=42, device=None):
        set_seed(seed)
        self.device = get_device(device)
        self.model = model.to(self.device)  # 先移设备，再建优化器（优化器持有参数引用）
        self.criterion = nn.BCEWithLogitsLoss()
        self.opt_sparse, self.opt_dense = make_optimizers(self.model)

    def _move(self, batch):
        return {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

    def _forward(self, batch):
        return self.model(
            batch["user_id"], batch["q_ids"], batch["q_correct"],
            batch["l_ids"], batch["e_ids"], batch["candidate_qid"],
            batch["q_len"], batch["l_len"], batch["e_len"],
        )

    def train_step(self, batch):
        self.model.train()
        batch = self._move(batch)
        out = self._forward(batch).squeeze(1)
        loss = self.criterion(out, batch["label"])
        self.opt_sparse.zero_grad()
        self.opt_dense.zero_grad()
        loss.backward()
        self.opt_sparse.step()
        self.opt_dense.step()
        return loss.item()

    @torch.no_grad()
    def validate(self, loader):
        self.model.eval()
        losses = []
        scores_all = []
        labels_all = []
        for batch in loader:
            batch = self._move(batch)
            out = self._forward(batch).squeeze(1)
            loss = self.criterion(out, batch["label"])
            losses.append(loss.item())
            scores_all.append(out.cpu().numpy())
            labels_all.append(batch["label"].cpu().numpy())
        avg_loss = float(np.mean(losses))
        auc = binary_auc(np.concatenate(scores_all), np.concatenate(labels_all))
        return avg_loss, auc

    def fit(self, train_loader, val_loader, epochs, ckpt_path=None, log_every=1):
        """多 epoch 训练循环，逐 epoch 输出 train/val loss + AUC，可选存 checkpoint。"""
        for ep in range(epochs):
            self.model.train()
            epoch_losses = []
            for batch in train_loader:
                epoch_losses.append(self.train_step(batch))
            train_loss = float(np.mean(epoch_losses))
            val_loss, auc = self.validate(val_loader)
            if (ep + 1) % log_every == 0:
                print(f"epoch {ep + 1}/{epochs}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} auc={auc:.4f}")
            if ckpt_path:
                self.save_checkpoint(ckpt_path, ep + 1)

    def save_checkpoint(self, path, epoch):
        torch.save({
            "model": self.model.state_dict(),
            "sparse_opt": self.opt_sparse.state_dict(),
            "dense_opt": self.opt_dense.state_dict(),
            "epoch": epoch,
        }, path)

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.opt_sparse.load_state_dict(ckpt["sparse_opt"])
        self.opt_dense.load_state_dict(ckpt["dense_opt"])
        return ckpt["epoch"]
