"""双优化器：nn.Embedding → Adagrad，其余 → AdamW（继承 TAAC 策略）。"""
import torch.nn as nn
from torch.optim import Adagrad, AdamW


def make_optimizers(model, sparse_lr=0.01, dense_lr=1e-3):
    """返回 (opt_sparse, opt_dense)。Embedding 权重归 sparse 组（Adagrad），其余归 dense 组（AdamW）。"""
    sparse_ids = set()
    for module in model.modules():
        if isinstance(module, nn.Embedding):
            for p in module.parameters():
                sparse_ids.add(id(p))

    sparse_params = [p for p in model.parameters() if id(p) in sparse_ids]
    dense_params = [p for p in model.parameters() if id(p) not in sparse_ids]

    opt_sparse = Adagrad(sparse_params, lr=sparse_lr)
    opt_dense = AdamW(dense_params, lr=dense_lr)
    return opt_sparse, opt_dense
