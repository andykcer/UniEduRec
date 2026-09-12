## 1. Trainer 扩展

- [x] 1.1 `trainer.py` 新增 `fit(train_loader, val_loader, epochs, ...)` 多 epoch 循环 + per-epoch 日志
- [x] 1.2 `trainer.py` 新增 `save_checkpoint` / `load_checkpoint`（模型 + 双优化器 + epoch）

## 2. 时间序切分

- [x] 2.1 `split.py` 行序切分：每用户 hold out 最后 min(5, N) 个 positive（含配对 negative），返回 train/val 索引

## 3. 编排入口

- [x] 3.1 `train_loop.py` `run_experiment()`：extract → build_vocabs_and_model → 载样本 → 切分 → fit → evaluate_users
- [x] 3.2 `train_loop.py` CLI（--users/--epochs/--ckpt-path/--seed 等）

## 4. 验证

- [x] 4.1 单测：切分（每用户 hold out 数量 = min(5,N)、train 不含 test 索引）、checkpoint（save/load 往返一致、loss 可继续）
- [x] 4.2 冒烟：小子集多 epoch 训练，loss 有限、训练后评估指标合法（HR/NDCG/MRR/AUC ∈ [0,1]）
