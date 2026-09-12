## 1. Vocab 建表

- [x] 1.1 `src/training/vocab.py` 从 contents 建 question/lecture/explanation vocab，从 samples 建 user vocab（1-based，index 0 = pad）

## 2. Dataset 与 collate

- [x] 2.1 `src/training/dataset.py` `UniEduRecDataset` 载入 samples.parquet 并按 vocab 映射为 int 列表
- [x] 2.2 `collate_fn` 三序列 pad 到 batch max（pad=0）、`q_correct` 转 long、`label` 转 float、算 q_len/l_len/e_len
- [x] 2.3 序列截断到 max_len（默认 512），保留最近事件，q 的 (qid, correct) 平行截断

## 3. 双优化器

- [x] 3.1 `src/training/optimizer.py` 参数分组：Embedding→Adagrad，其余→AdamW

## 4. 训练/验证闭环

- [x] 4.1 `src/training/trainer.py` `train_step`（forward + BCEWithLogits + backward + step）+ `validate`（loss + 手写 AUC）
- [x] 4.2 固定 seed（torch/numpy/random + split + DataLoader generator）
- [x] 4.3 `run_train.py` CLI：vocab → 载数据 → split → 1 train step → 1 validation，打印 loss/AUC

## 5. 验证

- [x] 5.1 单测：vocab 映射（含 index 0 保留）、collate pad/长度、双优化器分组、AUC（含全 0/全 1 退化）
- [x] 5.2 冒烟：用小规模 samples.parquet 跑通 one batch forward/backward + 一次 validation（loss/AUC 有限、无 NaN）
