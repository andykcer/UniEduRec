## 1. 指标实现

- [x] 1.1 `src/evaluation/metrics.py` 实现 HR@k / NDCG@k / MRR / AUC（rank-based，单 positive + 99 negative）

## 2. Holdout 切分与候选池

- [x] 2.1 `src/evaluation/split.py` per-user 时间序 holdout：test = 最后 min(5, N) 个 respond 事件
- [x] 2.2 `src/evaluation/pool.py` 1:99 候选池（1 positive + 99 全局负采样，≠ target，固定 seed）

## 3. 评估器

- [x] 3.1 `src/evaluation/evaluator.py` 复用 extract 提取序列 → 切分 → 构造候选池 → 批量评分 → 排名 → 聚合指标

## 4. CLI

- [x] 4.1 `src/evaluation/run_eval.py` 子集上跑通评估，打印 HR@1/5/10、NDCG@1/5/10、MRR、AUC

## 5. 验证

- [x] 5.1 单测：指标（含 rank 边界）、holdout 切分（test 数量 = min(5,N)）、候选池（大小 100、positive 在首位、negative≠positive）
- [x] 5.2 冒烟：小子集跑通评估管道，指标合法（有限、∈[0,1]），test 样本数 = Σ min(5, N)
