## Context

- 上游：`kt3-data-processing` 产出 `samples.parquet`（string id + label + 各历史序列 + candidate_qid）
  与 `contents_meta.parquet`；`uniedurec-model` 产出 `UniEduRecModel`，其 forward 契约：
  `forward(user_id, q_ids, q_correct, l_ids, e_ids, candidate_qid, q_len, l_len, e_len) -> (B,1)`，
  pad index 统一 0、id 从 1 起。
- vocab universe（实测）：questions 13,169 / lectures 1,021 / explanations 9,534 / users = 样本内去重。
- 上游约束（已拍板，见 `openspec/specs/uniedurec-training/spec.md`）：BCEWithLogits；Embedding→Adagrad、
  其余→AdamW；固定 seed；V1 只验 one batch forward/backward + 一次 validation。

## Goals / Non-Goals

**Goals:**

- 打通 数据 → vocab → dataset → model → 双优化器 → BCE → validation(loss+AUC) 的完整闭环。
- 固定 seed 保证数据切分与 batch 顺序可复现。
- 定义清晰的数据入口与 run 接口，供本地冒烟与服务器全量复用同一代码。

**Non-Goals:**

- 不做正式评估（per-user holdout + 1:99 候选池 + 排序指标 → evaluation change）。
- 不做超参数搜索、不调参、不追求效果。
- 不做多 epoch 训练 / checkpoint / 分布式 / 混合精度（V1 信息流优先）。

## Decisions

### D1. 边界与数据流

本 change = vocab + dataset/collate + 双优化器 + 训练/验证闭环 + seed。读 `processed/samples.parquet`
+ contents 元数据，构造 `UniEduRecModel`（num_* 取自 vocab 大小），跑 one train step + 一次 validation。

### D2. 文件结构

```
src/training/
  __init__.py
  vocab.py      # string id → 1-based int index（index 0 = pad）
  dataset.py    # UniEduRecDataset + collate_fn（pad 到 batch max + 截断 + 映射）
  optimizer.py  # 双优化器分组（Embedding→Adagrad，其余→AdamW）
  trainer.py    # Trainer（train_step / validate）+ seed + BCE + AUC
  run_train.py  # CLI 入口：vocab → 载数据 → split → 1 train step → 1 validation
```

### D3. Vocab 建表

- question / lecture / explanation vocab：从 contents universe 建（questions.csv 的 question_id、
  lectures.csv 的 lecture_id、questions.csv 的 explanation_id 去重），保证负采样产生的任意 candidate_qid 都被覆盖。
- user vocab：从 samples.parquet 的 user_id 去重建（只覆盖训练子集用户）。
- 全部 1-based（index 0 保留 pad）；V1 内存 dict，不持久化。

### D4. Dataset 与 collate

- `UniEduRecDataset` 把 samples.parquet 载入内存（列转 list），`__getitem__` 用 vocab 映射为 int 列表。
- `collate_fn`：对 q/l/e 三序列各自 pad 到 batch max（pad=0），`q_correct` 转 long，`label` 转 float，
  计算 `q_len/l_len/e_len`。
- 序列截断到 `max_len`（默认 512），保留**最近**（最后）max_len 个事件；q/l/e 各自独立截断，
  q 的 (qid, correct) 平行同步截断。
- **理由**：position 表容量 512；next-question 更依赖近期历史。
- **备选**：保留最早（最前）512。否决 —— 近期行为信息量更高，且符合序列推荐惯例。

### D5. 双优化器

```python
sparse = [p for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters()]
dense  = 其余参数
opt_sparse = Adagrad(sparse, lr=0.01)
opt_dense  = AdamW(dense, lr=1e-3)
```

- **理由**：继承 TAAC 双优化策略（spec 明确要求）；embedding 用 Adagrad（sparse 更新友好），其余 AdamW。
- 具体 lr 为 V1 默认，不调参。

### D6. 可复现性

固定 `torch.manual_seed` + `numpy` + `random`；数据 train/val 切分用固定 seed；DataLoader 的
`generator` 固定。保证两次运行 loss 曲线一致。

### D7. 训练/验证切分

V1 用简单随机切分 train/val（比例 9:1，固定 seed）。正式 per-user holdout 归 evaluation change。
val 用于一次 loss/AUC 计算。

### D8. 损失与 AUC

- 损失：`BCEWithLogitsLoss`（model 输出 (B,1) logit vs (B,1) float label）。
- AUC：手写 rank-based binary AUC（Mann-Whitney U），不引入 sklearn；
  val 同时出现 0/1 两类（K=1 负采样保证），AUC 有定义。

### D9. V1 验收 run

`run_train.py`：建 vocab → 载 samples → split → 构造 model → 1 个 train step（forward+backward+step）
→ 一次 validate（no_grad 算 loss+AUC）→ 打印。这三点即 V1 验收判据（无 NaN/报错）。

### D10. 内存与规模

V1 Dataset 全量载入内存（pandas/pyarrow）。子集（8k 用户）可承载；全量若超内存，属后续优化
（streaming/sharded），V1 不实现。

## Risks / Trade-offs

- **[R1] 中断过的 samples.parquet 可能损坏** → 冒烟前用 `src.data.build` 重新生成小规模子集，不读旧文件。
- **[R2] 全量样本内存占用** → D10 已声明 V1 只做子集/小规模；全量留待优化。
- **[R3] 截断丢弃早期历史** → 属已知取舍，V1 不做消融；对信息流验证无影响。
- **[R4] AUC 手写实现边界** → 用成熟 Mann-Whitney 公式，单测覆盖（含全 0/全 1 退化返回 0.5）。

## Open Questions

- **[O1] lr 具体取值**：Adagrad 0.01 / AdamW 1e-3 为 V1 默认占位，正式实验再调。
- **[O2] train/val 比例**：9:1 为默认；正式评估（holdout）由 evaluation change 定义，此处仅 V1 验收用。
- **[O3] 归档策略**：与前两个 change 相同，主 spec 已存在，delta 以 ADDED 回填，归档时确认幂等。
