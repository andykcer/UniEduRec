# UniEduRec V3 — 实验矩阵与 Baseline 定义

状态：工作文档（随审计结果更新）
最后更新：2026-11-19

---

## 1. 任务与评估对象

### 1.1 主任务

对用户 \(u\)、目标时刻 \(t\)：

```
H_V(u,t), H_P(u,t)  = 严格早于 t 的 Video / Problem 历史
C(u,t)              = C_V ∪ C_P，排除已消费资源
s(u,r,t)            = F(H_V, H_P, x_r)
rank                = sort_{r ∈ C} s(u,r,t)
```

- Video 与 Problem 在同一候选空间内统一排序。
- VV / VP / PV / PP 是**评估切片**，由"目标前一个事件的类型 → 目标类型"定义。
- 跨类型切换分析仅作为诊断。

### 1.2 两个候选协议

| 协议 | 负例类型构成 | 用途 |
|---|---|---|
| **Natural** | 按**所有用户训练样本**候选池的资源类型比例 | 暴露 type prior |
| **Type-balanced** | Video / Problem 各 50% | 检验真实跨类型排序能力 |
| Event-ratio（补充） | 按训练样本事件类型比例 | 敏感性分析 |

**时间口径**：视频 epoch 按 **UTC+8** 操作约定转换；原始时间戳保留。UTC 口径统计作为敏感性分析。
**资格口径（U7 方案 B）**：eligibility/popularity/candidate pool 均只用所有用户训练样本，排除每个用户自己的 valid/test；论文需说明跨用户时间不对齐的局限。

**Cold-start 处理（已确认 2026-11-27）**：U7-B 训练样本池（k=1）下，main test 有 **1.77%**
的 target 资源不可排序（video 7.82%，problem 0.89%）。主表采用 **Filtered**（严格分母
**312,760** = 非重复且 eligible）并报告覆盖率；附录同时报 **Full**（**320,310**，cold-start 计 miss）。
318,390 是"非重复 main test"，其中 5,630 为 cold-start，不等同于严格 Filtered。

所有协议都必须在**同一个** Video ∪ Problem 候选空间中排序，不得拆成两次 typed ranking 再合并。

### 1.3 指标

- 主指标：`HR@5`, `HR@10`, `NDCG@5`, `NDCG@10`, `MRR`
- 分组：All / VV / VP / PV / PP
- 类型预测准确率：**仅辅助诊断**，不得替代资源排序指标
- 统计算法：固定 seed；报告 mean ± std（3–5 seeds）

---

## 2. 模型清单

### 2.1 必做 Baseline

| 编号 | 模型 | 输入 | 输出 | 说明 |
|---|---|---|---|---|
| B1 | Always-Problem | 无 | 对每个资源打分 | Problem 按训练样本流行度；Video 给 floor |
| B2 | Same-as-Previous-Type | 最近一次历史事件类型 | 对每个资源打分 | 同类型内按训练样本流行度；另一类型 floor |
| B3 | Type-Prior | 用户上下文 | 对每个资源打分 | `log P(type\|ctx) + log popularity(r\|type)` |
| B4 | Video-only | H_V | 对每个资源打分 | 无 H_P；Problem 给 floor |
| B5 | Problem-only | H_P | 对每个资源打分 | 无 H_V；Video 给 floor |
| B6 | SASRec (interleaved) | V/P 按时间交错 + type embedding | 对每个资源打分 | 对应 H2 的"简单交错" |
| B7 | Dual-stream (no cross) | H_V, H_P | 分别编码后普通融合 | 无跨序列交互 |
| B8 | UniEduRec | H_V, H_P | 双流 + 跨序列交互 + candidate-aware multi-query | 主模型 |

**B4/B5 必须同时报告两种评估：**
- `typed pool`：只在各自类型候选池内排序（单类型能力）
- `unified pool`：在统一池内排序（跨类型能力）
不得把这两组结果混在同一列比较。

### 2.2 可选 Baseline

| 编号 | 模型 | 加入条件 |
|---|---|---|
| O1 | BERT4Rec | 核心实验完成后 |
| O2 | GRU4Rec | 同上 |
| O3 | DIN | 需要防守"target attention 增量"质疑时 |
| O4 | MBHT | 多行为方法学对照 |
| O5 | TOME | 多类型层级对照（改为 Video/Problem 两层） |

**原则**：不为增加模型数量牺牲公平性；所有模型共享同一 cohort、切分、候选资格、负样本和指标。

### 2.3 Baseline 的资源级打分定义（必须写进实现）

所有 baseline 必须能对**单个资源**输出一个分数：

```
score(r | u) ∈ R
```

- `floor` 使用固定常数（如 −1e9），并在论文中说明。
- 同类型内部排序：按训练样本流行度（交互次数），tie-break 用 item_id 升序。
- 类型先验：从训练样本估计，不得使用测试期事件。
- 所有分数在同一候选池上排序，不得先选类型再在类型内排序（除 B1/B2/B3 本身作为"类型先验 baseline"外）。

---

## 3. 实验一：Dataset and Task Analysis

**目的**：证明任务非平凡、协议公平、数据分布已被理解。

| 内容 | 具体输出 |
|---|---|
| 数据完整性 | 文件 SHA256、zip 成员 CRC、坏行统计 |
| Cohort | 各活跃度阈值下的用户数、事件数、序列长度分位 |
| 行为分布 | Video/Problem 事件比例、时间分布、长尾 |
| 序列长度 | Video/Problem 各自 P50/P75/P90/P95/P99 |
| 用户重叠 | 双向重叠用户数、双向活跃度 |
| 类型转移 | VV/VP/PV/PP 转移矩阵、类型持久性 |
| 候选池 | k=1/3/5/10/20 下的池大小、测试正样本覆盖率 |
| 负采样 | Natural / Type-balanced 的实际构成 |
| 重复目标 | 重复 target 比例、排除后的测试样本损失 |

**关键结论必须包含**：`same-as-previous-type` 能拿到多少类型准确率，以及它作为资源排序 baseline 的实际 HR/NDCG。

---

## 4. 实验二：Main Recommendation Performance

### 4.1 主表结构

行 = 模型；列 = 协议 × 切片 × 指标。

| Model | Natural HR@5 | Natural HR@10 | Natural NDCG@5 | Natural NDCG@10 | Natural MRR | Balanced HR@5 | ... | VP HR@5 | PV HR@5 | PP HR@5 |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Always-Problem | | | | | | | | | | |
| Same-as-Previous-Type | | | | | | | | | | |
| Type-Prior | | | | | | | | | | |
| Video-only (typed) | | | | | | | | — | — | — |
| Video-only (unified) | | | | | | | | | | |
| Problem-only (typed) | | | | | | | | — | — | — |
| Problem-only (unified) | | | | | | | | | | |
| SASRec (interleaved) | | | | | | | | | | |
| Dual-stream (no cross) | | | | | | | | | | |
| UniEduRec | | | | | | | | | | |

补充列：
- VV / VP / PV / PP 的 HR@10 与 NDCG@10
- Type accuracy（辅助）
- 有效候选数（实际负例数，若不足 99 必须报告）

### 4.2 必须回答

- 统一排序是否优于 typed-only？
- 统一排序是否优于双流无交互？
- 双流是否优于交错单序列（H2）？
- 视频历史是否帮助 Problem 预测，反之亦然（H1）？
- Candidate-aware multi-query 是否优于全局表示（H3）？

---

## 5. 实验三：Ablation Study

| 编号 | 消融 | 设置 | 假设 |
|---|---|---|---|
| A1 | 历史互补 | Problem 目标：H_P vs H_P+H_V；Video 目标：H_V vs H_V+H_P | H1 |
| A2 | 结构保留 | 交错单序列 vs 双流独立编码 | H2 |
| A3 | 候选感知 multi-query | 全局表示 vs 单 query vs 双历史多 query | H3 |
| A4 | 资源表示 | 纯 ID vs ID + 结构化属性 | 表示选择 |
| A5 | 序列长度 | 最近 N / 固定 N / 长序列截断 + 短序列完整 | 长度失衡 |
| A6 | 知识层（可选） | 无 vs `context_id`（**仅在 U1 语义审计后**） | 辅助信息 |

**A1 是核心**：如果 `H_P+H_V` 不优于 `H_P`，或 `H_V+H_P` 不优于 `H_V`，H1 不成立，论文主叙事需要调整。

---

## 6. 实验四：Type Transition Analysis（诊断）

不作为主任务，但必须报告：

| 内容 | 指标 |
|---|---|
| 转移矩阵 | VV/VP/PV/PP 计数与比例 |
| 类型持久性 | P(next=V\|cur=V), P(next=V\|cur=P) |
| 切换预测 | AUC, PR-AUC, F1（稀有类） |
| 会话边界 | 30/60 分钟间隔下的切换率 |
| 与推荐指标的关系 | 切换样本上的 HR/NDCG |

---

## 7. 实验五：Robustness and Efficiency

| 维度 | 设置 |
|---|---|
| Video 阈值 | ≥30s（主）/ ≥60s / ≥300s |
| 极端用户 | 不过滤 / 过滤 >200 / 过滤 >500 / 截断到 200 |
| 候选资格 | k=1/3/5/10/20 |
| 候选协议 | Natural / Type-balanced / Event-ratio |
| 负采样 | uniform / popularity-based |
| 序列长度 | P90 / P95 / P99 截断 |
| 用户活跃度 | 冷启动（<5 事件）/ 中等 / 高活跃 |
| 随机种子 | 3–5 seeds，mean ± std |
| 效率 | 参数量、训练时间、显存、打分延迟 |

---

## 8. 公平性与可复现规则

1. 所有模型使用同一 cohort、同一 split、同一候选资格、同一负样本文件。
2. 负样本落盘保存；所有模型读取同一份。
3. 资源资格、流行度、类型先验只用**所有用户训练样本**，排除每个用户自己的 valid/test；论文说明跨用户时间不对齐的局限。
4. 测试期未知资源处理规则必须明确（默认：不进入候选池）。
5. typed-only 与 unified-pool 结果分表或明确标注，不得混报。
6. 类型预测准确率不得替代资源排序指标。
7. 若负例不足 99，报告实际数量，不得重复采样凑数。
8. 每个统计数字必须能追溯到脚本、原始文件和口径。
