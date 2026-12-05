# UniEduRec V3 — 研究决策清单

状态：**已确认（V3.0）**——U7、时区口径已拍板
最后更新：2026-11-21
口径：只记录证据可追溯的结论；未验证项标为「待审计」。

---

## 0. 状态图例

| 标记 | 含义 |
|---|---|
| 【已确认】 | 来自 V3 决策，直接执行 |
| 【推荐方案】 | 当前建议，待批准 |
| 【待审计】 | 必须先有数据证据 |
| 【可选扩展】 | 不影响主任务 |

---

## 1. 【已确认】核心方向

1. 主方向：**Unified Heterogeneous Educational Resource Ranking**。
2. 候选空间：\(C = C_V \cup C_P\)，Video 与 Problem 同一排序空间。
3. 主任务：Global Next-Item Ranking。
4. VV/VP/PV/PP 是评估切片，不是四个独立任务。
5. 跨类型切换分析是诊断实验，不是主任务。
6. 核心资源：Video、Problem。Course 是上下文，不与二者并列。Concept / `context_id` 是待验证辅助信息。
7. 核心假设 H1（历史互补）、H2（结构保留）、H3（候选感知 multi-query）必须实验验证。

---

## 2. 【已确认】数据与行为规则

1. 主数据：MOOCCubeX。
2. 行为文件：`user-video.json`、`user-problem.json`。
3. Exercise 是 Problem 的上层结构，不是并列推荐资源。
4. Video / Problem 分别构造独立历史序列，保留类型语义。
5. 历史中保留真实重复交互。
6. `user-problem.json` 一条记录 = 一个 `(user, problem)`；`attempts` 聚合，**不得展开**。
7. `user-video.json` 需从 entry/segment 恢复实际观看行为。
8. `context_id` 不得未经语义验证当作 Concept。
9. Comment / Reply / Xiaomu 不进入核心行为序列。

---

## 3. 【推荐方案】数据口径

| 项目 | 推荐 | 依据 | 状态 |
|---|---|---|---|
| Video 主阈值 | ≥30s | 既有审计：1,582,281 事件，275,439 用户至少 1 条 | 【推荐】 |
| Video 敏感性 | ≥60s | 1,288,074 事件，247,807 用户 | 【推荐】 |
| 观看时长 | `union([start,end])` | 需核对 segment 重叠；主审计同时记录 sum 与 union | 【推荐】 |
| 事件时间 | entry 内最早有效 `local_start_time`；**UTC+8 操作口径** | 数据无时区元数据；小时分布证据 | 【已确认】 |
| Problem 事件 | 一条 `(user, problem)` | `log_id` 定义；重复作答在 `attempts` | 【已确认】 |
| 主切分 | Leave-Last-10：last 5 test，previous 5 valid | 用户级、严格时间序 | 【已确认】 |
| 补充切分 | 全局时间切分（仅 Problem-only） | 11–12 月仅 1 条视频 target | 【已确认】 |
| 候选负例 | 99 个 | 可用负例 p10=52,830 | 【已确认】 |
| Natural 协议 | 按候选池类型比例（**video 4.85%**，U7-B 训练样本池；all-time 4.95%） | 事件比例作补充 | 【已确认】 |
| Type-balanced | 50/50 | 检验跨类型排序 | 【已确认】 |
| 主 cohort | valid30≥5 且 problem≥10 | **64,062** | 【已确认】 |
| 极端用户 | 视频：valid30 事件宇宙（raw entry 不进入历史）；做题：不按 rows 过滤，必要时截断 | U2 审计 | 【已确认】 |
| 训练期边界 | **方案 B：所有用户的训练样本集合**；排除自身 valid/test | U7 已确认 | 【已确认】 |

---

## 4. 审计结果（本轮已出）

### U1 — `context_id` 语义

**结论：不能等同于 Concept；它是 exercise 级的变长数值 leaf 向量。**

证据：

| 事实 | 数值 |
|---|---:|
| problem 数 | 2,454,422 |
| 非空 context_id | 100% |
| 不同 context 向量 | **27,929** |
| exercise 数 | 358,267 |
| 每个 exercise 恰好一个 context 向量 | **358,267 / 358,267** |
| context 向量长度范围 | 1 – 318（不是固定 3-5） |
| 有 concept 链接的 problem | 19,983 |
| 有 concept 链接且能对上 context 的 concept | 12,403 |
| 其中只对应单一 context 向量的 concept 比例 | **69.5%** |
| 平均每个 concept 对应 context 向量数 | 1.52 |
| 样本 leaf id `8045581` 在 concept.json / concept-* 中的出现次数 | **0** |

解释：
- `context_id` 与 concept 有强关联（69.5%），但**没有随数据提供的 leaf→Concept 映射**；
- 它是 **exercise 级**，不是 problem 级；
- 可以作为「粗粒度 exercise 分组 / 伪 KC」候选，但**不能称为 Knowledge Concept**。

**处置建议**：主模型不使用 `context_id`；仅在 A6 消融中作为可选分组特征，且需在论文中明确其语义未验证。

### U12 — 文件完整性

已验证（SHA256）：

```
user-problem.json  22,453,311,654 bytes
  dd0d771f73263a218aaccf7340333627ef13e5f2ec4bc235ad0b339a13112e90
user-video.json     3,179,221,944 bytes
  d043f847b53cd5346d1d6c160796cc7aae98bee6843b7c22c5b27e32bd73c57c
MOOCCubeX.zip       5,417,724,736 bytes
  bd27c9e800d270e5dd54f000fbbb9b959c94f2f8306f09ae6b63a02c80932689
```

使用中的 zip 成员 CRC 全部通过：
`course.json`、`video.json`、`problem.json`、`user.json`、`concept.json`、
`exercise-problem.txt`、`video_id-ccid.txt`、`concept-video.txt`、`concept-problem.txt`。

zip 内已知损坏（预期）：
- `user-video.json` — local header 损坏
- `user-problem.json` — zlib `invalid block type`（约 129.4M 行处）
- `user-reply.txt` — local header 损坏

结论：**只用重下的两份 plain 文件 + 通过 CRC 的 zip 成员**；损坏 zip 仅保留作原始归档。

### U2–U8 — 已完成（U7 已确认方案 B）

| 审计 | 结论 |
|---|---|
| U2 | 视频 raw entry 极端账号在 valid30 口径下消失（>200 仅 6 人）；做题高活跃用户真实，不按 rows 过滤 |
| U3 | 重复 target **0.60%**（1,920/320,310，全部视频；做题 0）；排除后仍 5 条/人 |
| U4 | 视频 99.999% 在 2020；做题 2020-05–12；**文件顺序非时间序**，必须排序；时区按 UTC+8 |
| U5 | k=1 主（U7-B 训练样本）：68,766 video + 1,349,042 problem；main test 覆盖 98.23%（video 92.18%, problem 99.11%），cold-start 1.77% |
| U6 | Natural 池比例 video 4.95%；99 负例 p10 可用 52,830，0 用户不足 |
| U7 | S0 = **64,062**；Leave-Last-10 100% 可行；**已确认方案 B（训练样本集合）**；全局切分不能作统一主实验 |
| U8 | 排序后 target tie **0.049%** |

详见 `docs/V3_audit_report.md`。

### 决策记录 D1/D2（2026-11-21）

**D1 — U7 训练期资格边界：方案 B**
- 资格、流行度、候选池仅用所有用户训练样本；排除每个用户自己的 valid/test。
- 理由：全局截止覆盖率不足 / 自泄漏；全局时间切分无视频 target。
- 局限：用户级离线评估，不是严格全局时间因果；跨用户时间不对齐，论文必须如实说明，不得声称完全消除泄漏。
- 产物：`eligibility_*`、`popularity_*`、`candidate_pool_*` 分开保存。

**D2 — 视频时间口径：UTC+8 操作约定**
- 依据：小时分布（+8 后视频低谷 2–7、峰值 9–11/15–17，与做题作息一致）。
- 局限：原始数据无时区元数据；UTC+8 不是数据源确认的原始时区。
- 保留：原始时间戳不覆盖；UTC 口径统计保留为敏感性分析。

---

## 5. 审计关闭状态

### 5.1 已关闭（U1–U8、U12、U15）

| # | 结论 |
|---|---|
| U1 | `context_id` 为 exercise 级数值 leaf 向量，非 Concept |
| U2 | 视频用 valid30；做题不按 rows 过滤 |
| U3 | 重复 target 0.60%；主评估用首次消费 target |
| U4 | 2020 年数据；文件顺序非时间序；UTC+8 操作口径 |
| U5 | k=1 主（U7-B）：68,766 video + 1,349,042 problem（all-time 71,419 / 1,371,695） |
| U6 | Natural 4.85% video（U7-B；all-time 4.95%）；99 负例全部可行 |
| U7 | 方案 B：训练样本集合；跨用户时间局限已记录 |
| U8 | 排序后 tie 0.049% |
| U12 | SHA256/CRC 已验证；损坏 zip 成员已记录 |
| U15 | Baseline 适配见实验矩阵 |

### 5.2 可选扩展（默认不纳入主实验）

| # | 问题 | 当前状态 |
|---|---|---|
| U9 | Course 是否使用 | 映射 union 12.0%；默认不纳入主模型 |
| U10 | 内容特征 | 字幕 36.9% 课程 ccid；默认不纳入主模型 |
| U11 | score/attempts | 字段保留；默认不入模 |
| U13 | 词表与未知资源 | 训练期词表；测试期新资源不入候选池 |
| U14 | 序列长度截断 | video 100 / problem 200–500，待实现时扫描 |

---

## 6. 已被数据否决的假设（不再讨论）

| 假设 | 否决依据 |
|---|---|
| `context_id == Concept` | U1：无 leaf→Concept 映射；exercise 级；69.5% 关联但非同一 |
| Problem 358,265 | 实际 problem 2,454,422；358,265 是 exercise |
| Score 是主特征 | 53.1% null，其余集中在 0/1/2 |
| Comment/Reply 可作资源级序列 | Comment 挂 Course 级；Reply 仅 50,313 用户；链接表损坏 |
| Xiaomu 可进时间线 | 无时间戳 |
| Concept 全量可用 | concept-problem 仅 0.8% |
| Course 与 Video/Problem 平级 | Course 池 3,781；会造成更极端的 type prior |
| 模型可自主决定类型优先级 | 类型持久性 P(V\|V)=85.2%、P(V\|P)=0.7%（诊断数据） |

---

## 7. 决策状态

### 已拍板（2026-11-21）

1. **U7**：方案 B（训练样本集合）。
2. **时间口径**：视频 UTC+8 操作约定；原始时间戳保留。
3. 极端用户：视频 valid30 事件宇宙；做题不按 rows 过滤。
4. 重复 target：主评估只保留首次消费。
5. Natural 协议：候选池比例为主，事件比例为补充。
6. 切分：Leave-Last-10；test/valid 各 5 条。
7. 资源资格：k=1 主；k=5/10 鲁棒性。

### 仍可选（不影响契约冻结）

1. 是否保留 `context_id` 作为 A6 可选消融。
2. Baseline 范围：O3（DIN）/ O4（MBHT）是否加入。
3. U9–U14 可选扩展是否在核心实验后启用。
4. **Cold-start target 评估（已确认 2026-11-27）**：Filtered 主（严格分母 **312,760**）；
   Full 补充（**320,310**，cold-start 计 miss）。318,390 为非重复 main test，含 5,630 cold-start。
