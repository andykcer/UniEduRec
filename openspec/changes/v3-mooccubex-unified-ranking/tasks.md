## 1. 工程基线与归档

- [x] 1.1 将 V1 specs / archived changes 标记为 V1-historical（不删除）
- [x] 1.2 新建 `src/data_mooccubex/`、`src/model_v3/`、`src/baselines/`、`src/evaluation_v3/`
- [x] 1.3 更新 OpenSpec 项目 context 到 V3（MOOCCubeX + 统一排序）
- [x] 1.4 确认数据 checksum 与 manifest

## 2. 数据预处理

- [x] 2.1 流式抽取 Video 事件（valid30 = union ≥30s；UTC+8；原始时间戳保留）
- [x] 2.2 流式抽取 Problem 事件（attempts 不展开）
- [x] 2.3 构建资源表：video_id→ccid、problem→exercise→course、context_id
- [x] 2.4 输出事件表、资源表、统计报告与 manifest

## 3. Cohort 与切分

- [x] 3.1 构造 S0 cohort（valid30≥5 且 problem rows≥10）
- [x] 3.2 Leave-Last-10：last 5 test、previous 5 validation
- [x] 3.3 每个 target 的历史严格早于 target
- [x] 3.4 重复 target 处理（主评估只用首次消费）

## 4. 候选池与负采样

- [x] 4.1 `eligibility_video` / `eligibility_problem`（所有用户训练样本，排除自身 valid/test）
- [x] 4.2 `popularity_video` / `popularity_problem` 分开保存
- [x] 4.3 构造 `candidate_pool_*`（排除已消费、无交互、无 ID 映射）
- [x] 4.4 负采样：Natural / Type-balanced（Event-ratio 作为后续敏感性）；99 负例；落盘
- [x] 4.5 检查负例不足 99 的情况并报告

## 5. 核心 Baseline

- [x] 5.1 统一 `score_candidates` 接口
- [x] 5.2 Always-Problem / Same-as-Previous-Type / Type-Prior
- [x] 5.3 Video-only / Problem-only（typed + unified 两种评估）
- [x] 5.3b 额外简单可训练 baseline：MF（验证训练/评估流程）
- [x] 5.4 SASRec（交错序列）
- [x] 5.5 Dual-stream（无跨序列交互）

## 6. UniEduRec 双流编码

- [x] 6.1 Video / Problem 独立 encoder
- [x] 6.2 长度处理与截断
- [x] 6.3 用户表示与跨序列交互（candidate 查询两类历史）

## 7. Candidate-aware Multi-Query

- [x] 7.1 `q_r`：候选对 H_V 与 H_P 分别 attention
- [x] 7.2 融合 `e_r, z_u, h_{r,V}, h_{r,P}`
- [x] 7.3 统一打分头
- [ ] 7.4 开关：global / single-query / multi-query

## 8. 训练与评估集成

- [ ] 8.1 复用 optimizer / train loop / trainer / metrics
- [x] 8.2 训练入口与 checkpoint
- [x] 8.3 评估入口（All / VV / VP / PV / PP）
- [ ] 8.4 3–5 seeds，mean ± std

## 9. 实验

- [ ] 9.1 Dataset & Task Analysis
- [ ] 9.2 Main Recommendation Performance（Natural + Type-balanced）
- [ ] 9.3 Ablation：H1 历史互补、H2 结构保留、H3 multi-query、表示、长度、知识层
- [ ] 9.4 Type Transition Analysis（诊断）
- [ ] 9.5 Robustness & Efficiency

## 10. 验证

- [ ] 10.1 数据行数/事件数与审计报告一致
- [ ] 10.2 无测试期信息进入资格/流行度
- [ ] 10.3 所有模型共享同一 cohort/split/候选/负例/seed
- [ ] 10.4 `openspec validate v3-mooccubex-unified-ranking`
