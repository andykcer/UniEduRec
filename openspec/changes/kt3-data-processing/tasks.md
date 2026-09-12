## 1. 项目骨架与配置

- [x] 1.1 建立 `src/data/` 包结构（`__init__.py`、`config.py`、`contents.py`、`extract.py`、`sample.py`、`subset.py`、`build.py`）与 `tests/` 目录
- [x] 1.2 `config.py` 声明路径常量、`seed=42`、`V1_USER_COUNT=8000`、`MIN_HISTORY=10`、`K=1`
- [x] 1.3 声明依赖（pyarrow、pandas）并给出可复现环境说明

## 2. 元数据加载

- [x] 2.1 `contents.py` 读 `contents/questions.csv` 建 `question_id → correct_answer` 映射
- [x] 2.2 `contents.py` 输出 `contents_meta.parquet`（question_id/bundle_id/explanation_id/part/tags/deployed_at，不含 correct_answer）

## 3. 三序列提取与 correctness

- [x] 3.1 `extract.py` 按 `timestamp` 升序排序单用户日志，按前缀+action 规则提取 S_Q/S_L/S_E
- [x] 3.2 `extract.py` 对 respond 事件推导 correctness，非法/缺元数据 respond 丢弃并记录日志

## 4. 样本构造

- [x] 4.1 `sample.py` 构造 positive 样本（前置 S_Q 长度 ≥ 10、严格早于 target 的历史切分）
- [x] 4.2 `sample.py` 实现 K=1 全局负采样（≠ positive、不过滤历史、共享历史列）

## 5. 子集抽样与编排输出

- [x] 5.1 `subset.py` 用固定 seed 确定性抽 8000 用户
- [x] 5.2 `build.py` 流式遍历子集用户，用 `ParquetWriter` 写行式 `samples.parquet`

## 6. 验证

- [x] 6.1 单测覆盖 extract（三序列提取/丢弃规则）、sample（样本构造/负采样）、subset（可复现）
- [x] 6.2 冒烟：跑通 V1 子集，校验 Parquet schema 与无泄漏（candidate 列不含 correctness/correct_answer）
