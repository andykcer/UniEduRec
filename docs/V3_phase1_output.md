# UniEduRec V3 — Phase 1 数据预处理产物

状态：**完成**（2026-11-21）
输出目录：`data/processed/v3`
OpenSpec change：`v3-mooccubex-unified-ranking`（tasks 1.1–1.4、2.1–2.4 已完成）

---

## 1. 产物清单

| 文件 | 行数 | 大小 |
|---|---:|---:|
| `video_events.parquet` | 1,635,401 | 63 MB |
| `problem_events.parquet` | 133,384,333 | 1.8 GB |
| `catalog_video.parquet` | 2,801,289 | 87 MB |
| `catalog_problem.parquet` | 2,454,422 | 26 MB |
| `catalog_exercise.parquet` | 384,316 | 2.5 MB |
| `catalog_course.parquet` | 3,781 | 101 KB |
| `stats.json` | — | 2.6 KB |
| `manifest.json` | — | 1.8 KB |

---

## 2. 事件统计

### Video

```
users                       310,360
raw entries                  21,295,747
segments                     25,748,664
valid30 (union >= 30s)        1,635,401
valid60                       1,326,614
bad lines                     0
entries without timestamp     0
entries without ccid          776
entries without course        131,546  (8.0%)
out-of-range events           44
elapsed                       150.5 s
```

- 每个 entry 的观看时长用 `union([start,end])`；
- `ts_raw_epoch` 保留原始 epoch；`ts_utc8` / `ts_key` 为 UTC+8 操作口径；
- 每用户内按 `ts_key` 排序，排序违规 0；
- 课程映射为 **ccid 级**：`video_ccids_with_course = 158,152`，事件课程覆盖 ≈92.0%；
- 44 条 out-of-range 事件保留并计数，Phase 2 按 `ts_key ∈ [2019, 2021]` 过滤。

### Problem

```
rows                         133,384,333
users                        1,290,530
bad rows                     0
duplicate (user, problem)    0
noncontiguous user blocks    0
missing exercise             24,666,126  (18.5%)
missing course               120,480,433 (90.3%)
score null                   70,836,262  (53.1%)
attempts > 1                 5,266,957   (3.9%)
is_correct = 1               114,888,306 (86.1%)
time range                   2020-05-01 00:00:00 – 2020-12-14 04:00:23
max rows per user            22,743
elapsed                      1,562.1 s
```

- 一条 `(user, problem)` = 一个事件；`attempts` 聚合字段未展开；
- 文件顺序非时间序；每用户块内按 `submit_key` 排序，排序违规 0；
- `context_id` **不写入事件表**，保存在 `catalog_problem.parquet`，按 `exercise_id` 关联；
- 每用户块连续（noncontiguous = 0）。

---

## 3. Catalog 统计

```
courses                       3,781
course video resources        203,718
course exercise resources     67,325
video_ids with ccid           2,798,892
video_ids in catalog          2,801,289
video ccids with course       158,152
videos with subtitle          59,581
problems                      2,454,422
exercises in problem.json     358,267
exercises in course.json      67,325
exercise catalog              384,316
problems in course exercises  272,790
inconsistent exercise ctx     0
```

---

## 4. Schema

### `video_events.parquet`

```
user_id            string
video_id           string
ccid               string
course_id          string
ts_raw_epoch       int64
ts_utc8            string
ts_key             int64
watched_union_s    float32
watched_sum_s      float32
n_segments         int32
first_segment_ts   int64
```

### `problem_events.parquet`

```
user_id            string
problem_id         int64
submit_time        string
submit_key         int64
is_correct         int8
attempts           int16
score              float32
exercise_id        string
course_id          string
```

---

## 5. 校验结果

`scripts/validate_phase1.py`：

```
[OK] catalog_course: rows=3,781
[OK] catalog_problem: rows=2,454,422
[OK] catalog_video: rows=2,801,289
[OK] catalog_exercise: rows=384,316
[OK] video_events: rows=1,635,401
[OK] problem_events: rows=133,384,333
video within-user sort violations=0; problem (first 2M)=0
UTC+8 sample: 2020-05-02 22:52:24 expected 2020-05-02 22:52:24
attempts min=1 max=458
RESULT: PASS
```

---

## 6. 复现命令

```bash
# 全量
python -m src.data_mooccubex.run_phase1 \
  --out-root "data/processed/v3"

# 只重跑视频（复用 catalog，保留 problem 统计）
python -m src.data_mooccubex.run_phase1 \
  --out-root "data/processed/v3" \
  --reuse-catalogs --skip-problem

# 只重建 catalog（保留事件统计）
python -m src.data_mooccubex.run_phase1 \
  --out-root "data/processed/v3" \
  --skip-video --skip-problem

# 验证
python scripts/validate_phase1.py --root "data/processed/v3"
```

---

## 7. 已知说明

1. **时区**：UTC+8 是操作口径，原始数据无时区元数据；原始时间戳保留。
2. **out-of-range**：44 条视频事件超出 2019–2021；保留并计数，Phase 2 过滤。
3. **context_id**：仅存于 `catalog_problem`，不写入 1.33 亿行事件表；不是 Concept。
4. **课程映射**：`video_events.course_id` 与 `catalog_video.course_id` 均为 **ccid 级**；
   `problem_events.course_id` 为 exercise→course 的首个课程，完整列表见 `catalog_exercise`。
5. **problem 元数据缺失**：18.5% 的 problem 不在 `problem.json`；这些事件保留，`exercise_id` 为空。
   后续若需要内容/概念特征，只能在该子集上做。

---

## 8. 下一步

Phase 2：cohort + Leave-Last-10 + 资格/流行度（tasks §3）。
直接读取 `video_events.parquet` / `problem_events.parquet`，不再碰原始 JSON。
