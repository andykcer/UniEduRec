# UniEduRec

**Unified Multi-Sequence Modeling for Heterogeneous Educational Resource Recommendation**

UniEduRec is a research codebase for next-item recommendation over **Video ∪ Problem** educational resources from [MOOCCubeX](https://github.com/THU-KEG/MOOCCubeX). The model keeps two type-specific behavior histories, encodes them independently with Transformer encoders, and lets each candidate resource retrieve relevant evidence from **both** histories through a candidate-aware query.

> **Release status:** V0.0. This repository is the cleaned public research-code release, not a mirror of the local experiment workspace. Datasets, checkpoints, logs, and intermediate artifacts are not included.

---

## Project Overview

### Research problem

A learner's activity contains heterogeneous resources:

- **Video** watching;
- **Problem** solving.

These are not two independent recommendation tasks. UniEduRec treats them as one candidate space and asks:

> Given a user's Video history and Problem history, rank a mixed set of Video and Problem candidates with one model and one scoring function.

Course is a context of a Video; Exercise is an organizational context of a Problem. Neither Course nor Exercise is a third candidate type.

### What is implemented in V0.0

- U7 cohort and Leave-Last-10 split;
- Video and Problem histories encoded by independent Transformers;
- Candidate-aware query over both histories;
- Course / Exercise side embeddings and target-relative age buckets (full feature configuration);
- concatenation + MLP fusion;
- one shared Video/Problem scoring head;
- BPR training with 1 positive + 99 negatives;
- Natural and Type-balanced 1:99 sample protocols;
- Filtered/Full metric reporting.

The current model is **not** a multi-query model, does **not** have encoder-stage cross-sequence attention, and does **not** have a dynamic candidate-conditioned gate. Those are research directions, not V0.0 features.

---

## Key Features

- **Heterogeneous candidate space:** Video and Problem in one ranking list.
- **Dual-stream sequence modeling:** separate Video / Problem Transformer encoders.
- **Candidate-aware retrieval:** each candidate has one query that attends to both histories.
- **Rich resource context:** Course for Video, Exercise for Problem, optional target-relative age.
- **Unified scoring:** shared score head across resource types.
- **Reproducible evaluation:** 1 positive + 99 negatives; Filtered / Full; HR, NDCG, MRR.
- **Baseline code:** MF, SASRec, Dual-stream, and simple popularity/type-prior scorers used in the research record.

---

## Architecture

```mermaid
flowchart TB
    subgraph H["History inputs"]
        V["Video history: item, type, position, Course, age"]
        P["Problem history: item, type, position, Exercise, age"]
    end
    VE["Video Transformer Encoder<br/>2 layers · d=64 · 4 heads"]
    PE["Problem Transformer Encoder<br/>2 layers · d=64 · 4 heads"]
    HV["H_V (B,L,64)"]
    HP["H_P (B,L,64)"]

    C["Candidate r<br/>item, type, Course/Exercise"]
    ER["e_r (B,K,64)"]
    Q["q_r = W_q e_r<br/>one query per candidate"]
    AV["Candidate → Video<br/>additive attention"]
    AP["Candidate → Problem<br/>additive attention"]
    HVR["h_V^r (B,K,64)"]
    HPR["h_P^r (B,K,64)"]
    U["User embedding z_u (B,K,64)"]
    F["concat [e_r,z_u,h_V^r,h_P^r]<br/>4d → d → d"]
    S["Shared score head<br/>d → d → 1"]
    O["scores (B,K)"]

    V --> VE --> HV
    P --> PE --> HP
    C --> ER --> Q
    Q --> AV
    Q --> AP
    HV --> AV
    HP --> AP
    AV --> HVR
    AP --> HPR
    ER --> F
    HVR --> F
    HPR --> F
    U --> F
    F --> S --> O
```

### Inputs

The public training path uses `B` users, history length `L=50`, and `K` candidates (`K=100` during training/evaluation in this code).

| Input | Shape | Meaning |
|---|---|---|
| `v_items` / `p_items` | `(B,L)` | item indices; 0 padding |
| `v_types` / `p_types` | `(B,L)` | 0=Video, 1=Problem |
| `v_mask` / `p_mask` | `(B,L)` | True for non-padding history |
| `v_age` / `p_age` | `(B,L)` | target-relative age bucket |
| `cand_items` | `(B,K)` | candidate item indices |
| `cand_types` | `(B,K)` | candidate types |
| `user_idx` | `(B,)` | user index |

Candidate resources use ID, type, and Course/Exercise context. Candidates do **not** use position or age.

### Encoding and scoring

For the full feature configuration:

```text
x_v = item_emb + type_emb + position_emb + Course_proj + age_emb
x_p = item_emb + type_emb + position_emb + Exercise_proj + age_emb

H_v = TransformerEncoder_v(x_v)   # (B,L,64)
H_p = TransformerEncoder_p(x_p)   # (B,L,64)

e_r = item_emb + type_emb + Course/Exercise context   # (B,K,64)
q_r = W_q e_r                                         # (B,K,64)

h_v = attention(q_r, H_v)   # (B,K,64)
h_p = attention(q_r, H_p)   # (B,K,64)

z_r = MLP([e_r, z_u, h_v, h_p])   # (B,K,256) -> (B,K,64)
score = shared_head(z_r)           # (B,K)
```

The candidate-to-history operation is **single-head additive attention**, not Transformer multi-head attention and not Multi-Query Attention (MQA). Both Video and Problem candidates query both histories.

### Training

```text
loss = -log sigmoid(score_positive - score_negative).mean()
```

The training batches contain one positive and 99 negatives.

### Parameter budget

For the full feature checkpoint used in the historical Phase 8D experiments:

- total parameters: **106,650,113**;
- item embedding dominates because the candidate/item vocabulary is large;
- the code is intentionally small in Transformer/Fusion modules; checkpoints are not included.

---

## Dataset

UniEduRec uses **MOOCCubeX**, a third-party educational dataset maintained by THU-KEG.

- Official repository: <https://github.com/THU-KEG/MOOCCubeX>
- Official data base URL used by the MOOCCubeX download script:

```text
https://lfs.aminer.cn/misc/moocdata/data/mooccube2/<relative-path>
```

The URL pattern was verified for the required files during this release audit. Use the official repository and its download script as the source of truth.

> **Users must download MOOCCubeX themselves. The dataset is not included in this repository. Do not re-upload the dataset to this repository.**

See [docs/DATASET_SETUP.md](docs/DATASET_SETUP.md) for the exact required/optional file list, directory layout, download commands, zip packaging requirement, and the lightweight checker.

### Required raw files

The current Phase 1 pipeline reads catalog entities from `MOOCCubeX.zip` and event files from the raw root:

```text
data/MOOCCubeX/
├── MOOCCubeX.zip                    # must contain MOOCCubeX/entities/... and MOOCCubeX/relations/video_id-ccid.txt
└── relations/
    ├── user-video.json
    └── user-problem.json
```

Required zip members:

```text
MOOCCubeX/entities/course.json
MOOCCubeX/entities/video.json
MOOCCubeX/entities/problem.json
MOOCCubeX/relations/video_id-ccid.txt
```

`relations/exercise-problem.txt`, concept files, course-field, user profile, comments, replies, and prerequisites are optional for the current V0.0 public pipeline. They are used only in optional research/audit directions.

### Dataset checks

```bash
python scripts/check_dataset.py --raw-root data/MOOCCubeX
```

The checker only inspects file existence, empty files, zip member names, and external event files. It does **not** load the large JSON files into memory.

### Dataset license and citation

MOOCCubeX is governed by its own official terms. This repository does not grant rights to redistribute the dataset. Please follow the official MOOCCubeX documentation and cite the MOOCCubeX paper when using the data.

---

## Installation

### Requirements

Tested with:

- Python **3.10**
- PyTorch **2.14.0+cu126** in the original conda environment; a CPU PyTorch build is also supported by the code
- CUDA **12.6** for GPU training
- `numpy`, `pandas`, `pyarrow`, `pytest`

### Windows + Conda

```bash
git clone https://github.com/andykcer/UniEduRec.git
cd UniEduRec

conda create -n uniedurec python=3.10 -y
conda activate uniedurec

# Choose one PyTorch installation path:
# GPU (CUDA 12.6):
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
# or CPU:
# pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

### Linux

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### Verify

```bash
python -c "import torch, pyarrow, pandas, numpy; print(torch.__version__, torch.cuda.is_available())"
pytest -q
```

`pytest` is currently configured for the public V3 tests only (see `pytest.ini` and `.gitignore`).

---

## Configuration

The public commands use explicit data/output arguments; no author-machine path is required:

```text
data/MOOCCubeX/              raw MOOCCubeX files
data/processed/v3/           generated data and experiment outputs
logs/                        optional training logs
```

`configs/phase8/m1a.yaml` documents the full-feature configuration used by the historical Phase 8D experiment. CLI arguments take precedence for the public data paths.

For a different output location:

```bash
python scripts/run_phase4.py --root /path/to/processed/v3
python scripts/phase8d_run_all.py --data-root /path/to/processed/v3 \
  --out-dir /path/to/processed/v3/phase8d_factorial_experiments \
  --log-dir /path/to/logs/phase8d
```

GPU selection is automatic (`cuda` if available, otherwise CPU). Use the standard `CUDA_VISIBLE_DEVICES` environment variable to select a device.

---

## Data Preparation

Run the stages in order. The commands below assume the repository root as the working directory.

### 1. Phase 1: catalogs, event extraction, stats

```bash
python -m src.data_mooccubex.run_phase1 \
  --raw-root data/MOOCCubeX \
  --out-root data/processed/v3
```

This creates catalog parquet files, event tables, `stats.json`, and `manifest.json`.

### 2. Phase 2: U7 cohort and Leave-Last-10 targets

```bash
python -m src.data_mooccubex.phase2 \
  --root data/processed/v3
```

### 3. Phase 3: candidate pool and 1:99 samples

```bash
python -m src.data_mooccubex.phase3 \
  --root data/processed/v3 --seed 2026 --n-neg 99
```

### 4. Phase 4: item/user maps and training pairs

```bash
python scripts/run_phase4.py --root data/processed/v3
```

### 5. Validate

```bash
python scripts/validate_phase1.py --root data/processed/v3
python scripts/validate_phase2.py --root data/processed/v3
python scripts/validate_phase3.py --root data/processed/v3
```

The exact historical row counts and protocol definitions are documented in `docs/V3_data_contract.md`, `docs/V3_phase1_output.md`, `docs/V3_phase2_output.md`, and `docs/V3_phase3_output.md`.

---

## Training

The historical full-feature experiment is reproduced by the Phase 8D entrypoint:

```bash
python scripts/phase8d_run_all.py \
  --data-root data/processed/v3 \
  --out-dir data/processed/v3/phase8d_factorial_experiments \
  --log-dir logs/phase8d_factorial
```

This runs the four feature configurations and three paired seeds used in the research record. It evaluates validation after each epoch and Test after training. Checkpoints and logs stay under the chosen output/log directories.

For a preflight check only:

```bash
python scripts/phase8d_run_all.py \
  --data-root data/processed/v3 \
  --preflight-only
```

The entrypoint refuses to overwrite an existing completed Phase 8D run unless `--resume` is used for an incomplete run.

---

## Evaluation

Evaluation is integrated into the training entrypoint:

- validation: `phase3/samples_natural_valid.parquet`;
- test: `phase3/samples_natural_test.parquet`;
- each target: 1 positive + 99 negatives;
- metrics: HR@5, HR@10, NDCG@5, NDCG@10, MRR;
- Filtered and Full denominators are both written.

The reported metric is **1:99 sampled ranking**, not full-catalog ranking. Do not describe it as ranking over the entire Video/Problem catalog.

The baseline reassessment script used for the historical Phase 6.7 table is included for code transparency, but it expects the original baseline checkpoints and processed data; those artifacts are not distributed in this repository.

---

## Experimental Results

> **All reported results are from historical experimental phases.** They are presented for research transparency and should not be interpreted as the final performance of the ongoing V3 architecture. Different phases used different model states and, in some cases, different checkpoint-selection procedures.

### Phase 6.7 — Unified Test Results (Natural–Filtered)

| Model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| MF v2 | 0.676257 | 0.716655 | 0.619771 | 0.632855 | 0.614686 |
| Dual-stream full | 0.787067 | 0.834224 | 0.689052 | 0.704424 | 0.667771 |
| UniEduRec Phase 6 | 0.799703 | 0.846723 | 0.706895 | 0.722221 | 0.687142 |
| Course Phase 6.5 | 0.805154 | 0.850416 | 0.709855 | 0.724588 | 0.688765 |
| SASRec full | 0.856478 | 0.884493 | 0.798070 | 0.807190 | 0.785695 |

**Caveat:** This is a Phase 6.7 historical result, not the final V3 result. SASRec/Dual-stream checkpoints were selected using only the first 20k validation targets; per-epoch weights are unavailable for full-validation reselection. Do not claim that all models used identical checkpoint selection.

### Phase 8D — Feature Attribution

HR@5, Natural random negative sampling, three seeds:

| Model | HR@5 (Mean ± Std) |
|---|---:|
| Base Dual-stream (M0) | 0.7897 ± 0.0097 |
| Side-only | 0.8944 ± 0.0110 |
| Time-only | 0.8371 ± 0.0018 |
| Full | 0.9257 ± 0.0021 |

- Side-only vs M0: **+10.47 percentage points**;
- Time-only vs M0: **+4.74 percentage points**;
- Full vs M0: **+13.60 percentage points**.

Subsequent matched-negatives diagnostics found that the time-feature benefit depends on resource type and sampling protocol; it is not a stable universal gain. These results should not be merged with the Phase 6.7 table into one unqualified ranking.

---

## Reproducibility

The current frozen V3 protocol is:

- cohort: **64,062 users**;
- **Leave-Last-10** per user:
  - last 5 events → Test;
  - previous 5 → Validation;
  - earlier events → Train;
- history strictly before the target event;
- candidate space: Video ∪ Problem;
- main negative protocol: **Natural**, 1 positive + 99 negatives per target;
- diagnostic protocol: Type-balanced (49 Video + 50 Problem);
- metrics evaluated on a **1:99 sampled candidate set**, not full catalog.

The historical Phase 6.7 and Phase 8D experiments must not be assumed to use exactly the same data/protocol/checkpoint selection in every detail. Where the original record is incomplete, this repository says so instead of filling the gap.

---

## Project Status and Roadmap

### V0.0

Clean public release of the current V3 research code, required specs/documentation, and selected historical results. No data, checkpoints, logs, or large research artifacts.

### Phase 10

Completed data and architecture exploration:

- resource/context coverage audit;
- context_id shape and coverage audit;
- sequence truncation and transition statistics;
- current source-level architecture audit;
- literature matrix;
- candidate architecture analysis.

### Phase 11A

Completed data-mapping and context audit:

- rebuilt raw Problem→Exercise relation;
- discovered the mismatch between the current catalog Exercise vocabulary (358,267) and the full raw relation vocabulary (888,742);
- audited context_id coverage;
- audited Problem title/content quality;
- audited long-history truncation.

**Phase 11A model experiments are not part of V0.0.** They require a separate decision on the Exercise vocabulary and training strategy.

### Phase 11B (planned)

Problem recent + long-term history modeling, with a focus on the 73% of targets whose Problem history exceeds L=50.

### Phase 11C (planned)

Cross-sequence interaction, candidate-conditioned multi-query, and dynamic fusion. These are future research directions and are not implemented in V0.0.

---

## Citation

If you use MOOCCubeX, please cite:

```bibtex
@inproceedings{yu2021mooccubex,
  title={{MOOCCubeX}: A Large Knowledge-centered Repository for Adaptive Learning in {MOOCs}},
  author={Yu, Jifan and Wang, Yuquan and Zhong, Qingyang and Luo, Gan and Mao, Yiming and Sun, Kai and Feng, Wenzheng and Xu, Wei and Cao, Shulin and Zeng, Kaisheng and others},
  booktitle={Proceedings of the 30th ACM International Conference on Information \& Knowledge Management},
  pages={4643--4652},
  year={2021}
}
```

There is no formal UniEduRec paper citation to claim at this release stage. Do not cite this repository as a published paper.

---

## License

No open-source license has been selected for UniEduRec V0.0 in this preparation. The maintainers must choose and add a license before public redistribution. MOOCCubeX remains subject to its own official terms.
