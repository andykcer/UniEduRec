# GitHub Release Manifest — UniEduRec V0.0

This document records the public-release boundary. It is intentionally written without author-machine absolute paths or private data locations.

## Release identity

- Version: **V0.0**
- Scope: current V3 research code and selected documentation
- Purpose: first public research-code release
- Dataset: MOOCCubeX, downloaded independently by users; not redistributed
- Model weights: not included
- Locked evaluation data: not included

## Included modules

### Source code

- `src/data_mooccubex/` — MOOCCubeX catalog/event preprocessing, Phase 1–3 data construction.
- `src/model_v3/` — current V3 dual-stream model, candidate-aware query, Phase 8 side/age features, scorers.
- `src/evaluation_v3/` — frozen 1:99 evaluation and ranking metrics.
- `src/baselines/` — MF, SASRec, Dual-stream, and simple baseline scorers used for comparison.
- `src/__init__.py` — package marker.

### Runnable entrypoints

- `scripts/run_phase4.py` — item/user maps and training pairs.
- `scripts/run_phase5.py` — baseline training/evaluation.
- `scripts/run_phase6.py` — small-scale UniEduRec training/evaluation.
- `scripts/phase8d_run_all.py` — full-feature four-configuration, three-seed experiment.
- `scripts/phase6_7_baseline_reassessment.py` — historical unified baseline reassessment; requires historical checkpoints that are not distributed.
- `scripts/validate_phase1.py`, `scripts/validate_phase2.py`, `scripts/validate_phase3.py` — data validation.
- `scripts/check_dataset.py` — lightweight raw-data readiness check.

### Tests

- `tests/test_phase8_m1a.py`
- `tests/test_uniedurec_course.py`
- `tests/test_uniedurec_v3.py`

The old V1 tests are excluded.

### Specifications and design docs

- `openspec/changes/v3-mooccubex-unified-ranking/` — current V3 change specification, design, tasks, and capability specs.
- `docs/V3_*.md` — current V3 data contract, protocols, decisions, phase reports, and Phase 10 exploration.
- `docs/DATASET_SETUP.md` — dataset download and layout instructions.
- `docs/GITHUB_RELEASE_MANIFEST.md` — this file.

### Configuration

- `configs/phase8/m1a.yaml` — historical full-feature reference configuration.

## Excluded content

### Historical code and tests

Excluded from the public release:

- `src/data/`, `src/model/`, `src/training/`, `src/evaluation/` — earlier V1 implementation.
- Old V1 tests and V1 historical specs/archive.
- `scripts/audit/`, old exploration scripts, and phase scripts not listed above.
- `openspec/changes/archive/` V1/EdNet/KT3 material.
- `docs/V1_HISTORICAL.md`, `openspec/specs/V1-HISTORICAL.md`.
- `baseline_paper/`, `notion_assets/`, local `.claude/` material.

### Other datasets and derived data

Excluded:

- MOOCCubeX raw JSON/TXT/ZIP.
- Processed parquet/CSV/JSONL/NPY files.
- Candidate pools, negative samples, training pairs.
- Item maps, feature arrays, caches.
- Any other dataset and its code/configuration.

### Experiment artifacts

Excluded:

- `.pt`, `.pth`, `.ckpt`, `.safetensors`, optimizer state.
- Checkpoints, predictions, TensorBoard/W&B/SwanLab logs.
- Training/evaluation logs and intermediate results.
- Large audit artifacts under `docs/audit/`.
- Local `logs/`, `tmp/`, `checkpoints/`.

## Version functionality boundary

### Implemented in V0.0

- Video/Problem dual-stream history encoding.
- One candidate-conditioned query per candidate.
- Same query accesses both histories.
- Course/Exercise side embeddings and target-relative age buckets in the full feature configuration.
- Concatenation + MLP fusion.
- Shared Video/Problem score head.
- BPR training with 1 positive + 99 negatives.
- Natural/Type-balanced 1:99 evaluation; HR/NDCG/MRR.

### Not implemented in V0.0

- Candidate-conditioned **multi-query** (K>1).
- Encoder-stage cross-sequence attention.
- Dynamic candidate-conditioned gating.
- Long-term/Recent history compression.
- Text encoders for raw Problem content.
- Full-catalog ranking.

These are research directions, not current features.

## Reproducibility boundary

The public code does **not** include:

- the raw dataset;
- processed data;
- the original training checkpoints;
- the complete local experiment workspace.

The historical tables in the README are retained for research transparency. Some historical baseline checkpoints were selected using only the first 20k validation targets; the repository does not claim identical checkpoint-selection procedures across all historical models.

## Licensing

No open-source license has been selected for UniEduRec V0.0 in this preparation. The maintainers must choose and add a license before public redistribution. MOOCCubeX remains governed by its own official terms.

## Git-history note

This release preparation removes earlier tracked V1 files from the index without deleting local files. It is a public-scope cleanup, not a rewrite of Git history. Any pre-existing historical commits remain in the repository history; large data/checkpoints were not part of this release audit's public assets.
