# Dataset Setup — MOOCCubeX for UniEduRec V0.0

UniEduRec uses the third-party **MOOCCubeX** dataset. The dataset is not included in this repository and must be downloaded by the user.

## 1. Official source

- Official repository: <https://github.com/THU-KEG/MOOCCubeX>
- Official file download pattern used by the MOOCCubeX repository:

```text
https://lfs.aminer.cn/misc/moocdata/data/mooccube2/<relative-path>
```

Examples verified during the release audit:

```text
https://lfs.aminer.cn/misc/moocdata/data/mooccube2/entities/course.json
https://lfs.aminer.cn/misc/moocdata/data/mooccube2/entities/video.json
https://lfs.aminer.cn/misc/moocdata/data/mooccube2/entities/problem.json
https://lfs.aminer.cn/misc/moocdata/data/mooccube2/relations/video_id-ccid.txt
https://lfs.aminer.cn/misc/moocdata/data/mooccube2/relations/user-video.json
https://lfs.aminer.cn/misc/moocdata/data/mooccube2/relations/user-problem.json
```

The URLs were reachable at preparation time. Always use the official repository as the source of truth; do not treat these examples as a license to redistribute the data.

## 2. Default directory

```text
UniEduRec/
└── data/
    └── MOOCCubeX/
        ├── MOOCCubeX.zip
        └── relations/
            ├── user-video.json
            └── user-problem.json
```

`data/` is excluded by `.gitignore`. Never commit the dataset.

Phase 1 reads catalog entities from `MOOCCubeX.zip`; event extraction reads the two external JSON files. This is why the zip and the external `relations/` files are both required.

## 3. Required and optional files

### Required — zip members

The zip must contain entries with the `MOOCCubeX/` prefix, because the Phase 1 catalog builder opens paths such as `MOOCCubeX/entities/course.json`.

| File path inside zip | Required | Use | Code entry |
|---|---|---|---|
| `MOOCCubeX/entities/course.json` | Required | Course resources, video/exercise organization, titles, chapters | `src/data_mooccubex/catalog.py::_read_course` |
| `MOOCCubeX/entities/video.json` | Required | Video subtitles and duration (`end` array); duration column | `src/data_mooccubex/catalog.py::_read_video_durations` |
| `MOOCCubeX/entities/problem.json` | Required | Problem identity, Exercise, title, context_id, type, score metadata | `src/data_mooccubex/catalog.py::build_catalogs` |
| `MOOCCubeX/relations/video_id-ccid.txt` | Required | Video display ID → content ccid | `src/data_mooccubex/catalog.py::_read_video_id_ccid` |

### Required — external files

| File path | Required | Use | Code entry |
|---|---|---|---|
| `relations/user-video.json` | Required | Raw video behavior | `src/data_mooccubex/extract_video.py` |
| `relations/user-problem.json` | Required | Raw Problem behavior | `src/data_mooccubex/extract_problem.py` |

### Optional files

| File path | Required | Use |
|---|---|---|
| `MOOCCubeX/relations/exercise-problem.txt` | Optional | Phase 11 Problem→Exercise audit; not read by the V0.0 Phase 1 builder |
| `MOOCCubeX/entities/concept.json` | Optional | Concept research |
| `MOOCCubeX/relations/concept-video.txt` | Optional | Video concept diagnostics |
| `MOOCCubeX/relations/concept-problem.txt` | Optional | Problem concept diagnostics |
| `MOOCCubeX/relations/course-field.json` | Optional | Course field research |
| `MOOCCubeX/entities/user.json` | Optional | User profile; not used by V0.0 training |
| `entities/comment.json`, `entities/reply.json` | Optional | Not used by V0.0 |
| `prerequisites/*.json` | Optional | Not used by V0.0 |

## 4. Download

### Option A — official download script

```bash
git clone https://github.com/THU-KEG/MOOCCubeX.git
cd MOOCCubeX
bash scripts/download_dataset.sh
```

The script downloads files under `entities/`, `relations/`, and `prerequisites/`.

### Option B — required files only

```bash
mkdir -p data/MOOCCubeX/entities data/MOOCCubeX/relations
BASE="https://lfs.aminer.cn/misc/moocdata/data/mooccube2"

for f in entities/course.json entities/video.json entities/problem.json relations/video_id-ccid.txt; do
  mkdir -p "data/MOOCCubeX/$(dirname "$f")"
  curl -L "$BASE/$f" -o "data/MOOCCubeX/$f"
done

for f in relations/user-video.json relations/user-problem.json; do
  curl -L "$BASE/$f" -o "data/MOOCCubeX/$f"
done
```

### 5. Create the required zip

Phase 1 expects a zip whose members start with `MOOCCubeX/`. From the parent directory of the downloaded `MOOCCubeX` folder:

```bash
zip -r MOOCCubeX.zip MOOCCubeX/entities MOOCCubeX/relations/video_id-ccid.txt
```

Then place the zip and the two external event files under `data/MOOCCubeX/`:

```bash
mkdir -p data/MOOCCubeX/relations
mv MOOCCubeX.zip data/MOOCCubeX/
cp MOOCCubeX/relations/user-video.json data/MOOCCubeX/relations/
cp MOOCCubeX/relations/user-problem.json data/MOOCCubeX/relations/
```

If you downloaded the full official repository, you can include all entity/relation files in the zip; the optional files do not need to be inside the zip for V0.0.

Windows PowerShell users can create the zip with a parent-folder archive, but verify the member names include the `MOOCCubeX/` prefix. The lightweight checker below verifies exact member paths.

## 6. Check the dataset

```bash
python scripts/check_dataset.py --raw-root data/MOOCCubeX
```

The checker:

- verifies `MOOCCubeX.zip`;
- checks required zip member names;
- checks the two external event files;
- checks zero-byte files;
- reports optional missing files;
- does not load large JSON into memory.

## 7. Process the data

```bash
python -m src.data_mooccubex.run_phase1 \
  --raw-root data/MOOCCubeX \
  --out-root data/processed/v3

python -m src.data_mooccubex.phase2 \
  --root data/processed/v3

python -m src.data_mooccubex.phase3 \
  --root data/processed/v3 --seed 2026 --n-neg 99

python scripts/run_phase4.py --root data/processed/v3
```

See the repository README for validation and training commands.

## 8. Licensing and attribution

MOOCCubeX is maintained by THU-KEG and is subject to its official terms. This repository does not redistribute the data. Do not upload raw or processed MOOCCubeX files to GitHub.

When using the dataset, cite:

```bibtex
@inproceedings{yu2021mooccubex,
  title={{MOOCCubeX}: A Large Knowledge-centered Repository for Adaptive Learning in {MOOCs}},
  author={Yu, Jifan and Wang, Yuquan and Zhong, Qingyang and Luo, Gan and Mao, Yiming and Sun, Kai and Feng, Wenzheng and Xu, Wei and Cao, Shulin and Zeng, Kaisheng and others},
  booktitle={Proceedings of the 30th ACM International Conference on Information \& Knowledge Management},
  pages={4643--4652},
  year={2021}
}
```
