# TCE System Implementation Guide

## Temporal Context Evaluation (TCE)

**Repository:** `tce`  
**Repository visibility:** public GitHub repository  
**Primary research document:** `docs/TCE-Research.md`  
**System document purpose:** authoritative implementation specification, execution sequence, and cross-session continuation guide  

> **Purpose.** This document defines the exact TCE software/repository contract and the sequence for building the system from an empty public GitHub repository through dataset preparation, model integration, benchmarking, full experiments, automated scoring/statistics/reporting, paper-diagram generation, and reproducibility freeze. A future development session should be able to read this document, inspect the repository state, identify the first incomplete phase, and continue without redesigning the project.

> **Research/system separation.** Scientific motivation, novelty, research questions, paper-facing methodology, interpretation, limitations, manuscript structure, and literature belong in `docs/TCE-Research.md`. Repository structure, files, code responsibilities, persistent schemas, CLI behavior, checkpoints, configuration, execution order, and reproducibility operations belong here.

---

# 1. Frozen Architectural Decisions

The following decisions are already agreed and should remain stable unless implementation exposes a concrete problem:

- repository name is **`tce`**;
- create the public GitHub repository first, then clone it to the Ubuntu development machine;
- TCE is separate from DFX-2;
- source dataset provenance lives under `data/dataset/uca/`;
- the internal `data/dataset/uca/` structure is not invented in advance; it will be updated to reflect the actual local UCA dataset layout when implementation begins;
- only **anomalous/crime categories** are processed; normal/non-crime videos are excluded from target selection, RTC/ITC construction, experiments, and reported results;
- TCE-derived records live under `data/metadata/`;
- derived target/RTC/ITC clips are persisted under `data/clips/` but Git-ignored;
- sampled frame images are **not** persisted; exact frame indices/timestamps are persisted instead;
- data implementation is organized by concept under `data/processes/`;
- model code is separated by function into **generators** and **evaluators**;
- **Mistral-7B-Instruct-v0.3** directly drafts two relaxed controlled alternative descriptions; TCE applies only basic structural checks before mandatory human review;
- **Qwen2.5-VL-7B-Instruct-AWQ**, **InternVL2.5-2B**, and **LLaVA-NeXT-Video-7B-32K** are the evaluator VLMs;
- generator and evaluator families remain separated so a model family does not generate the exam it later takes;
- model checkpoints live inside the corresponding model directory but checkpoint contents are Git-ignored;
- committed `checkpoint.json` files preserve model provenance;
- there is no `models/pipeline/`;
- there is no root `analyses/` module;
- `experiments/` owns benchmarking, inference, raw results, scoring, statistics, tables, figures, and reports;
- `cli/` is the only public orchestration layer;
- there is no public `tce models ...` group unless a real future need appears;
- `scripts/` initially contains only `commit.sh`;
- `designer/` owns reproducible paper/system diagrams and writes PDFs to `designer/diagrams/`;
- final dataset size is chosen **after runtime/VRAM benchmarking**; Phase 13 retains all 469 approved targets based on the 180/180 successful Phase-12 benchmark;
- expensive operations must be resumable and must not recompute unaffected upstream artifacts;
- frame selection is scientific preprocessing and remains model-independent; model-specific conversion happens inside evaluator adapters;
- `trials.csv` defines the **exam**, not the model taking it; model identity belongs in experiment-result records.

---

# 2. Exact Repository Contract

```text
tce/
├── README.md
├── .gitignore
├── pyproject.toml
│
├── configs/
│   └── tce.yaml
│
├── docs/
│   ├── TCE-Research.md
│   ├── TCE-System.md
│   └── env/
│
├── cli/
│   ├── __init__.py
│   ├── main.py
│   ├── data.py
│   └── experiments.py
│
├── data/
│   ├── dataset/
│   │   └── uca/
│   │       └── ...                         # actual local source structure documented later
│   │
│   ├── metadata/
│   │   ├── sources.csv
│   │   ├── targets.csv
│   │   ├── contexts.csv
│   │   ├── distractors.csv
│   │   ├── trials.csv
│   │   ├── frame_sampling.csv
│   │   ├── validation.csv
│   │   └── scientific_freeze_v1.json
│   │
│   ├── clips/
│   │   ├── target/
│   │   ├── rtc/
│   │   │   ├── before/
│   │   │   └── after/
│   │   └── itc/
│   │       ├── before/
│   │       └── after/
│   │
│   └── processes/
│       ├── __init__.py
│       ├── dataset.py
│       ├── targets.py
│       ├── contexts.py
│       ├── distractors.py
│       ├── trials.py
│       ├── frames.py
│       ├── validation.py
│       ├── freeze.py
│       └── process.py
│
├── models/
│   ├── __init__.py
│   ├── registry.py
│   │
│   ├── generators/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   └── mistral/
│   │       ├── __init__.py
│   │       ├── model.py
│   │       ├── checkpoint.json
│   │       └── checkpoint/
│   │           └── .gitkeep
│   │
│   └── evaluators/
│       ├── __init__.py
│       ├── base.py
│       ├── qwen/
│       │   ├── __init__.py
│       │   ├── model.py
│       │   ├── checkpoint.json
│       │   └── checkpoint/
│       │       └── .gitkeep
│       ├── internvl/
│       │   ├── __init__.py
│       │   ├── model.py
│       │   ├── checkpoint.json
│       │   └── checkpoint/
│       │       └── .gitkeep
│       └── llava/
│           ├── __init__.py
│           ├── model.py
│           ├── checkpoint.json
│           └── checkpoint/
│               └── .gitkeep
│
├── experiments/
│   ├── __init__.py
│   ├── benchmark.py
│   ├── runner.py
│   ├── scoring.py
│   ├── statistics.py
│   ├── reporting.py
│   ├── tables.py
│   └── results/
│       ├── benchmarks/
│       │   ├── benchmark.csv
│       │   └── benchmark_summary.csv
│       ├── raw/
│       │   └── predictions.csv
│       ├── scored/
│       │   └── scores.csv
│       ├── statistics/
│       │   ├── condition_accuracy.csv
│       │   ├── paired_tests.csv
│       │   ├── confidence_intervals.csv
│       │   └── category_results.csv
│       ├── tables/
│       │   ├── table_dataset_models.csv
│       │   ├── table_main_results.csv
│       │   └── table_significance.csv
│       ├── figures/
│       └── reports/
│           ├── benchmark.md
│           ├── experiment-summary.md
│           └── error-summary.md
│
├── designer/
│   ├── __init__.py
│   ├── designer.py
│   └── diagrams/
│       └── .gitkeep
│
└── scripts/
    └── commit.sh
```

Do not add empty architectural layers “just in case.” New files should be introduced only when a concrete responsibility cannot be cleanly owned by the files above.

---

# 3. Root-Level File Contracts

## `README.md`

Reviewer/developer entry point. It should eventually contain:

- project summary;
- paper title/framework name;
- public repository purpose;
- installation instructions;
- source-dataset placement/restoration instructions;
- the four public workflow commands;
- reproducibility/release notes;
- links to `docs/TCE-Research.md` and `docs/TCE-System.md`.

It should stay concise and point to the two authoritative documents instead of duplicating them.

## `.gitignore`

Must exclude:

- raw/large source video content as required by source licensing/practicality;
- `data/clips/`;
- all model checkpoint contents;
- common weight files;
- Python/tool caches;
- local environments;
- logs/temp files;
- secrets;
- OS/editor residue.

Must **not** exclude:

- source metadata/annotation/provenance files intended for Git;
- `data/metadata/*.csv`;
- model code;
- `checkpoint.json`;
- `.gitkeep` placeholders;
- experiment tables/reports selected for reproducibility.

Minimum checkpoint protection:

```gitignore
# Model checkpoints
models/**/checkpoint/*
!models/**/checkpoint/.gitkeep

# Common model weight formats
*.safetensors
*.bin
*.pt
*.pth
*.ckpt
*.gguf

# Derived video clips
data/clips/
```

## `pyproject.toml`

Owns package metadata/dependencies and exposes the executable:

```toml
[project.scripts]
tce = "cli.main:main"
```

The exact CLI library may be chosen during implementation, but the public command remains `tce`.

## `docs/env/`

Stores final environment/reproducibility exports only when the environment stabilizes. Examples may include a Conda environment export, explicit package list, and hardware/software snapshot.

---

# 4. CLI Contract

The public CLI is intentionally small:

```bash
tce data process
tce experiments benchmark
tce experiments run
tce experiments report
```

`cli/` contains argument parsing and orchestration only. Dataset/model/statistical logic does not belong there.

## `cli/main.py`

Responsibilities:

- create the top-level `tce` application;
- register `data` and `experiments` groups;
- expose top-level help/version behavior.

## `cli/data.py`

Exposes:

```bash
tce data process
```

Required options:

```text
--force
--dry-run
--from-stage <stage>
--until-stage <stage>
--config <path>
--verbose
```

Default behavior is resumable. `--force` is an explicit full invalidation/rebuild request.

Internal stage vocabulary:

```text
dataset
targets
contexts
distractors
human-validation
trials
frames
validation
freeze
```

`cli/data.py` calls `data/processes/process.py`; it does not implement those stages.

## `cli/experiments.py`

Exposes:

```bash
tce experiments benchmark
tce experiments run
tce experiments report
```

### Benchmark options

```text
--samples <N>
--model <name>
--force
--dry-run
--config <path>
--verbose
```

### Run options

```text
--model <name>
--force
--dry-run
--config <path>
--verbose
```

### Report options

```text
--run-id <id>
--config <path>
--verbose
```

`report` must never rerun VLM inference.

---

# 5. Data Module Contracts

## 5.1 Source layer: `data/dataset/uca/`

This is the original UCA/UCF-Crime provenance layer.

Rules:

1. inspect the actual local UCA layout before defining its internal repository structure;
2. preserve original filenames/metadata whenever practical;
3. commit appropriate source metadata, annotations, splits, and small provenance files;
4. Git-ignore large/raw videos;
5. document where excluded video files must be restored;
6. never treat TCE-generated files as original dataset files.

## 5.2 Derived clips: `data/clips/`

```text
target/      → selected `t1` clips
rtc/before/  → genuine pre-target context
rtc/after/   → genuine post-target context
itc/before/  → persisted irrelevant pre-context
itc/after/   → persisted irrelevant post-context
```

All derived clips are local reproducibility artifacts and are Git-ignored.

## 5.3 `data/processes/dataset.py`

Owns the original-dataset interface.

Responsibilities:

- inspect source structure;
- load UCA annotations;
- locate source videos;
- read split/category information;
- enforce anomalous/crime-only filtering;
- gather source-video properties;
- build/update `sources.csv`;
- report missing/invalid source records;
- never modify original UCA data.

Conceptual public functions:

```python
inspect_dataset(...)
load_annotations(...)
build_sources(...)
```

## 5.4 `data/processes/targets.py`

Owns target-event (`t1`) construction.

Responsibilities:

- enumerate eligible annotated events from retained crime videos;
- apply configured target duration/context-margin rules;
- create stable target IDs;
- apply deterministic selection;
- keep at most one selected target per source video;
- persist candidates/final decisions in `targets.csv`;
- extract/persist selected target clips;
- preserve human crime-event/annotation validation status.

Conceptual public functions:

```python
find_candidates(...)
select_targets(...)
extract_targets(...)
```

## 5.5 `data/processes/contexts.py`

Owns RTC and ITC construction.

Responsibilities:

- extract genuine before/after RTC context from the target source;
- create deterministic seeded ITC donor ordering;
- assign a donor source different from the target source;
- persist explicit donor records;
- extract/persist ITC before/after clips;
- write/update `contexts.csv`.

Conceptual public functions:

```python
build_rtc(...)
assign_itc(...)
build_itc(...)
```

Core invariant:

```text
RTC = A + A + A
ITC = B + A + B
```

where the middle `A` is always the exact target event.

## 5.6 `data/processes/distractors.py`

Owns exam-text construction and its persistence.

Responsibilities:

- read the original UCA target annotation;
- obtain Mistral through `models/registry.py`;
- generate two controlled alternative-description candidates;
- persist generator provenance;
- preserve generated text even when humans later edit it;
- preserve human approval/edit status;
- write/update `distractors.csv`;
- never silently overwrite approved human records.

Conceptual public functions:

```python
generate_distractors(...)
apply_human_review(...)
finalize_distractors(...)
```

Mistral inference itself belongs in `models/generators/mistral/model.py`.

## 5.7 `data/processes/trials.py`

Owns the model-independent exam manifest.

Responsibilities:

- balance correct A/B/C positions deterministically;
- assign distractor 1/distractor 2 to the remaining letters;
- keep option order fixed across TO/RTC/ITC and across evaluator models;
- build exactly three trial rows per retained target;
- persist `trials.csv`;
- freeze/version the trial definition.

Conceptual public functions:

```python
assign_options(...)
build_trials(...)
freeze_trials(...)
```

`trials.csv` contains no model ID because it defines the exam. Evaluator identities appear only in experiment-result files.

## 5.8 `data/processes/frames.py`

Owns canonical scientific frame selection.

Responsibilities:

- compute deterministic frame indices/timestamps;
- sample the target with the configured target-frame budget;
- sample before/after context with the configured context-frame budgets;
- guarantee identical `t1` frames across paired TO/RTC/ITC trials;
- persist `frame_sampling.csv`;
- decode requested frames at runtime when models need them;
- never persist permanent JPEG/PNG frame artifacts.

Conceptual public functions:

```python
build_frame_sampling(...)
load_trial_frames(...)
```

## 5.9 `data/processes/validation.py`

Owns automated and human quality-control records.

Responsibilities:

- validate source records;
- validate target timestamps/clips/annotations;
- validate RTC/ITC provenance and donor separation;
- validate distractors and human-review status;
- validate trial completeness and option consistency;
- validate canonical frame equality;
- persist audit events in `validation.csv`;
- prevent freeze/full experiments when required checks fail.

Conceptual public functions:

```python
validate_sources(...)
validate_targets(...)
validate_contexts(...)
validate_distractors(...)
validate_trials(...)
validate_frames(...)
validate_all(...)
```

## 5.10 `data/processes/process.py`

Owns the entire dependency-aware data workflow behind:

```bash
tce data process
```

Conceptual entry point:

```python
process_data(
    force=False,
    dry_run=False,
    from_stage=None,
    until_stage=None,
    config_path="configs/tce.yaml",
    verbose=False,
)
```

Sequence:

```text
dataset
→ targets
→ contexts
→ distractors
→ human-validation
→ trials
→ frames
→ validation
→ freeze
```

Default behavior:

- inspect existing outputs;
- skip valid unaffected stages;
- resume incomplete stages;
- invalidate only dependency-affected downstream stages;
- never silently overwrite approved human records;
- stop/mark incomplete when human validation is required;
- honor `--force`, `--from-stage`, `--until-stage`, and `--dry-run`.

No additional public data CLI commands are required.

---

# 6. Metadata Schema Contract

## 6.1 General conventions

All `data/metadata/*.csv` files are UTF-8 CSV with a header row.

Conventions:

- IDs are stable strings and are never recycled;
- relative paths are stored relative to repository root whenever practical;
- timestamps ending in `_at` use ISO 8601;
- nullable fields are empty CSV cells;
- booleans are serialized consistently as `true`/`false`;
- seconds are decimal floating-point values;
- source data are not silently corrected; corrections/validation are explicit;
- once the full experiment begins, frozen trial-defining records are immutable unless a new benchmark version is created.

## 6.2 `sources.csv`

**Purpose:** one row per anomalous/crime source video considered by TCE.

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `source_id` | string | yes | Stable TCE source identifier, e.g. `src_000123` |
| `uca_video_id` | string | yes | Original UCA/UCF-Crime video identifier |
| `uca_split` | string | yes | Original split such as `train`, `validation`, `test` |
| `crime_category` | string | yes | Original anomalous/crime category |
| `video_path` | string | yes | Source video path relative to source root/repo convention |
| `annotation_path` | string | yes | Original annotation file for this source |
| `duration_sec` | float | yes | Full video duration |
| `fps` | float | yes | Source frame rate |
| `width` | int | yes | Source width |
| `height` | int | yes | Source height |
| `annotation_count` | int | yes | Number of UCA events associated with source |
| `eligible` | bool | yes | Whether the source passes source-level TCE eligibility |
| `exclusion_reason` | string | no | Reason excluded when `eligible=false` |
| `dataset_version` | string | yes | Source provenance/version label |

**Primary key:** `source_id`

**Rule:** normal/non-crime videos are excluded before this TCE source manifest is finalized.

## 6.3 `targets.csv`

**Purpose:** candidate/final `t1` event records.

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `target_id` | string | yes | Stable candidate/target identifier, e.g. `tgt_000123` |
| `source_id` | string | yes | FK → `sources.source_id` |
| `annotation_index` | string/int | yes | Original UCA annotation index/key |
| `start_sec` | float | yes | Target start in parent source |
| `end_sec` | float | yes | Target end |
| `duration_sec` | float | yes | `end_sec - start_sec` |
| `annotation` | string | yes | Original human UCA description |
| `target_clip_path` | string | no | Persisted target clip path; empty before extraction |
| `selection_rule` | string | yes | Rule/version used to choose the target |
| `selected` | bool | yes | Whether this candidate is the final target for its source |
| `selection_seed` | int | no | Seed if randomness is ever involved |
| `crime_event_confirmed` | bool | no | Human confirmation that `t1` is suitable for the crime-event study |
| `validation_status` | string | yes | `pending`, `approved`, or `rejected` |
| `exclusion_reason` | string | no | Reason candidate was not retained |

**Primary key:** `target_id`

**Foreign key:** `source_id → sources.csv`

**Final-target rule:** at most one row with `selected=true` per `source_id`.

## 6.4 `contexts.csv`

**Purpose:** explicit RTC/ITC context provenance. Each retained target normally has one RTC row and one ITC row.

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `context_id` | string | yes | Stable context identifier |
| `target_id` | string | yes | FK → selected target receiving this context |
| `condition` | string | yes | `RTC` or `ITC` |
| `donor_target_id` | string | yes | Target whose surroundings supply the context |
| `donor_source_id` | string | yes | Source video supplying context |
| `before_start_sec` | float | yes | Before-context start in donor source |
| `before_end_sec` | float | yes | Before-context end |
| `after_start_sec` | float | yes | After-context start |
| `after_end_sec` | float | yes | After-context end |
| `before_clip_path` | string | yes | Persisted before-context clip |
| `after_clip_path` | string | yes | Persisted after-context clip |
| `before_duration_sec` | float | yes | Actual extracted before duration |
| `after_duration_sec` | float | yes | Actual extracted after duration |
| `assignment_method` | string | yes | e.g. `self` for RTC or `seeded_cyclic_shift` for ITC |
| `assignment_seed` | int | no | Seed used for ITC assignment |
| `validated` | bool | yes | Whether context integrity checks passed |

**Primary key:** `context_id`

**Foreign keys:** `target_id`, `donor_target_id`, `donor_source_id`

RTC rules:

```text
donor_target_id == target_id
donor_source_id == target.source_id
```

Meaning: RTC uses the real surroundings of the same target/source.

ITC rule:

```text
donor_source_id != target.source_id
```

Meaning: ITC context must come from another crime source video.

## 6.5 `distractors.csv`

**Purpose:** full generation and human-review history for the three answer descriptions.

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `target_id` | string | yes | FK → selected target |
| `original` | string | yes | Untouched original UCA annotation |
| `distractor_1` | string | yes | First raw generated controlled alternative description |
| `distractor_2` | string | yes | Second raw generated controlled alternative description |
| `generator_model` | string | yes | Model ID used for generation |
| `generator_revision` | string | yes | Exact generator checkpoint revision |
| `generation_prompt_version` | string | yes | Distractor prompt-template version |
| `generation_seed` | int | no | Generation seed if applicable |
| `generated_at` | datetime | yes | Generation timestamp |
| `human_status` | string | yes | `pending`, `approved`, `rejected`, or `edited` |
| `human_distractor_1` | string | no | Human-corrected distractor 1, if edited |
| `human_distractor_2` | string | no | Human-corrected distractor 2, if edited |
| `final_distractor_1` | string | no | Approved distractor 1 actually used in the exam |
| `final_distractor_2` | string | no | Approved distractor 2 actually used in the exam |

**Primary key:** `target_id`

Generated and final text are deliberately stored separately so human corrections remain auditable. The generator is intentionally relaxed: exact edit spans are not part of the benchmark schema because lexical edit operations are not a scientific variable.

## 6.6 `trials.csv`

**Purpose:** frozen model-independent exam definition. One row = one target × one condition.

For `N` retained targets:

```text
trial rows = 3N
```

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `trial_id` | string | yes | Stable trial identifier |
| `target_id` | string | yes | FK → selected target |
| `condition` | string | yes | `TO`, `RTC`, or `ITC` |
| `target_clip_path` | string | yes | Target clip |
| `context_id` | string | no | FK → `contexts.csv`; empty for TO |
| `before_clip_path` | string | no | Explicit before-context path; empty for TO |
| `after_clip_path` | string | no | Explicit after-context path; empty for TO |
| `option_a` | string | yes | Final answer option A |
| `option_b` | string | yes | Final answer option B |
| `option_c` | string | yes | Final answer option C |
| `correct_option` | string | yes | `A`, `B`, or `C` |
| `correct_answer_type` | string | yes | Always `original` |
| `distractor_1_option` | string | yes | Letter containing distractor 1 |
| `distractor_2_option` | string | yes | Letter containing distractor 2 |
| `option_seed` | int | yes | Seed governing deterministic option order |
| `prompt_version` | string | yes | Exam prompt-template version |
| `dataset_version` | string | yes | Frozen benchmark/dataset version |
| `frozen` | bool | yes | Whether the row is immutable for full inference |

**Primary key:** `trial_id`

**Foreign keys:** `target_id`; `context_id` for RTC/ITC.

No `model_id` is stored here. The same exam is taken by all evaluators.

## 6.7 `frame_sampling.csv`

**Purpose:** reproduce the exact frames seen by evaluators without persisting frame image files. One row = one sampled frame for one trial/segment.

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `trial_id` | string | yes | FK → `trials.csv` |
| `segment` | string | yes | `before`, `target`, or `after` |
| `frame_order` | int | yes | Position inside the segment |
| `source_clip_path` | string | yes | Clip from which the frame is decoded |
| `frame_index` | int | yes | Decoded frame index |
| `timestamp_sec` | float | yes | Timestamp within the persisted clip |
| `source_timestamp_sec` | float | no | Corresponding timestamp in original parent source when available |
| `sampling_method` | string | yes | e.g. `uniform_centers` |
| `requested_frames` | int | yes | Configured count for that segment |
| `repeated` | bool | yes | Whether deterministic duplication was required |

**Composite key:** (`trial_id`, `segment`, `frame_order`)

Critical invariant:

```text
target frames(TO) == target frames(RTC) == target frames(ITC)
```

for the same `target_id`.

## 6.8 `validation.csv`

**Purpose:** centralized human/automated quality-control audit log. One row = one validation event.

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `validation_id` | string | yes | Unique audit-record ID |
| `entity_type` | string | yes | `source`, `target`, `context`, `distractor`, or `trial` |
| `entity_id` | string | yes | ID of validated object |
| `validation_type` | string | yes | Exact check performed |
| `validator` | string | yes | `human` or automated validator identifier |
| `status` | string | yes | `approved`, `rejected`, `warning`, or `edited` |
| `reason` | string | no | Explanation |
| `original_value` | string | no | Value before correction, when relevant |
| `corrected_value` | string | no | Human/authorized correction, when relevant |
| `validated_at` | datetime | yes | Validation timestamp |
| `notes` | string | no | Optional audit notes |

**Primary key:** `validation_id`

Examples of `validation_type`:

```text
crime_event_visibility
annotation_match
context_decode
donor_separation
distractor_1_accuracy
distractor_2_accuracy
trial_consistency
frame_identity
```

## 6.9 `scientific_freeze_v1.json`

**Purpose:** immutable Phase-13 binding between the benchmark-supported scientific configuration and the exact artifacts used by the final experiment.

The manifest records the final target/trial/evaluator-trial counts; exact benchmark ID and benchmark-subset hashes; SHA-256 and row counts for scientific metadata; SHA-256 of `configs/tce.yaml`; exact generator/evaluator model IDs, revisions, quantization and checkpoint-metadata hashes; frozen runtime versions; the scientific settings/statistical plan; and the intended benchmark Git tag.

The manifest is created only after pre-freeze validation passes and all trial rows are frozen. Re-running the freeze with unchanged inputs is idempotent. If the manifest already exists and any bound scientific artifact/config/benchmark evidence differs, TCE must fail rather than overwrite the v1 freeze. A changed scientific design requires a new benchmark version and a new manifest path.

---

# 7. Metadata Relationship Model

```text
sources.csv
    │
    └── targets.csv
          │
          ├── contexts.csv
          ├── distractors.csv
          └── trials.csv
                 │
                 └── frame_sampling.csv

validation.csv
    └── references any source/target/context/distractor/trial entity
```

Scientific provenance chain:

```text
Original UCA/UCF-Crime
        ↓
sources.csv
        ↓
targets.csv
        ↓
contexts.csv + distractors.csv
        ↓
trials.csv
        ↓
frame_sampling.csv
        ↓
VLM experiments
```

Avoid creating intermediate CSVs simply because an internal function exists. The seven files above are the canonical TCE data-record set unless implementation reveals a genuinely missing concept.

---

# 8. Models Module Contract

## 8.1 Role separation

```text
models/generators/  → create experimental text material
models/evaluators/  → take the TCE exam
```

## 8.2 `models/generators/base.py`

Common generator interface.

Conceptual contract:

```python
class DistractorGenerator:
    def load(self): ...
    def generate(self, annotation: str): ...
    def unload(self): ...
```

Normalized generation output:

```python
{
    "distractor_1": "...",
    "distractor_2": "...",
}
```

## 8.3 `models/generators/mistral/model.py`

Checkpoint:

```text
mistralai/Mistral-7B-Instruct-v0.3
```

Responsibilities:

- load local checkpoint;
- use 4-bit bitsandbytes according to config;
- build the relaxed alternative-description prompt;
- run deterministic text generation;
- require/parse structured JSON output;
- require two non-empty, distinct alternatives that both differ from the original;
- avoid enforcing fragile lexical-edit rules in software;
- return normalized generator output;
- unload/release VRAM when needed.

It does not write metadata CSV files and it does not determine benchmark truth. Semantic correctness/plausibility is decided during Phase-8 human review.

## 8.4 `models/evaluators/base.py`

Common VLM interface.

Conceptual contract:

```python
class VLMEvaluator:
    def load(self): ...
    def evaluate(self, frames, prompt: str): ...
    def unload(self): ...
```

Normalized evaluator result:

```python
{
    "prediction": "B",
    "raw_response": "B",
    "inference_time_sec": 8.42
}
```

Additional timing/resource metadata may be returned when available.

## 8.5 `models/evaluators/qwen/model.py`

Checkpoint:

```text
Qwen/Qwen2.5-VL-7B-Instruct-AWQ
```

TCE benchmark candidate preprocessing retains every canonical frame and uses the same fixed `50176..100352` pixel/frame Qwen processor bounds for TO, RTC, and ITC. The reduced per-frame ceiling keeps 32-frame RTC/ITC memory near the successful 16-frame TO budget without changing Phase-9 frame identity.

Responsibilities:

- load the local revision-pinned AWQ checkpoint through Transformers;
- require a compatible AWQ runtime in the TCE environment;
- convert canonical TCE frames to Qwen input;
- apply the standardized exam prompt;
- run deterministic inference;
- normalize A/B/C response;
- return raw response plus runtime metadata.

## 8.6 `models/evaluators/internvl/model.py`

Checkpoint:

```text
OpenGVLab/InternVL2_5-2B
```

InternVL keeps one 448×448 tile per canonical video frame. For the 32-frame RTC/ITC workload on the 16 GB development GPU, the Phase-12 benchmark candidate requires FlashAttention2; an eager-attention smoke test is considered an invalid runtime candidate after observed OOM rather than a reason to drop canonical frames.

Responsibilities:

- load checkpoint;
- implement InternVL-specific visual preprocessing;
- convert canonical frames without changing scientific frame selection;
- apply exam prompt;
- run deterministic inference;
- normalize A/B/C output.

## 8.7 `models/evaluators/llava/model.py`

Checkpoint:

```text
lmms-lab/LLaVA-NeXT-Video-7B-32K
```

The original 4K LLaVA-NeXT-Video-7B checkpoint was rejected during Phase-12 feasibility testing because 32 canonical context frames exceed its usable context budget before prompt text. The selected 32K checkpoint remains in the native lmms-lab LLaVA-NeXT-Video 7B family and uses the `llava_mistral` selector with the `mistral_instruct` conversation template, matching its Mistral base architecture. Under Transformers 4.49 the adapter supplies one explicit NF4 bitsandbytes `quantization_config`, enables FlashAttention2, explicitly prepares the canonical sequence as video multimodal embeddings, and supplies an explicit attention mask/pad token for the single-example unpadded generation path.

Responsibilities:

- load the selected `lmms-lab/LLaVA-NeXT-Video-7B-32K` checkpoint through the official native LLaVA-NeXT package;
- use configured bitsandbytes 4-bit loading;
- implement LLaVA-NeXT-Video frame/video-token preprocessing;
- consume canonical TCE frames;
- apply exam prompt/template;
- run deterministic inference;
- normalize A/B/C output.

## 8.8 `models/registry.py`

Central lookup only.

Conceptual registry:

```python
GENERATORS = {
    "mistral": MistralDistractorGenerator,
}

EVALUATORS = {
    "qwen": QwenEvaluator,
    "internvl": InternVLEvaluator,
    "llava": LlavaEvaluator,
}
```

Conceptual accessors:

```python
get_generator("mistral")
get_evaluator("qwen")
```

Checkpoint IDs should not be scattered across unrelated modules; config and registry/model modules own model resolution.

---

# 9. `checkpoint.json` Contract

Every model directory contains a committed provenance file while actual weights remain ignored.

Required structure:

```json
{
  "name": "Qwen2.5-VL-7B-Instruct-AWQ",
  "model_id": "Qwen/Qwen2.5-VL-7B-Instruct-AWQ",
  "role": "evaluator",
  "family": "qwen",
  "revision": null,
  "local_path": "models/evaluators/qwen/checkpoint",
  "quantization": "awq",
  "precision": null,
  "downloaded": false
}
```

Mistral example:

```json
{
  "name": "Mistral-7B-Instruct-v0.3",
  "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
  "role": "distractor_generator",
  "family": "mistral",
  "revision": null,
  "local_path": "models/generators/mistral/checkpoint",
  "quantization": "bnb_4bit",
  "precision": "float16",
  "downloaded": false
}
```

At download/freeze time:

- fill exact `revision`;
- set `downloaded=true`;
- add processor/tokenizer revision only if it differs or is needed for reproducibility;
- do not commit weight files.

---

# 10. Experiments Module Contract

## 10.1 `experiments/benchmark.py`

Purpose: estimate real runtime/VRAM before final dataset-size freeze.

Responsibilities:

- choose a reproducible sample;
- run selected/all evaluators;
- cover TO/RTC/ITC;
- measure preprocessing, inference, total latency, peak VRAM, failures, OOMs;
- project runtime for candidate dataset sizes;
- persist benchmark raw and summary files.

Primary function:

```python
run_benchmark(...)
```

## 10.2 `experiments/runner.py`

Purpose: execute the full frozen exam.

Responsibilities:

- load frozen `trials.csv`;
- load canonical frame definitions;
- resolve evaluators through registry;
- execute selected/all models;
- save each raw output immediately;
- resume interrupted runs;
- skip valid completed trial/model pairs;
- support force/dry-run behavior;
- preserve model revision, prompt version, timing, and errors.

Primary function:

```python
run_experiment(...)
```

## 10.3 `experiments/scoring.py`

Responsibilities:

- join raw predictions with `trials.csv`;
- validate/normalize A/B/C;
- apply invalid-output rule;
- compute per-trial correctness;
- identify whether a wrong answer selected distractor 1 or distractor 2;
- persist `scores.csv`.

## 10.4 `experiments/statistics.py`

Responsibilities:

- accuracy by model/condition;
- Cochran Q within each model;
- pairwise McNemar comparisons;
- Holm p-value correction;
- source-video bootstrap confidence intervals;
- accuracy deltas;
- optional category-level summaries when scientifically useful.

## 10.5 `experiments/reporting.py`

Responsibilities:

- generate benchmark summary;
- generate experiment summary;
- generate error/failure summary;
- report measured outputs without inventing scientific conclusions;
- write Markdown reports from persisted result files.

## 10.6 `experiments/tables.py`

Responsibilities:

- generate paper-ready CSV/LaTeX-compatible tables from scored/statistical outputs;
- never hard-code measured result values;
- regenerate safely without inference.

---

# 11. Experiment Result Schema Contract

## 11.1 `results/benchmarks/benchmark.csv`

One row = one benchmarked model × trial.

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `benchmark_id` | string | yes | Benchmark run ID |
| `model_id` | string | yes | Stable evaluator name |
| `trial_id` | string | yes | Trial used |
| `condition` | string | yes | TO/RTC/ITC |
| `inference_time_sec` | float | yes | Model inference time |
| `preprocess_time_sec` | float | yes | Frame/input preparation time |
| `total_time_sec` | float | yes | End-to-end trial time |
| `peak_vram_mb` | float | no | Peak GPU memory if measurable |
| `success` | bool | yes | Trial completed |
| `error_type` | string | no | e.g. OOM, runtime, parse |
| `error_message` | string | no | Diagnostic text |
| `model_revision` | string | yes | Exact checkpoint revision |
| `created_at` | datetime | yes | Measurement timestamp |

## 11.2 `results/benchmarks/benchmark_summary.csv`

One row = benchmark model × condition summary.

| Field | Type | Meaning |
|---|---|---|
| `benchmark_id` | string | Benchmark run |
| `model_id` | string | Evaluator |
| `condition` | string | TO/RTC/ITC |
| `n` | int | Attempted trials |
| `success_count` | int | Successful trials |
| `failure_count` | int | Failures |
| `mean_total_time_sec` | float | Mean end-to-end latency |
| `median_total_time_sec` | float | Median latency |
| `p95_total_time_sec` | float | 95th percentile latency |
| `mean_inference_time_sec` | float | Mean inference latency |
| `peak_vram_mb` | float | Maximum measured VRAM |
| `projected_100_targets_hours` | float | Projected 3-condition runtime |
| `projected_300_targets_hours` | float | Projected 3-condition runtime |
| `projected_all_eligible_hours` | float | Projection using current eligible count |

## 11.3 `results/raw/predictions.csv`

One row = one evaluator model × one trial.

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `run_id` | string | yes | Full experiment run ID |
| `trial_id` | string | yes | FK → `trials.csv` |
| `target_id` | string | yes | Convenience target ID |
| `model_id` | string | yes | qwen/internvl/llava |
| `model_revision` | string | yes | Exact checkpoint revision |
| `condition` | string | yes | TO/RTC/ITC |
| `prediction` | string | no | Parsed/normalized A/B/C when available |
| `raw_response` | string | yes | Exact model output |
| `inference_time_sec` | float | yes | VLM time |
| `preprocess_time_sec` | float | yes | Input preparation time |
| `total_time_sec` | float | yes | End-to-end time |
| `peak_vram_mb` | float | no | Peak VRAM if recorded |
| `success` | bool | yes | Runtime success |
| `parse_status` | string | yes | `valid`, `invalid`, or `empty` |
| `error_type` | string | no | Runtime/parse error category |
| `error_message` | string | no | Diagnostic text |
| `prompt_version` | string | yes | Prompt used |
| `started_at` | datetime | yes | Start timestamp |
| `completed_at` | datetime | yes | Completion timestamp |

## 11.4 `results/scored/scores.csv`

One row = one evaluator × trial after scoring.

| Field | Type | Meaning |
|---|---|---|
| `run_id` | string | Run |
| `trial_id` | string | Trial |
| `target_id` | string | Target |
| `model_id` | string | Evaluator |
| `condition` | string | TO/RTC/ITC |
| `prediction` | string/null | Model answer |
| `correct_option` | string | Ground truth letter |
| `correct` | bool | Whether prediction matched |
| `valid_response` | bool | Valid A/B/C |
| `answer_type_selected` | string/null | `original`, `distractor_1`, or `distractor_2` |
| `score` | int | 1 or 0 |

## 11.5 `results/statistics/condition_accuracy.csv`

| Field | Type | Meaning |
|---|---|---|
| `run_id` | string | Run |
| `model_id` | string | Evaluator |
| `condition` | string | TO/RTC/ITC |
| `n` | int | Total trials |
| `correct_count` | int | Correct trials |
| `invalid_count` | int | Invalid outputs |
| `accuracy` | float | Correct / total under frozen scoring rule |

## 11.6 `results/statistics/paired_tests.csv`

| Field | Type | Meaning |
|---|---|---|
| `run_id` | string | Run |
| `model_id` | string | Evaluator |
| `comparison` | string | `RTC_vs_TO`, `RTC_vs_ITC`, or `TO_vs_ITC` |
| `test` | string | `mcnemar` |
| `statistic` | float | Test statistic |
| `p_value` | float | Raw p-value |
| `adjusted_p_value` | float | Holm-adjusted p-value |
| `significant` | bool | Significance at configured alpha |
| `delta_accuracy` | float | First condition minus second |

Cochran Q may be written as an additional row using `comparison=TO_vs_RTC_vs_ITC` and `test=cochran_q`, with pairwise-only fields left empty where not applicable.

## 11.7 `results/statistics/confidence_intervals.csv`

| Field | Type | Meaning |
|---|---|---|
| `run_id` | string | Run |
| `model_id` | string | Evaluator |
| `estimand` | string | Condition accuracy or named delta |
| `estimate` | float | Point estimate |
| `ci_lower` | float | Lower CI |
| `ci_upper` | float | Upper CI |
| `confidence_level` | float | e.g. 0.95 |
| `bootstrap_resamples` | int | e.g. 10000 |
| `resampling_unit` | string | `source_video` |

## 11.8 `results/statistics/category_results.csv`

Optional secondary analysis; one row = model × category × condition.

| Field | Type | Meaning |
|---|---|---|
| `run_id` | string | Run |
| `model_id` | string | Evaluator |
| `crime_category` | string | Source category |
| `condition` | string | TO/RTC/ITC |
| `n` | int | Trials |
| `correct_count` | int | Correct |
| `invalid_count` | int | Invalid |
| `accuracy` | float | Category accuracy |

Do not emphasize category analysis in the paper unless sample sizes support it.

## 11.9 `results/tables/table_dataset_models.csv`

Derived paper table. One row per evaluator model.

| Field | Meaning |
|---|---|
| `target_count` | Final retained targets |
| `category_count` | Included crime categories |
| `context_before_sec` | Frozen before window |
| `context_after_sec` | Frozen after window |
| `target_frames` | Target frame count |
| `before_frames` | Before-context frame count |
| `after_frames` | After-context frame count |
| `model_id` | Stable model name |
| `model_name` | Full checkpoint name |
| `family` | Model family |
| `quantization` | Inference quantization |

## 11.10 `results/tables/table_main_results.csv`

| Field | Meaning |
|---|---|
| `model_id` | Evaluator |
| `to_accuracy` | TO accuracy |
| `rtc_accuracy` | RTC accuracy |
| `itc_accuracy` | ITC accuracy |
| `delta_rtc_to` | RTC − TO |
| `delta_itc_to` | ITC − TO |
| `delta_rtc_itc` | RTC − ITC |

## 11.11 `results/tables/table_significance.csv`

| Field | Meaning |
|---|---|
| `model_id` | Evaluator |
| `comparison` | Paired comparison |
| `delta_accuracy` | Difference |
| `p_value` | Raw p |
| `adjusted_p_value` | Holm-adjusted p |
| `significant` | Boolean |
| `ci_lower` | Bootstrap lower bound |
| `ci_upper` | Bootstrap upper bound |

## 11.12 Markdown reports

### `reports/benchmark.md`

Contains:

- hardware/config;
- model revisions;
- sample size;
- latency/VRAM/failure summary;
- projected runtime;
- recommendation evidence for final dataset-size decision.

### `reports/experiment-summary.md`

Contains:

- frozen benchmark version;
- target/model counts;
- main condition accuracies/deltas;
- statistical results;
- no unsupported causal interpretation.

### `reports/error-summary.md`

Contains:

- runtime failures;
- invalid responses;
- parse errors;
- OOMs;
- counts by model/condition;
- representative diagnostics where useful.

---

# 12. Designer Module Contract

```text
designer/
├── __init__.py
├── designer.py
└── diagrams/
```

`designer.py` generates reproducible PDF diagrams.

Initial conceptual functions:

```python
build_tce_method_diagram(...)
build_system_workflow_diagram(...)
build_dataset_flow_diagram(...)
```

Only implement diagrams actually needed.

Primary paper diagram:

```text
TO:   [ t1_i ]
RTC:  [ t0_i ][ t1_i ][ t2_i ]
ITC:  [ t0_j ][ t1_i ][ t2_j ]
```

It must make clear that the target event and answer options remain fixed while context changes.

Output examples:

```text
designer/diagrams/tce-method.pdf
designer/diagrams/system-workflow.pdf
designer/diagrams/dataset-flow.pdf
```

Methodology/system diagrams belong here. Result plots belong in `experiments/results/figures/`.

---

# 13. Scripts Contract

Initial contents:

```text
scripts/
└── commit.sh
```

The existing DFX-2 script is a starting point only. Before use in TCE:

- replace DFX-2 names/messages;
- update root markers to the final TCE structure;
- change archive output to `../tce.zip` if archive generation is retained;
- protect raw dataset video areas;
- protect `data/clips/`;
- protect checkpoint directories without excluding tracked model code;
- preserve safe cache/junk cleanup;
- preserve `--dry-run`, `--verbose`, and commit-message support;
- ensure archive contains committed Git state only.

Do not add more scripts until a real development need exists.

---

# 14. Exact `configs/tce.yaml` Contract

`configs/tce.yaml` is the single primary system/experiment configuration.

```yaml
project:
  name: TCE
  version: "0.1.0"
  benchmark_version: "v1"
  seed: 42

paths:
  dataset_root: "data/dataset/uca"
  metadata_root: "data/metadata"
  clips_root: "data/clips"
  results_root: "experiments/results"
  diagrams_root: "designer/diagrams"

data:
  anomalous_only: true
  one_target_per_source: true
  require_crime_event_confirmation: true

target:
  min_duration_sec: 1.5
  max_duration_sec: 4.0
  selection_method: "deterministic"
  require_context_before: true
  require_context_after: true

context:
  before_sec: 3.0
  after_sec: 3.0
  itc_method: "seeded_cyclic_shift"
  donor_must_differ_from_target: true

exam:
  correct_source: "uca_annotation"

  distractors:
    strategy: "controlled_alternative_descriptions"
    count: 2
    generator: "mistral"

  option_count: 3
  balance_correct_position: true
  require_human_validation: true

frames:
  sampling_method: "uniform_centers"
  target_frames: 16
  before_frames: 8
  after_frames: 8
  persist_images: false
  persist_sampling_metadata: true

models:
  generators:
    mistral:
      model_id: "mistralai/Mistral-7B-Instruct-v0.3"
      checkpoint_path: "models/generators/mistral/checkpoint"
      quantization: "bnb_4bit"
      deterministic: true

  evaluators:
    qwen:
      model_id: "Qwen/Qwen2.5-VL-7B-Instruct-AWQ"
      checkpoint_path: "models/evaluators/qwen/checkpoint"
      quantization: "awq"
      backend: "transformers_qwen2_5_vl"
      min_pixels: 50176
      max_pixels: 100352
      attn_implementation: "flash_attention_2"
      flash_attn_version: "2.7.4.post1"

    internvl:
      model_id: "OpenGVLab/InternVL2_5-2B"
      checkpoint_path: "models/evaluators/internvl/checkpoint"
      quantization: "none"
      backend: "internvl_remote_code"
      frame_size: 448
      use_flash_attn: true

    llava:
      model_id: "lmms-lab/LLaVA-NeXT-Video-7B-32K"
      checkpoint_path: "models/evaluators/llava/checkpoint"
      quantization: "bnb_4bit"
      backend: "llava_next_native"
      native_model_name: "llava_mistral"
      conversation_template: "mistral_instruct"
      attn_implementation: "flash_attention_2"

inference:
  deterministic: true
  do_sample: false
  max_new_tokens: 8
  one_trial_per_session: true

benchmark:
  sample_size: 20
  conditions:
    - TO
    - RTC
    - ITC

  metrics:
    - inference_time_sec
    - preprocess_time_sec
    - total_time_sec
    - peak_vram_mb
    - success_rate

experiment:
  conditions:
    - TO
    - RTC
    - ITC
  resume: true
  save_raw_responses: true
  save_runtime_metrics: true

statistics:
  primary_metric: "accuracy"

  comparisons:
    - RTC_vs_TO
    - RTC_vs_ITC
    - TO_vs_ITC

  cochran_q: true
  mcnemar: true
  p_adjustment: "holm"

  bootstrap:
    enabled: true
    resamples: 10000
    confidence_level: 0.95

reporting:
  generate_tables: true
  generate_reports: true
  generate_figures: true

freeze:
  final_target_count: 469
  benchmark_id: "bench_fb262b2a92a0"
  benchmark_sample_size: 20
  manifest_path: "data/metadata/scientific_freeze_v1.json"
  git_tag: "tce-benchmark-v1"
  runtime:
    torch: "2.5.1+cu121"
    cuda: "12.1"
    transformers: "4.49.0"
    flash_attn: "2.7.4.post1"
```

## Configuration ownership

| Section | Primary consumers |
|---|---|
| `project` | all modules, freeze/version logic |
| `paths` | CLI/data/models/experiments/designer |
| `data` | `dataset.py`, `targets.py`, validation |
| `target` | `targets.py` |
| `context` | `contexts.py` |
| `exam` | `distractors.py`, `trials.py`, Mistral adapter |
| `frames` | `frames.py`, evaluator adapters |
| `models` | registry and model adapters |
| `inference` | evaluator adapters, runner |
| `benchmark` | `benchmark.py` |
| `experiment` | `runner.py` |
| `statistics` | `statistics.py` |
| `reporting` | reporting/tables |
| `freeze` | Phase-13 scientific freeze/version integrity |

The benchmark sample size was provisional through Phase 12. Phase 13 freezes all 469 approved targets after benchmark `bench_fb262b2a92a0` completed 180/180 model-condition trials successfully. The retained target set is defined by the frozen metadata plus `data/metadata/scientific_freeze_v1.json` and the `tce-benchmark-v1` Git tag.

Do not duplicate config values in source code when they can be read from `tce.yaml`.

---

# 15. Dependency-Aware Rebuild Contract

`tce data process` is safe only if stages respect dependencies.

## Human edits a distractor

Recompute:

```text
trials → frames (if trial IDs/order changed) → validation → freeze
```

Do not re-extract videos.

## Option-order logic changes

Recompute:

```text
trials → validation → freeze
```

Frame selections remain reusable if trial identity/segment inputs remain unchanged.

## Context duration changes

Recompute:

```text
contexts → trials → frames → validation → freeze
```

## Target eligibility/duration rules change

Recompute:

```text
targets → contexts → distractors/human validation as needed
→ trials → frames → validation → freeze
```

## Generator checkpoint changes

Regenerate **unapproved** distractors and invalidate downstream trial records. Never silently overwrite approved human edits.

## Evaluator checkpoint changes

Data artifacts remain valid. Invalidate only that evaluator's experiment results and downstream scoring/statistics/reporting.

## Reporting/table layout changes

Run:

```bash
tce experiments report
```

Never rerun VLM inference just to change presentation.

---

# 16. Human-Validation Boundary

Human review is the final manual boundary in dataset/exam construction.

Required review:

- target annotation accurately describes `t1`;
- target is appropriate for the anomalous/crime study;
- each distractor contains at least one visually incorrect or unsupported detail and remains a plausible competitor;
- each distractor remains close enough to the original event/context to be a meaningful competitor;
- neither distractor becomes correct or more accurate than the original;
- distractors do not rely on audio/speech content, private thoughts, motive, intent, causality, or unseen/off-screen information;
- options remain plausible and grammatical.

Generated and edited text are stored separately.

A normal rerun must not overwrite approved human material. After validation, rerunning:

```bash
tce data process
```

continues downstream automatically.

---

# 17. Sequential Implementation Workflow

This is the canonical start-to-finish implementation order.

## Phase 0 — Create public GitHub repository

1. Create public repository named `tce`.
2. Clone it to the Ubuntu machine.
3. Confirm correct `origin`.
4. Keep TCE separate from DFX/DFX-2.

**Gate:** clean clone, correct remote.

## Phase 1 — Scaffold the exact repository

Create the tree in Section 2, including:

- `README.md`;
- `.gitignore`;
- `pyproject.toml`;
- `configs/tce.yaml`;
- both docs;
- Python package placeholders;
- model checkpoint folders + `.gitkeep`;
- committed checkpoint metadata stubs;
- diagram folder;
- `scripts/commit.sh` adapted only after real root markers exist.

Do not invent the internal UCA source structure yet.

**Gate:** tree matches this document.

## Phase 2 — Environment and CLI shell

1. Clone the existing `dfx2_env` Conda environment to a dedicated TCE environment:

```bash
conda create --name tce_env --clone dfx2_env
```

2. Activate `tce_env` and use it for **all TCE development, implementation, testing, benchmarking, and experiment execution throughout the full development cycle**.
3. Do not modify `dfx2_env` for TCE work. Install, upgrade, or change TCE-specific dependencies only inside `tce_env`.
4. Implement `pyproject.toml`.
5. Implement `cli/main.py`, `cli/data.py`, and `cli/experiments.py`.
6. Verify from the active `tce_env`:

```bash
tce --help
tce data --help
tce experiments --help
```

**Gate:** `tce_env` is the active development/test environment and the CLI shell works before deep implementation.

## Phase 3 — Copy and inspect the real UCA dataset

1. Copy the UCA dataset into:

```text
data/dataset/uca/
```

Preserve its original internal directory structure, filenames, metadata, annotations, splits, and other supplied dataset records during the copy.

2. **Only after the dataset has been copied into `data/dataset/uca/`, inspect that local repository copy** to understand its actual internal structure. Do not invent or normalize the internal UCA structure before this inspection.
3. Implement/complete `data/processes/dataset.py` inspection logic against the copied dataset in `data/dataset/uca/`.

Determine:

- real annotation paths/formats;
- split layout;
- category layout;
- source video paths;
- missing/mismatched items;
- which original metadata/provenance files can be committed;
- how the observed structure should guide the implementation of the remaining data procedures.

4. Update/document `data/dataset/uca/` according to what is actually present in the copied dataset. Large/raw video files remain subject to the repository Git-ignore policy, but the local copy remains the working source used by TCE.

**Gate:** the copied UCA dataset has been inspected in place, its real structure is understood, and that structure is sufficient to guide development of the data procedures and source provenance records.

## Phase 4 — Implement `sources.csv`

Complete `dataset.py` source-manifest logic.

Requirements:

- anomalous/crime only;
- stable source IDs;
- source properties;
- source validation/exclusion reasons;
- deterministic rerun.

**Gate:** `sources.csv` conforms exactly to Section 6.2.

## Phase 5 — Implement targets

Implement `targets.py`:

1. enumerate eligible UCA events;
2. apply target/context-margin rules;
3. select deterministically;
4. persist candidate/final rows;
5. support human target validation;
6. extract approved `t1` clips.

**Gate:** `targets.csv` conforms to Section 6.3 and selected targets decode.

## Phase 6 — Implement context construction

Implement `contexts.py`:

1. build RTC from same source;
2. seeded deterministic donor ordering;
3. donor source != target source for ITC;
4. persist actual before/after context clips;
5. persist explicit provenance.

**Gate:** `contexts.csv` conforms to Section 6.4; no implicit runtime-only mapping.

## Phase 7 — Implement Mistral generator

Implement:

- generator base class;
- Mistral adapter;
- registry entry;
- checkpoint provenance;
- deterministic structured generation.

Smoke-test small annotation set.

Then wire `distractors.py`.

**Gate:** raw distractor generation is reproducible and `distractors.csv` schema is honored.

## Phase 8 — Human review distractors/targets

Review/record:

- target annotation match;
- crime-event suitability;
- distractor 1 validity;
- distractor 2 validity;
- any edits.

Rerun:

```bash
tce data process
```

to continue.

**Gate:** every retained target has one approved original and two approved final distractors.

## Phase 9 — Implement trials and frames

Implement `trials.py` and `frames.py`.

Requirements:

- balanced answer letters;
- fixed option order across all conditions/models;
- three trials per target;
- canonical 16 target frames;
- canonical 8 before + 8 after frames;
- identical target frame set across TO/RTC/ITC;
- no persistent frame images.

**Gate:** `trials.csv` and `frame_sampling.csv` conform to Sections 6.6–6.7.

## Phase 10 — Implement validation and orchestration

Implement `validation.py` and `process.py`.

`process.py` must correctly support:

```bash
tce data process
tce data process --dry-run
tce data process --force
tce data process --from-stage <stage>
tce data process --until-stage <stage>
```

Test dependency-aware invalidation.

**Gate:** full data build reaches a valid pre-benchmark candidate without unnecessary recomputation.

## Phase 11 — Implement evaluator adapters

Implement:

1. evaluator base;
2. Qwen;
3. InternVL;
4. LLaVA;
5. registry accessors.

For each:

- checkpoint resolution;
- configured quantization;
- canonical-frame input;
- deterministic exam prompt/inference;
- raw + normalized output;
- conservative explicit-choice parsing (bare letter, explicit answer label, or leading punctuated choice; no arbitrary prose search);
- VRAM release.

Smoke-test manually inspected TO/RTC/ITC examples.

**Gate:** all evaluators run without changing the canonical target frames.

## Phase 12 — Implement benchmark

Implement `benchmark.py` and CLI integration.

Run:

```bash
tce experiments benchmark --samples 20
```

Measure all three models and all three conditions.

Inspect:

- timing;
- preprocessing cost;
- VRAM;
- OOM/failures;
- parse failures;
- projections for 100, 300, and all eligible targets.

**Gate:** benchmark result files conform to Section 11.1–11.2 and support a defensible final dataset-size decision.

## Phase 13 — Freeze scientific configuration

Phase-12 evidence fixes the v1 scientific configuration as follows:

1. retain all **469** approved targets;
2. retain target duration **1.5–4.0 s**, RTC **±3 s**, and seeded-cyclic-shift ITC with a different donor;
3. retain canonical frames **16 target** and **8 before + 8 after** for context conditions;
4. retain evaluator quantization/preprocessing: Qwen AWQ with fixed 50176–100352 pixels/frame and FlashAttention2, InternVL unquantized with 448-pixel frame preprocessing and FlashAttention2, and LLaVA-NeXT-Video-7B-32K in NF4 bitsandbytes 4-bit with FlashAttention2;
5. retain project seed **42**, deterministic inference, and the configured accuracy/Cochran-Q/McNemar/Holm/source-video-bootstrap statistical plan;
6. do **not** rebuild targets, contexts, trials, or frames because the benchmark-supported final count is the already approved 469-target set; rerun validation and freeze only;
7. write `data/metadata/scientific_freeze_v1.json`, which hashes the scientific metadata/config, binds exact checkpoint revisions, and binds benchmark `bench_fb262b2a92a0`;
8. commit the manifest/config/code and tag that commit `tce-benchmark-v1`.

The Phase-13 freeze stage refuses to overwrite a changed v1 scientific state. After the manifest exists, scientifically defining data/exam stages are mutation-guarded. Any later scientific change requires a new `project.benchmark_version`, a new manifest path, and a new feasibility benchmark before freezing. Do not tune the dataset based on observed evaluator accuracy after this gate.

## Phase 14 — Implement scoring/statistics/reporting before full inference

Implement/test:

- `scoring.py`;
- `statistics.py`;
- `tables.py`;
- `reporting.py`;
- `tce experiments report`.

Use synthetic/mock predictions first.

Verify:

- answer parsing;
- invalid-response handling;
- accuracy;
- paired matching by target;
- Cochran Q;
- McNemar;
- Holm;
- source-video bootstrap;
- derived tables/reports.

**Gate:** analysis pipeline works before expensive full inference.

**Implemented Batch-C behavior.** `tce experiments report` now reparses the exact persisted raw response with the same conservative A/B/C parser used by the evaluators, applies the frozen invalid-response-as-zero rule, requires complete TO/RTC/ITC target pairing for statistical analysis, computes Cochran Q and exact two-sided McNemar tests with Holm correction, performs deterministic source-video bootstrap confidence intervals using the configured seed/resample count, derives category summaries/tables, and regenerates Markdown reports without invoking inference. The Phase-14 implementation changes no Phase-13 frozen scientific artifact or configuration value.

## Phase 15 — Run full experiment

Run:

```bash
tce experiments run
```

Operational rule:

- one evaluator at a time;
- persist each raw output immediately;
- resume safely;
- never overwrite valid results without force/invalidation.

After inference, automatically score/statistically analyze/report.

**Gate:** every frozen model × trial pair has a raw/scored record or explicit recorded failure.

**Implemented Batch-D behavior.** `tce experiments run` now derives one deterministic run ID from the Phase-13 scientific freeze, verifies the freeze and frozen runtime/checkpoint revisions, loads one evaluator at a time, persists every trial result atomically, resumes only missing model × trial pairs, and treats explicit failures/invalid parses as durable recorded attempts. `--force` invalidates only the selected evaluator(s), with checkpoint preflight before destructive invalidation. The frozen v1 run plans 469 targets × 3 conditions × 3 evaluators = 4,221 rows. After a complete present-model set, the runner invokes the Phase-14 downstream analysis automatically; if another evaluator is partially interrupted, analysis is deferred until that evaluator resumes to complete pairing.

## Phase 16 — Analyze/report

Run/re-run:

```bash
tce experiments report
```

Generate all Section 11 outputs.

Review:

- TO/RTC/ITC accuracies;
- RTC−TO, ITC−TO, RTC−ITC;
- confidence intervals;
- Cochran Q;
- McNemar/Holm;
- invalid rates;
- optional category analysis;
- representative helpful/distracting examples.

Interpretation belongs in the research/paper workflow, not by changing the benchmark.

**Implemented Batch-D behavior.** Phase 16 reuses the Phase-14 inference-free analysis pipeline and adds a full raw-completion gate, invalid/empty response rates by model/condition, and deterministic paired review pointers for helpful/distracting RTC/ITC changes. These examples are generated from persisted scores as review aids only and do not alter or reinterpret the frozen benchmark.

## Phase 17 — Design paper diagrams

Implement only the diagrams needed in `designer/designer.py`.

First priority:

```text
TO / RTC / ITC methodology diagram
```

Output PDF to `designer/diagrams/`.

Verify the diagram matches the frozen experiment exactly.

**Implemented Batch-E behavior.** `designer/designer.py` now generates only the required `designer/diagrams/tce-method.pdf`. The figure is driven by the frozen configuration and refuses condition/frame-budget drift. It shows the identical 16-frame target across TO/RTC/ITC, matched 8+8 surrounding frames in RTC/ITC, same-source real context for RTC, different-source donor context for ITC, and the answer/task/checkpoint invariants. ReportLab invariant output makes the PDF reproducible within the frozen dependency stack.

## Phase 18 — Reproducibility/release freeze

Before submission:

- verify Git-ignore protections;
- export environment;
- record GPU/driver/CUDA;
- record model IDs/revisions/quantization;
- preserve source provenance;
- preserve all seven metadata CSVs;
- preserve raw/scored/statistical result records;
- regenerate tables/reports/diagrams;
- adapt/test `commit.sh`;
- run cleanup dry-run;
- commit/push final state;
- create release/tag/archive if desired.

**Gate:** another researcher with source-data/model access can reconstruct the benchmark and rerun the experiment.

**Implemented Batch-E behavior.** `scripts/release.py` provides read-only dry-run preflight, release preparation, and hash verification. Preparation verifies the Phase-13 freeze and complete 4,221-row run, regenerates Phase-16 derived outputs and the Phase-17 diagram, exports Conda/pip and hardware/runtime information under `docs/env/`, and writes `docs/env/release-manifest.json` covering the seven canonical metadata CSVs, UCA annotation provenance, checkpoint metadata, raw/scored/statistical/table/report outputs, diagram, and environment exports. `scripts/commit.sh` now protects archived rejected checkpoint contents, verifies a prepared release before commit and after commit, supports an optional annotated release tag, and archives committed Git state only.

---

# 18. Quality Gates

## Dataset gate

- only anomalous/crime sources;
- no duplicate final source IDs;
- at most one selected target per source;
- timestamps valid;
- context margins valid;
- target/annotation human validated;
- clips decode;
- ITC donor differs from target source;
- donor assignment explicit.

## Frame gate

- target frame count matches config;
- target frames identical across TO/RTC/ITC;
- context frame budgets matched;
- exact indices/timestamps persisted;
- no donor frames substitute for `t1`.

## Exam gate

- original annotation preserved;
- two distinct controlled alternative descriptions;
- final distractors human approved;
- option order fixed across conditions/models;
- answer positions balanced.

## Model gate

- exact checkpoint revision recorded;
- checkpoint resolves locally;
- quantization fixed;
- deterministic inference works;
- canonical frames consumed unchanged;
- no conversation state leaks;
- smoke tests pass.

## Experiment gate

- benchmark complete;
- final dataset size frozen;
- analysis pipeline tested with mock predictions;
- raw persistence/resume tested;
- dry-run accurately previews work.

---

# 19. Session Continuation Protocol

At the start of any future development session:

1. read `docs/TCE-System.md` fully;
2. read `docs/TCE-Research.md` for scientific constraints;
3. inspect:

```bash
git status
git log --oneline -n 10
```

4. inspect the actual repository tree;
5. read `configs/tce.yaml`;
6. inspect current metadata/result files;
7. run the safest relevant preview:

```bash
tce data process --dry-run
```

or, after freeze:

```bash
tce experiments run --dry-run
```

8. identify the first incomplete phase in Section 17;
9. continue only from that point;
10. if architecture changes for a concrete reason, update this document in the same commit.

Do not redesign completed architecture merely because a new session starts.

---

# 20. Implementation Discipline

- prefer deterministic behavior over convenience defaults;
- persist provenance before optimization;
- make expensive work resumable;
- never silently regenerate human-approved artifacts;
- never let evaluator performance influence target/distractor selection after freeze;
- keep scientific frame selection model-independent;
- keep model-specific preprocessing inside adapters;
- keep CLI thin;
- derive analyses from persisted raw outputs;
- generate paper tables/diagrams from code;
- avoid extra files/modules without a real responsibility;
- commit after meaningful stable milestones;
- use dry-run before destructive/rebuilding operations;
- document deviations before running affected experiments.

---

# 21. Final End-to-End Workflow

Once implemented, normal operation is:

```bash
# Build/resume dataset and exam
tce data process

# After required human review
tce data process

# Measure local evaluator cost
tce experiments benchmark --samples 20

# Freeze final dataset/config and rebuild only affected stages
tce data process

# Run full frozen experiment
tce experiments run

# Recreate scoring/statistics/tables/reports without inference
tce experiments report
```

Paper/system diagrams are generated through `designer/designer.py` into `designer/diagrams/`.

The repository is complete when code, source provenance, seven canonical metadata files, frozen configuration, model provenance, experiment outputs, reports/tables, and paper diagrams all correspond to the same benchmark version and Git commit.


### Phase-12 evaluator feasibility note

The initial `lmms-lab/LLaVA-NeXT-Video-7B` checkpoint was rejected during the pre-freeze smoke benchmark because its 4096-token context cannot contain the 32-frame RTC/ITC visual sequence (~4608 pooled visual tokens before text). The benchmark-informed candidate is `lmms-lab/LLaVA-NeXT-Video-7B-32K`, preserving the LLaVA-NeXT-Video 7B evaluator family while providing the required 32768-token context. The pinned candidate revision is `c57a4c3d929968c32e0883cbfece239bdd0246bc`. The original 4K failure is retained as feasibility evidence.

## Phase 11 runtime compatibility (v5)

- The frozen PyTorch runtime remains `torch 2.5.1+cu121`. Qwen FlashAttention2 is pinned to `flash-attn 2.7.4.post1`; FlashAttention 2.8.3 uses `torch.library.wrap_triton`, which is unavailable in PyTorch 2.5.1.
- LLaVA-NeXT-Video-7B-32K remains the selected LLaVA family checkpoint. Its pinned native Mistral `generate()` path does not propagate the video modality into multimodal preparation, so TCE explicitly prepares the canonical frames with `modalities=["video"]` and then runs the parent Mistral generator on the resulting embeddings. No frames are removed or substituted.
- InternVL is unchanged. Because FlashAttention is an environment-wide dependency, rerun the 1-target InternVL smoke test after the FlashAttention pin before declaring the three-model runtime gate complete.
\n\n#### Phase-11 LLaVA generation freeze\n\nThe native LLaVA-32K adapter explicitly prepares video multimodal embeddings. When the native preparation path returns no attention mask for the single-example, unpadded benchmark batch, TCE supplies an all-ones 2D mask covering the complete prepared embedding sequence. Generation also receives an explicit pad token ID, using the tokenizer pad token when available and EOS otherwise. This is runtime hardening only; canonical frame identity, frame count, prompt wording, checkpoint identity, and answer options are unchanged.\n