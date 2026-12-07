# TCE System Specification

## 1. Purpose

This document is the implementation authority for the active Temporal Context Evaluation (TCE) repository. It defines the repository contract, deterministic data pipeline, evaluator integration, CLI surface, statistics workflow, testing policy, and packaging behavior required to reproduce the study described in `TCE-Research.md`.

The repository implements one active study only. Historical Study 1 machinery, donor-context conditions, deprecated evaluator families, release/freeze provenance systems, and alternative frame-rate experiments do not belong in the active codebase.

# 2. Non-Negotiable Study Contract

The active system must implement exactly these scientific inputs:

```text
targets:        469
source videos:  469 retained target sources
categories:     13 represented anomalous/crime categories
conditions:     ITE, CTX1, CTX2, CTX3
sampling:       fixed 4 fps
models:         qwen3, internvl35
project seed:   42
```

Condition intervals are:

```text
ITE  = [ts,     te)
CTX1 = [ts - 1, te + 1)
CTX2 = [ts - 2, te + 2)
CTX3 = [ts - 3, te + 3)
```

The full experiment size is:

```text
469 × 4 × 2 = 3,752 observations
```

For a target, the following must remain fixed across conditions:

- source video;
- target interval and target judgment;
- A/B/C option text;
- A/B/C option order;
- correct option;
- prompt version;
- evaluator checkpoint and inference configuration;
- canonical 4 fps frame-selection rule.

Only the visible continuous same-video temporal horizon changes.

# 3. Clean-Repository Rule

The active repository must not contain obsolete study machinery merely for historical continuity.

Remove or exclude:

- old TO/RTC/ITC condition semantics;
- donor-context or matched-control code;
- deprecated evaluator families;
- historical result files;
- benchmark/freeze/provenance gates from the earlier repository generation;
- release-manifest verification code;
- legacy model aliases;
- alternative frame-rate experiment code or metadata;
- obsolete scripts whose only purpose served earlier study phases.

The current repository should remain understandable without knowledge of Study 1.

# 4. Interactive Development Contract

Development and local validation should proceed one meaningful task at a time.

For interactive work:

- give one complete command block for the current task;
- let the user run the entire block;
- review its output before proceeding;
- use a text file upload rather than pasting very long output;
- minimize tests and prefer high-value targeted checks;
- do not repeatedly prepend environment activation or `cd` commands once the active environment/repository is already established.

This workflow is a development convention, not runtime code.

# 5. Target Development Environment

The known target system is approximately:

```text
GPU: NVIDIA GeForce RTX 4080 SUPER
VRAM: ~15.56 GiB
Python: 3.10.19
PyTorch: 2.5.1+cu121
transformers: 4.57.4
accelerate: 1.1.1
bitsandbytes: 0.50.2
flash-attn: 2.7.4.post1
qwen-vl-utils: 0.0.14
```

The implementation should remain compatible with the pinned package contract in `requirements.txt` and `pyproject.toml`.

# 6. Dataset Contract

The packaged UCA/UCF-Crime annotation files live under:

```text
data/dataset/uca/
```

Large video files are local assets and must not be committed or archived. The expected local path is:

```text
data/dataset/uca/UCF_Crimes/UCF_Crimes/Videos
```

The user may satisfy this with a directory or symlink.

`data/metadata/sources.csv` maps stable source IDs to the required source-video information.

`data/metadata/targets.csv` is authoritative study input and must contain exactly 469 retained targets, one per retained source video.

Each target must satisfy:

- human validation;
- 1.5–4.0 second duration;
- at least 3 seconds of source footage before and after;
- category agreement with its source;
- non-empty annotation;
- one retained target per source.

# 7. Human-Grounded Answer-Set Contract

Authoritative answer-side metadata is stored in:

```text
data/metadata/distractors.csv
data/metadata/human_review.csv
```

The final set contains:

```text
431 accepted_as_generated
38 human_edited
```

The final answer positions must remain:

```text
A = 157
B = 156
C = 156
```

Option ordering is deterministic per target and reused across all four conditions and both evaluators.

The Mistral generator is an optional reproduction utility only. `tce data prepare` must never call it and must never replace approved answer metadata.

# 8. Condition Construction

`data/processes/contexts.py` must construct all four cumulative conditions from each retained target.

Expected rows:

```text
469 targets × 4 conditions = 1,876 context rows
```

Every context row must persist:

- context ID;
- target ID;
- source ID;
- condition;
- context seconds;
- visible start/end in source time;
- target start/end relative to the visible model input.

The intervals must remain nested and continuous.

# 9. Canonical Frame-Sampling Contract

## 9.1 Fixed rule

The active repository supports one study sampling rate:

```text
4 fps
```

There is no public CLI control for selecting another rate.

## 9.2 Global source-time grid

The canonical temporal grid is anchored at source-video time zero:

```text
g_k = k / 4
```

For a visible half-open interval `[a,b)`, select integer grid indices satisfying:

```text
a <= k/4 < b
```

Implementation should compute the first and stop indices deterministically using decimal arithmetic so floating-point boundary error does not change eligibility.

## 9.3 Native-frame mapping

Each grid timestamp is mapped to the nearest native source frame.

Rules:

- use probed native FPS;
- exact half-frame ties choose the later native frame index;
- clamp only to legal source-frame bounds;
- preserve chronological ordering;
- do not interpolate frames;
- if multiple canonical timestamps map to one native frame, retain that frame once and persist duplicate grid indices.

## 9.4 Model independence

Canonical frame identities are selected before evaluator-specific preprocessing. Qwen and InternVL must therefore receive the same native frame sequence for a given target-condition pair.

## 9.5 Persistence

Canonical frame metadata is stored in:

```text
data/metadata/frame_sampling.csv
```

Required columns are:

```text
target_id
source_id
condition
sampling_fps
grid_index
grid_timestamp_sec
native_frame_index
native_frame_timestamp_sec
is_target_interval
sequence_index
duplicate_grid_indices
```

`sampling_fps` remains in the schema as an explicit audit field but must always equal `4` in the active study.

## 9.6 Expected frame counts

Approximate counts are:

```text
ITE   6–16
CTX1 14–24
CTX2 22–32
CTX3 30–40
```

Small source-grid boundary effects are acceptable.

# 10. Frame-Sampling Integrity Checks

`tce data validate` must reject a prepared state unless:

- every frame row uses 4 fps;
- every retained target has all four conditions;
- sequence indices are contiguous from zero;
- grid indices strictly increase within a target-condition sequence;
- each grid timestamp equals `grid_index / 4` within numeric tolerance;
- native frame indices strictly increase after duplicate removal;
- ITE contains only target-interval frames;
- canonical native frames are cumulatively nested:

```text
ITE ⊆ CTX1 ⊆ CTX2 ⊆ CTX3
```

- ITE target-event frames remain present in each expanded condition.

# 11. Evaluator Cohort

The registry exposes exactly two active evaluators.

## 11.1 Qwen

```text
short name: qwen3
model: Qwen/Qwen3-VL-4B-Instruct
revision: ebb281ec70b05090aa6165b016eac8ec08e71b17
checkpoint: models/evaluators/qwen3/checkpoint
precision: bfloat16
quantization: none
attention: flash_attention_2
```

The evaluator receives the canonical frames in chronological order and constructs its processor-specific video input without changing canonical frame identity.

## 11.2 InternVL

```text
short name: internvl35
model: OpenGVLab/InternVL3_5-8B
revision: 9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79
checkpoint: models/evaluators/internvl35/checkpoint
precision: bfloat16
quantization: bnb_8bit
attention: flash_attention_2
```

InternVL may perform its required 448-pixel/patch preprocessing after canonical selection.

# 12. Model Download Contract

Top-level model commands are:

```bash
tce models download-generator
tce models download-evaluators
```

`download-evaluators` installs both active evaluator checkpoints at their revision-pinned local paths.

`download-generator` installs only the optional Mistral utility.

Checkpoint contents are ignored by Git and by the generated repository archive.

# 13. Prompt and Parsing Contract

The prompt is identified by:

```text
tce_target_mcq_v1
```

It presents the target interval and options A/B/C and instructs the evaluator to respond with one option letter.

Inference contract:

```text
do_sample = false
max_new_tokens = 8
```

The answer parser must remain conservative. It may accept clearly explicit forms such as:

```text
A
Option: C
C. short explanation
Answer: B - explanation
```

It must reject ambiguous multi-option or explanatory-leading forms where the selected option is not syntactically unambiguous.

# 14. Trial Construction

`data/processes/trials.py` builds exactly 1,876 trials.

Each trial contains:

- stable trial ID;
- target/source IDs;
- condition;
- visible interval;
- target-relative interval;
- fixed `sampling_fps=4`;
- three option strings;
- correct option;
- deterministic option seed;
- prompt ID.

Trial IDs should remain stable for the active 4 fps design.

# 15. Data Preparation

Public command:

```bash
tce data prepare
```

It must perform, in order:

1. rebuild cumulative contexts;
2. rebuild fixed-option trials;
3. probe each required source video;
4. generate all canonical 4 fps frame rows;
5. verify selected native frames are decodable;
6. write metadata atomically;
7. run the complete deterministic validation suite.

No model inference occurs during data preparation.

# 16. Data Summary and Validation

Public commands:

```bash
tce data summary
tce data validate
```

Expected prepared metadata counts:

```text
targets:     469
contexts:    1,876
trials:      1,876
4fps targets:469
```

Summary output should remain concise.

# 17. Inference Runner

The runner is incremental and deterministic.

Public full-run command:

```bash
tce experiments run --model qwen3
tce experiments run --model internvl35
tce experiments run --model all
```

Allowed narrowing controls:

```text
--target-id
--condition
--limit
--force
```

There is no sampling-rate selector.

Successful existing model/trial rows are skipped unless `--force` is given. The runner persists each completed trial immediately so an interrupted run can resume.

On a runtime exception:

- persist a failure row;
- retain the exception type/message;
- stop the active run rather than converting the failure into an ordinary answer.

# 18. Smoke and Feasibility Commands

Smoke test:

```bash
tce experiments smoke --model qwen3
tce experiments smoke --model internvl35
```

The smoke test uses one representative target and the `ITE` and `CTX3` conditions.

Largest-input feasibility:

```bash
tce experiments feasibility --model qwen3
tce experiments feasibility --model internvl35
```

The command selects the target with the largest canonical 4 fps frame count for the requested condition, defaulting to `CTX3`.

The purpose is to verify the main study can run without dropping canonical frames.

# 19. Results Files

Generated runtime outputs live under:

```text
experiments/results/
```

Primary files are:

```text
raw_predictions.csv
scores.csv
statistics.json
condition_summary.csv
pairwise_summary.csv
main_results.md
report.md
```

These files are scientific experiment artifacts and are eligible for Git tracking. Finalized outputs should be committed so a repository state can preserve the exact results associated with that implementation state.

# 20. Scoring

`tce experiments score` joins raw predictions to the authoritative 1,876-trial truth table.

Scoring rules:

- valid correct parse → `1`;
- valid incorrect parse → `0`;
- invalid parse after successful inference → `0`;
- runtime failure → blank correctness so complete paired statistics cannot proceed silently.

Predictions that reference unknown trial IDs must be rejected.

# 21. Statistical Analysis

Public command:

```bash
tce experiments statistics
```

Analysis is separate for each evaluator and uses an estimation-first paired framework.

## 21.1 Primary estimands

Report condition accuracy for:

```text
ITE
CTX1
CTX2
CTX3
```

and the four paired accuracy differences:

```text
CTX1_vs_ITE
CTX2_vs_CTX1
CTX3_vs_CTX2
CTX3_vs_ITE
```

Each contrast also retains descriptive `gain` and `loss` counts for incorrect→correct and correct→incorrect target transitions. No null-hypothesis significance test, p-value, multiplicity correction, or binary significance field belongs to the active analysis outputs. Reported 95% BCa intervals are unadjusted for multiplicity.

## 21.2 BCa bootstrap intervals

Use:

```text
resamples: 10,000
confidence: 0.95
method: BCa
unit: retained source-video target
pairing: preserve complete ITE/CTX1/CTX2/CTX3 vector
seed: 42
```

The complete four-condition vector for one target must remain intact within every bootstrap draw. The same target-level resample indices are applied to all four condition columns.

## 21.3 Reproducibility evidence command

Public command:

```bash
tce experiments evidence
```

This is a post-hoc reporting command over finalized V1 metadata and `scores.csv`; it does not load evaluator checkpoints or run inference. It generates duration/frame-count stratification, ITE→CTX1 discordant-pair counts, exact nonconforming-response counts, exploratory increment contrasts, deterministic qualitative-inspection candidates, and manuscript Figure 2. Figure 2 is emitted as PDF and 300-dpi PNG at 3.45 inches wide, below the 3.5-inch single-column limit.

For each scalar statistic, BCa uses:

1. the observed point estimate;
2. the deterministic bootstrap distribution;
3. the bias-correction term from the observed estimate's mid-rank in that distribution;
4. the acceleration term from leave-one-target-out jackknife estimates; and
5. adjusted two-sided 95% bootstrap quantiles.

The implementation uses NumPy plus Python's standard-library normal distribution utilities and must not add SciPy as a runtime dependency solely for BCa calculation.

## 21.3 Output schema

`condition_summary.csv` includes:

```text
model,sampling_fps,scope,condition,n,correct,valid,invalid,accuracy,ci_lower,ci_upper,ci_method
```

`pairwise_summary.csv` includes:

```text
model,sampling_fps,scope,comparison,first,second,n,delta_accuracy,ci_lower,ci_upper,ci_method,gain,loss
```

`statistics.json` records the estimation framework, bootstrap provenance, planned contrasts, and per-model condition/contrast estimates.

# 22. Reporting

`tce experiments report` generates:

- a compact main-results Markdown table with condition accuracies and paired effect estimates;
- a research-facing report with 95% BCa intervals, gain/loss transitions, and explicit RQ1/RQ2 summaries.

Reporting must use only the active ITE/CTX1/CTX2/CTX3 terminology and must not add p-value or binary-significance language.

# 23. CLI Design

The top-level CLI contains exactly:

```text
tce data
tce experiments
tce designer
tce models
```

Data commands:

```text
generate
prepare
validate
summary
```

Experiment commands:

```text
run
smoke
feasibility
score
statistics
report
```

Designer command:

```text
build
```

Model commands:

```text
download-generator
download-evaluators
```

The CLI should remain small and explicit rather than expose internal implementation stages as public commands.

# 24. Repository Layout

The intended source layout is:

```text
README.md
LICENSE
.gitignore
requirements.txt
pyproject.toml
configs/
  tce.yaml
cli/
  main.py
  data.py
  experiments.py
  designer.py
  models.py
data/
  dataset/uca/
  metadata/
  processes/
designer/
  designer.py
  diagrams/.gitkeep
experiments/
  runner.py
  scoring.py
  statistics.py
  tables.py
  reporting.py
  results/.gitkeep
models/
  downloads.py
  registry.py
  evaluators/
    qwen3/
    internvl35/
  generators/
    mistral/
scripts/
  commit.sh
tests/
  test_core_data.py
  test_analysis.py
  test_cli_models_generator.py
docs/
  TCE-Research.md
  TCE-System.md
```

# 25. `configs/tce.yaml` Contract

The active configuration must declare:

- project name/version/seed;
- repository paths;
- expected source/target counts;
- target duration/context eligibility;
- four experimental conditions and 0/1/2/3-second horizons;
- fixed `frames.sampling_fps: 4`;
- grid anchor and native-frame tie-break rule;
- revision-pinned generator and evaluator metadata;
- deterministic inference settings;
- planned statistical comparisons and bootstrap settings.

Configuration must not contain inactive study branches.

# 26. Core Module Responsibilities

## `data/processes/targets.py`

Validate and load the 469 authoritative targets only.

## `data/processes/contexts.py`

Construct the four cumulative visible intervals.

## `data/processes/trials.py`

Assign fixed answer order and construct the 1,876 fixed-4-fps logical trials.

## `data/processes/frames.py`

Construct the source-time-anchored 4 fps grid, map to native frames, verify decodability, persist canonical metadata, and decode selected frames for inference.

## `data/processes/process.py`

Orchestrate deterministic preparation.

## `data/processes/validate.py`

Validate authoritative metadata, deterministic derivatives, fixed 4 fps grid consistency, and cumulative frame nesting.

## `data/processes/generate.py`

Optionally reproduce Mistral distractor drafts into `data/generated/` without changing authoritative metadata.

## `models/downloads.py`

Download the pinned generator/evaluator revisions to their local checkpoint paths.

## `models/evaluators/*/model.py`

Apply model-specific preprocessing only after receiving canonical frames, execute deterministic inference, and return timing/VRAM/parse information.

## `experiments/runner.py`

Select active trials, validate inputs, run inference incrementally, and persist raw rows.

## `experiments/scoring.py`

Conservatively score persisted model responses against authoritative trial truth.

## `experiments/statistics.py`

Perform the paired main analysis only.

## `experiments/tables.py`

Generate compact main-result tables.

## `experiments/reporting.py`

Generate the human-readable research report.

## `designer/designer.py`

Generate the cumulative four-condition methodology figure and show the fixed 4 fps study rule.

# 27. `scripts/commit.sh` Contract

The repository commit helper is deliberately a no-switch workflow.

The user runs:

```bash
./scripts/commit.sh
```

The script must automatically:

1. locate the Git repository root;
2. clean common development residue;
3. prune large/local paths so cleanup does not traverse or alter videos or checkpoints;
4. show repository status;
5. stage all changes with `git add -A`;
6. create a commit named `TCE implementation update` when staged changes exist;
7. run `git push` unconditionally so the current branch is synchronized with its configured remote;
8. recreate `~/tce.zip` from committed `HEAD` using `git archive`;
9. prefix archive contents with `tce/`.

The script must use Bash only and must not run scientific validation, model inference, Python release tooling, or historical release-manifest checks.

Cleanup targets include common residue such as:

```text
__pycache__
.pytest_cache
.mypy_cache
.ruff_cache
.nox
.tox
.hypothesis
.ipynb_checkpoints
.cache
.eggs
htmlcov
.staging
*.egg-info
*.pyc
*.pyo
*.pyd
*.log
*.tmp
*.swp
*.swo
.coverage*
.DS_Store
```

Cleanup must prune at minimum:

```text
.git
virtual-environment directories
node_modules
data/dataset/uca/UCF_Crimes/UCF_Crimes/Videos
models/generators/mistral/checkpoint
models/evaluators/qwen3/checkpoint
models/evaluators/internvl35/checkpoint
```

The script must not delete experiment results, generated research figures, or regenerated distractor drafts. These are versionable scientific artifacts and may be scientifically valuable.

# 28. `.gitignore` Contract

Git must ignore only local or non-versionable artifacts such as:

- Python/runtime caches;
- local environment/secrets;
- UCF-Crime video assets;
- evaluator and generator checkpoint contents.

Git must **not** ignore:

- `experiments/results/`;
- `designer/diagrams/`;
- `data/generated/`.

These scientific artifacts are eligible for version control. Required `.gitkeep` placeholders may remain tracked.

# 29. Testing Strategy

Automated testing should remain intentionally small.

The minimum high-value tests cover:

- 469-target / 1,876-context / 1,876-trial invariants;
- A/B/C balance and option invariance across conditions;
- direct source-time-anchored 4 fps grid behavior;
- cumulative frame and interval nesting;
- conservative answer parsing;
- deterministic paired statistical utilities;
- top-level CLI surface;
- optional Mistral generation isolation from authoritative metadata.

Do not grow a large test suite that duplicates deterministic data validation without a clear reason.

# 30. Interactive Local Model Tests

The minimal sequence after code/data changes is:

### Stage A — static automated tests

```bash
pytest
```

### Stage B — prepared-data validation

```bash
tce data validate
```

If frame-selection logic changed and videos are available, rerun:

```bash
tce data prepare
```

### Stage C — Qwen smoke

```bash
tce experiments smoke --model qwen3
```

### Stage D — InternVL smoke

```bash
tce experiments smoke --model internvl35
```

### Stage E — largest CTX3 input if required

```bash
tce experiments feasibility --model qwen3
tce experiments feasibility --model internvl35
```

Only after those targeted checks should the full 3,752-observation experiment be launched.

# 31. Failure and Resume Policy

Inference outputs are incremental.

A runtime-successful row is skipped on rerun unless `--force` is explicitly selected.

A failed row records its error and does not become a synthetic prediction.

If preprocessing or other scientific-input code changes after predictions exist, affected predictions must be rerun deliberately rather than mixed silently with older rows.

Correctness must never determine whether a row is rerun.

# 32. Packaging Rules for `tce.zip`

The canonical development archive is:

```text
~/tce.zip
```

It must be generated from committed Git `HEAD`, not by recursively zipping the working directory.

Required command semantics:

```bash
git archive --format=zip --prefix=tce/ --output="$HOME/tce.zip" HEAD
```

This naturally excludes ignored local videos, model weights, caches, and untracked residue. Tracked experiment results, generated research figures, and regenerated distractor drafts are included in the archive.

The archive must include all Git-tracked source code, configuration, docs, metadata, tests, and packaged small UCA/UCF-Crime annotation files needed for the repository.

# 33. Minimum Acceptance Criteria

A clean active repository is acceptable when all of the following hold:

- configuration specifies only the four cumulative conditions and fixed 4 fps sampling;
- no inactive experiment-selection code remains;
- `data/metadata/` contains no obsolete study subset file;
- `frame_sampling.csv` contains only fixed 4 fps canonical rows;
- `tce data validate` passes;
- tests pass;
- CLI contains no inactive sampling controls;
- statistics produce only the main paired analysis;
- reports and designer output describe only the active design;
- model download commands target only Mistral utility + Qwen3 + InternVL3.5;
- `scripts/commit.sh` cleans, commits, pushes, and creates `~/tce.zip` with one command;
- Git ignores videos, checkpoints, caches, and local secrets while allowing experiment results, generated figures, and `data/generated/` artifacts to be versioned;
- README fully documents the active workflow.

# 34. Final System Position

The active TCE implementation is a deliberately simple two-model, four-condition, fixed-4-fps system. Canonical frame selection is deterministic and model-independent; answer sets are human-grounded and fixed; inference is incremental; analysis is paired at the target/source-video level; and one Bash command maintains the Git/remote/archive workflow.
