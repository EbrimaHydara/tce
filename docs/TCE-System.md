# TCE System Specification

## 1. Purpose

This document is the implementation authority and session-handoff specification for the revised **Temporal Context Evaluation (TCE)** repository.

It is intentionally written so that it can be uploaded by itself at the start of a future ChatGPT session and used to continue development of the complete `tce` repository without relying on prior chat history.

The target deliverable is a clean, downloadable:

```text
tce.zip
```

that can be extracted and tested on the user's local Ubuntu development machine.

The scientific study implemented by the repository is defined in `docs/TCE-Research.md`. This system document defines repository structure, configuration, deterministic data construction, frame sampling, evaluator integration, inference, statistics, CLI behavior, interactive testing, and final packaging.

---

# 2. Non-Negotiable Study Contract

The active TCE repository implements exactly four main conditions:

```text
ITE
CTX1
CTX2
CTX3
```

Definitions for target interval `[t_s, t_e)`:

```text
ITE  = [t_s,     t_e)
CTX1 = [t_s - 1, t_e + 1)
CTX2 = [t_s - 2, t_e + 2)
CTX3 = [t_s - 3, t_e + 3)
```

The conditions are cumulative and temporally continuous. All context comes from the same source video as the target.

Main frame density:

```text
4 fps
```

Frame-density ablation:

```text
8 fps on a deterministic 235-target stratified subset
```

Evaluators:

```text
Qwen/Qwen3-VL-4B-Instruct
OpenGVLab/InternVL3_5-8B
```

Main experimental size:

```text
469 targets × 4 conditions × 2 models = 3,752 model-trial observations
```

8 fps ablation size:

```text
235 targets × 4 conditions × 2 models = 1,880 additional model-trial observations
```

The 235 corresponding 4 fps rows come from the main experiment and are reused for the density comparison.

---

# 3. Clean-Repository Rule

The revised repository is a clean implementation of the new cumulative same-video study.

Do **not** carry forward historical experiment outputs or special machinery whose purpose is to preserve or verify a previous study state.

The active repository must not contain:

- historical prediction/result tables from an earlier experiment;
- cross-video donor-context construction;
- old condition aliases or compatibility mappings;
- scientific-freeze manifests or freeze commands;
- provenance manifests/hashes used as experimental gates;
- benchmark IDs treated as scientific artifacts;
- checkpoint provenance-verification gates;
- release-audit or release-verification Python scripts;
- historical run tracking whose purpose is preserving an old completed experiment;
- deprecated evaluator families or their configuration/code;
- residual documentation describing a previous experimental design.

Normal research artifacts are still required: configuration, selected-target metadata, frame-sampling tables, trial tables, raw predictions, scores, statistics, tables, and reports.

The reproducibility approach is intentionally simple:

> **Public repository + complete README + deterministic configuration + ordinary generated experiment files.**

No separate “provenance subsystem” should be built.

---

# 4. Interactive Development and Testing Contract

This workflow is mandatory when developing or debugging the repository with the user.

## 4.1 One task at a time

The assistant should provide **one development/testing task at a time**. A task may contain multiple shell commands when they logically belong together.

The user runs the entire task locally and pastes the CLI output back for review.

Only after reviewing that output should the assistant issue the next task.

## 4.2 Long output

If output is long, commands should redirect it to a `.txt` file and the user should upload that file rather than pasting thousands of lines into chat.

## 4.3 Minimal testing

Testing should be targeted and economical. Do not run a large test matrix when a small smoke test answers the current engineering question.

Preferred progression:

```text
static/config checks
-> metadata/data-construction smoke test
-> frame-sampling integrity test
-> one-target evaluator smoke tests
-> worst-case CTX3 feasibility tests
-> small paired benchmark
-> full main experiment only after prior stages pass
-> 8 fps ablation only after its feasibility gate passes
```

## 4.4 No redundant shell setup

Once the user confirms the conda environment is active and the working directory is the repository root, subsequent command blocks should not repeatedly include `conda activate ...` or `cd ...` unless a context change requires it.

## 4.5 Output review

The assistant must inspect pasted/uploaded CLI output before progressing. If a failure occurs, fix the current failure before adding unrelated changes.

Do not tell the user to wait for work to be performed later. Development/fixes must be provided in the active response.

## 4.6 Packaging during development

When repository code is created or materially revised in ChatGPT, provide an updated downloadable `tce.zip` for the user to test locally when that is the most practical handoff.

Do not include model weights, large source videos, caches, or generated full-run results inside `tce.zip` unless explicitly requested.

---

# 5. Known Target Development Environment

Target local machine:

```text
GPU: NVIDIA GeForce RTX 4080 SUPER
VRAM: approximately 15.56 GiB
OS: Ubuntu development environment
Python: 3.10.19
```

Known compatible software baseline:

```text
PyTorch:        2.5.1+cu121
torchvision:    0.20.1+cu121
transformers:   4.57.4
accelerate:     1.1.1
bitsandbytes:   0.50.2
flash-attn:     2.7.4.post1
qwen-vl-utils:  0.0.14
```

CUDA availability and BF16 support have already been demonstrated on this machine.

The repository should expose environment installation instructions in `README.md` and provide a pinned environment/requirements file appropriate to the final implementation.

Do not assume that the CUDA version printed by `nvidia-smi` must equal the CUDA version used to build PyTorch.

---

# 6. Dataset Contract

TCE uses UCA annotations over UCF-Crime surveillance videos.

Known prepared inventory:

```text
944 eligible anomalous/crime source videos
8,347 annotated event rows
469 approved targets
13 anomalous/crime event categories represented in the retained set
```

Target constraints:

```text
anomalous/crime sources only
one retained target per source video
target duration: 1.5 to 4.0 seconds
minimum usable pre-target footage: 3.0 seconds
minimum usable post-target footage: 3.0 seconds
human-validated target/answer set required
```

All 469 retained targets support the complete ITE/CTX1/CTX2/CTX3 design.

Normal/non-crime sources are excluded from the evaluation.

The repository should expect the dataset under a configurable root, with the default:

```text
data/dataset/uca
```

Large source videos should not be duplicated into the repository archive. A local symlink to an existing UCF-Crime video directory is acceptable and should be documented in the README.

---

# 7. Human-Grounded Answer-Set Contract

Each target has exactly three answer options:

1. the original human-authored UCA description;
2. controlled alternative description 1;
3. controlled alternative description 2.

Existing human-review state:

```text
469 target sets
431 accepted as generated
38 human edited
0 pending
0 rejected
```

Correct-answer position distribution:

```text
A = 157
B = 156
C = 156
```

These approved answer sets should be reused unchanged in the revised study.

For a target, the answer text and A/B/C order must be identical across:

```text
ITE
CTX1
CTX2
CTX3
4 fps
8 fps ablation
Qwen
InternVL
```

Optional distractor-regeneration support may retain:

```text
mistralai/Mistral-7B-Instruct-v0.3
revision: c170c708c41dac9275d15a8fff4eca08d52bab71
```

but Mistral is a generator utility only, not an evaluated model.

---

# 8. Condition Construction

For each target row containing source-video timestamps:

```text
t_s = target start in source-video seconds
t_e = target end in source-video seconds
```

construct:

```text
ITE:
  visible_start = t_s
  visible_end   = t_e
  target_start_in_input = 0.0
  target_end_in_input   = t_e - t_s

CTX1:
  visible_start = t_s - 1.0
  visible_end   = t_e + 1.0
  target_start_in_input = 1.0
  target_end_in_input   = 1.0 + (t_e - t_s)

CTX2:
  visible_start = t_s - 2.0
  visible_end   = t_e + 2.0
  target_start_in_input = 2.0
  target_end_in_input   = 2.0 + (t_e - t_s)

CTX3:
  visible_start = t_s - 3.0
  visible_end   = t_e + 3.0
  target_start_in_input = 3.0
  target_end_in_input   = 3.0 + (t_e - t_s)
```

All intervals should be treated consistently as half-open `[start, end)` intervals for sampling logic.

Condition construction must not create separate pre/target/post video files unless needed transiently for debugging. The canonical scientific representation is the source video plus visible interval and sampled frame indices/timestamps.

---

# 9. Canonical Frame-Sampling Contract

## 9.1 Core principle

Frame selection is model-independent and time-density based.

The repository must not use separate fixed budgets such as “N target frames + M context frames.”

The same sampling rule applies to the full visible interval.

## 9.2 Master 8 fps temporal grid

Anchor an 8 fps temporal grid to source-video time zero:

```text
g_k = k / 8.0 seconds
```

For interval `[a, b)`, eligible 8 fps grid points satisfy:

```text
a <= g_k < b
```

## 9.3 Main 4 fps samples

Main-study samples are exactly the even-index points of the 8 fps grid:

```text
k % 2 == 0
```

Equivalent temporal spacing:

```text
0.25 seconds
```

This guarantees:

```text
F_4fps ⊂ F_8fps
```

for every target and condition.

## 9.4 Mapping grid times to native frames

For each grid timestamp:

1. determine the nearest native video frame by source presentation timestamp/index;
2. apply a fixed tie-breaking rule;
3. record requested timestamp, selected native index, and selected native timestamp;
4. never synthesize/interpolate a frame;
5. if duplicate native indices occur, retain one canonical instance and record the duplicate mapping condition.

The selected UCF-Crime sources are approximately 30 fps, so 4 fps and 8 fps are both below native frame rate.

## 9.5 Ordering

Frames must be supplied to evaluators in ascending source-video temporal order.

## 9.6 Persistence

Persist canonical sampling metadata in:

```text
data/metadata/frame_sampling.csv
```

Recommended columns:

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
```

Do not persist extracted frame images by default. Decode them from recorded indices/timestamps at inference time.

## 9.7 Expected counts

Approximate 4 fps counts:

```text
ITE:   6-16
CTX1: 14-24
CTX2: 22-32
CTX3: 30-40
```

Approximate 8 fps counts:

```text
ITE:  12-32
CTX1: 28-48
CTX2: 44-64
CTX3: 60-80
```

Small boundary/grid-phase differences are acceptable if generated by the fixed global grid.

---

# 10. Frame-Sampling Integrity Checks

Before model inference, automated checks must verify:

1. every target has all four main conditions;
2. every condition interval lies within the source video;
3. frame timestamps are strictly nondecreasing;
4. native frame indices are valid;
5. no model-specific frame selection has occurred;
6. every ITE sampled frame belongs to the target interval;
7. for the same density, sampled target-interval frames in ITE are also present in CTX1/CTX2/CTX3;
8. CTX1 frame set is contained in CTX2 and CTX2 in CTX3 at the same density, subject only to identical timestamp-to-native-frame deduplication;
9. every 4 fps sampled frame is present in the corresponding 8 fps sample set;
10. no interpolation or fabricated frames are used.

The CLI should expose a concise validation command rather than a provenance/freeze mechanism.

Example desired interface:

```bash
tce data validate
```

---

# 11. 8 fps Ablation Subset

The ablation subset contains exactly:

```text
235 targets
```

Project seed:

```text
42
```

Selection occurs before 8 fps inference and cannot use evaluator outputs.

Exact stratified allocation algorithm:

1. Let `N=469`, `K=235`.
2. For each category `c` with `n_c` targets, compute `q_c = n_c * K / N`.
3. Assign `floor(q_c)` targets to each category.
4. Give remaining slots to categories in descending fractional remainder of `q_c`; break exact ties by stable category-name order.
5. Initialize one `random.Random(42)` instance. Process categories in stable lexicographic category-name order; within each category start from sorted target IDs, shuffle them with that RNG, and take the allocated number.
6. Persist the selected target IDs in ordinary ablation metadata.

Recommended file:

```text
data/metadata/ablation_targets.csv
```

The same subset is used for both models and all four conditions.

---

# 12. Evaluator Cohort

Exactly two evaluators are part of TCE.

## 12.1 Qwen

```text
model_id: Qwen/Qwen3-VL-4B-Instruct
revision: ebb281ec70b05090aa6165b016eac8ec08e71b17
short name: qwen3
```

Planned runtime:

```text
weights/compute: BF16
quantization: none
attention: FlashAttention2
processor: official Qwen3-VL path
per-frame pixel budget: 65,536-131,072 pixels
```

The adapter must retain every canonical selected frame.

## 12.2 InternVL

```text
model_id: OpenGVLab/InternVL3_5-8B
revision: 9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79
short name: internvl35
```

Planned runtime:

```text
weights: BitsAndBytes 8-bit
compute/image dtype: BF16
attention: FlashAttention2
per-frame preprocessing: one 448x448 normalized visual patch unless the pinned official implementation requires an equivalent canonical path
```

The adapter must retain every canonical selected frame.

## 12.3 Model registry

Recommended registry:

```python
EVALUATORS = {
    "qwen3": Qwen3Evaluator,
    "internvl35": InternVL35Evaluator,
}
```

Do not include unrelated evaluator families.

---

# 13. Checkpoint Handling

Model weights are local and excluded from Git and `tce.zip`.

Recommended structure:

```text
models/evaluators/qwen3/
  __init__.py
  model.py
  checkpoint.json
  checkpoint/.gitkeep

models/evaluators/internvl35/
  __init__.py
  model.py
  checkpoint.json
  checkpoint/.gitkeep
```

`checkpoint.json` is ordinary configuration metadata and should include:

```text
model_id
revision
precision
quantization
license if known
```

It must not implement a cryptographic provenance or release-verification subsystem.

Provide model setup through the public CLI:

```bash
tce models download-evaluators
tce models download-generator
```

`download-evaluators` installs exactly the pinned Qwen3 and InternVL3.5 checkpoints. `download-generator` installs only the pinned Mistral distractor generator. Both commands read model IDs, revisions, and checkpoint paths from `configs/tce.yaml`. No standalone Python download script is required.

Downloads must pin the exact revisions above.

---

# 14. Prompt and Parsing Contract

Recommended prompt identifier for the clean repository:

```text
tce_target_mcq_v1
```

Core prompt:

```text
You are evaluating a target event in surveillance footage.

Choose the option that most accurately describes the TARGET event.
The footage before and after the target, if present, is context only.

Target interval: {target_start_in_input:.2f}s to {target_end_in_input:.2f}s

A. {option_a}
B. {option_b}
C. {option_c}

Respond with only A, B, or C.
```

Generation:

```text
do_sample = false
max_new_tokens = 8
```

Parser behavior:

- accept an unambiguous A/B/C answer under a conservative predefined grammar;
- preserve raw model text;
- never repair an arbitrary response semantically;
- mark a runtime-successful but nonconforming response invalid;
- score invalid responses as incorrect;
- do not selectively rerun invalid rows based on correctness.

---

# 15. Trial Construction

Each of the 469 targets produces exactly four main trial rows.

Recommended `trials.csv` columns:

```text
trial_id
target_id
source_id
condition
visible_start_sec
visible_end_sec
target_start_in_input_sec
target_end_in_input_sec
sampling_fps
option_a
option_b
option_c
correct_option
```

The main `sampling_fps` value is 4.

8 fps ablation trials should use the same logical trial identity components plus density, or a separate deterministic ablation trial ID namespace. Do not overwrite main trial rows.

Trial IDs should be deterministic and stable from ordinary scientific fields, but there is no need to build a provenance hash framework around them.

---

# 16. Inference Runner

The inference runner must:

1. load one evaluator at a time;
2. load canonical trial metadata;
3. decode exactly the recorded canonical frames;
4. apply evaluator-specific preprocessing without dropping frames;
5. construct the fixed prompt;
6. run deterministic generation;
7. write raw output immediately after each trial;
8. record runtime status and peak VRAM where practical;
9. allow safe resume of missing model/trial rows;
10. avoid overwriting successful rows unless an explicit `--force` option is used.

Recommended commands:

```bash
tce experiments run --model qwen3
tce experiments run --model internvl35
tce experiments run --model all
```

Recommended scope controls:

```bash
--target-id <id>
--condition ITE|CTX1|CTX2|CTX3
--limit <n>
--sampling-fps 4|8
--ablation-only
--force
```

The runner must reject 8 fps full-dataset execution unless the user explicitly requests it; the planned ablation is limited to the predefined 235 targets.

---

# 17. Results Files

Recommended generated structure:

```text
experiments/results/
  raw_predictions.csv
  scores.csv
  statistics.json
  condition_summary.csv
  pairwise_summary.csv
  ablation_summary.csv
  report.md
```

Raw prediction rows should include at least:

```text
model
trial_id
target_id
condition
sampling_fps
raw_response
parsed_choice
valid_parse
runtime_success
error_type
inference_time_sec
peak_vram_mb
```

Generated result files should be ordinary outputs and should not be committed as immutable “frozen” artifacts by special tooling.

---

# 18. Scoring

Primary metric:

```text
multiple-choice accuracy
```

Scoring rules:

- parsed correct A/B/C = correct;
- parsed wrong A/B/C = incorrect;
- runtime-successful invalid/nonconforming output = incorrect;
- runtime failure remains a runtime failure and must not be silently converted to a prediction;
- do not selectively rerun failures after viewing their expected answers.

The scoring layer should produce condition-level counts and paired target outcomes for downstream statistics.

---

# 19. Main Statistical Analysis

For each evaluator independently:

## 19.1 Omnibus

Run Cochran's Q across:

```text
ITE
CTX1
CTX2
CTX3
```

## 19.2 Planned pairwise comparisons

```text
CTX1_vs_ITE
CTX2_vs_CTX1
CTX3_vs_CTX2
CTX3_vs_ITE
```

Use exact two-sided McNemar tests.

Apply Holm adjustment across these four comparisons within each model.

## 19.3 Bootstrap intervals

Use:

```text
10,000 resamples
95% confidence level
source-video resampling unit
seed 42
percentile bootstrap intervals
```

Implementation must use direct percentile quantiles. Do not label the intervals BCa.

Report effect sizes in percentage points alongside p-values.

## 19.4 Secondary summaries

Category-level results may be generated descriptively but should not drive target inclusion or primary claims.

---

# 20. Frame-Density Ablation Analysis

The ablation compares the same 235 target IDs at:

```text
4 fps
8 fps
```

No main 4 fps inference should be rerun merely for the ablation; filter the existing main results to those targets.

Generate:

1. ITE/CTX1/CTX2/CTX3 accuracy at 4 fps on the subset;
2. the same four accuracies at 8 fps;
3. the four main context contrasts at each density;
4. 8 fps minus 4 fps differences within each condition;
5. percentile bootstrap confidence intervals;
6. optional exact McNemar 4-vs-8 tests by condition with Holm adjustment across the four density tests.

The report must explicitly label this as a **frame-density sensitivity ablation**, not a third primary research question or a search for an optimal frame rate.

---

# 21. 8 fps Feasibility Test

Before running the ablation subset, test the worst expected input size.

Select at least one longest-duration target that yields approximately 80 CTX3 frames at 8 fps.

Test each evaluator separately.

The smoke/feasibility output should report:

```text
model
condition
sampling_fps
selected frame count
input preprocessing success/failure
generation success/failure
parsed response
inference time
peak VRAM
```

Passing rule:

- completes without OOM;
- retains all canonical frames;
- deterministic path works;
- output is written normally.

If 8 fps CTX3 fails because of VRAM, do not silently reduce frames, lower density for only one model, or change the context horizon. Stop and review with the user.

---

# 22. CLI Design

The public CLI has exactly four top-level modules:

```text
data
experiments
designer
models
```

There is no top-level `frames` module. Canonical frame construction is part of data preparation and canonical frame validation is part of data validation.

Recommended high-level CLI:

```text
tce data generate
tce data prepare
tce data validate
tce data summary

tce models download-generator
tce models download-evaluators

tce experiments smoke --model qwen3
tce experiments smoke --model internvl35
tce experiments feasibility --fps 8 --condition CTX3 --model qwen3
tce experiments feasibility --fps 8 --condition CTX3 --model internvl35

tce experiments run --model qwen3
tce experiments run --model internvl35

tce experiments score
tce experiments statistics
tce experiments report

tce designer build
```

`tce data generate` is an isolated reproducibility utility for the pinned Mistral distractor generator. It writes regenerated drafts only to `data/generated/distractors.csv`; it never overwrites the approved `data/metadata/distractors.csv` or `human_review.csv`, and it is never invoked by `tce data prepare`.

`tce data prepare` always constructs both required frame-sampling products without density-selection options: full 4 fps sampling for all 469 targets and 8 fps sampling for exactly the deterministic 235-target ablation subset. `tce data validate` requires and validates both products, including 4 fps ⊂ 8 fps nesting on the ablation subset.

CLI output should be concise, human-readable, and useful when pasted into chat for interactive review.

Every command should return a nonzero exit status on failure.

---

# 23. Repository Layout

Recommended clean structure:

```text
tce/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt                 # or environment.yml plus requirements as needed
├── .gitignore
├── configs/
│   └── tce.yaml
├── cli/
│   ├── __init__.py
│   ├── main.py
│   ├── data.py
│   ├── experiments.py
│   ├── designer.py
│   └── models.py
├── data/
│   ├── dataset/
│   │   └── uca/                     # metadata + local/symlinked dataset structure
│   ├── metadata/
│   │   ├── sources.csv
│   │   ├── targets.csv
│   │   ├── distractors.csv
│   │   ├── human_review.csv
│   │   ├── contexts.csv
│   │   ├── frame_sampling.csv
│   │   ├── trials.csv
│   │   └── ablation_targets.csv
│   ├── processes/
│   │   ├── __init__.py
│   │   ├── sources.py
│   │   ├── targets.py
│   │   ├── contexts.py
│   │   ├── frames.py
│   │   ├── generate.py
│   │   ├── process.py
│   │   ├── trials.py
│   │   └── validate.py
│   └── generated/
│       └── .gitkeep
├── models/
│   ├── __init__.py
│   ├── registry.py
│   ├── downloads.py
│   ├── evaluators/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── qwen3/
│   │   │   ├── __init__.py
│   │   │   ├── model.py
│   │   │   ├── checkpoint.json
│   │   │   └── checkpoint/.gitkeep
│   │   └── internvl35/
│   │       ├── __init__.py
│   │       ├── model.py
│   │       ├── checkpoint.json
│   │       └── checkpoint/.gitkeep
│   └── generators/
│       ├── __init__.py
│       ├── base.py
│       └── mistral/                 # optional utility; not evaluator
│           ├── __init__.py
│           ├── model.py
│           ├── checkpoint.json
│           └── checkpoint/.gitkeep
├── experiments/
│   ├── __init__.py
│   ├── runner.py
│   ├── scoring.py
│   ├── statistics.py
│   ├── tables.py
│   ├── reporting.py
│   └── results/
├── designer/
│   ├── __init__.py
│   ├── designer.py
│   └── diagrams/
├── scripts/
│   └── commit.sh
├── tests/                           # intentionally minimal
│   ├── test_core_data.py
│   ├── test_analysis.py
│   └── test_cli_models_generator.py
└── docs/
    ├── TCE-Research.md
    └── TCE-System.md
```

Avoid adding directories whose only purpose is provenance, freeze management, historical migrations, or release audits.

---

# 24. `configs/tce.yaml` Contract

The final config should be compact and explicit. Recommended structure:

```yaml
project:
  name: TCE
  seed: 42

paths:
  dataset_root: data/dataset/uca
  metadata_root: data/metadata
  results_root: experiments/results
  diagrams_root: designer/diagrams
  generated_root: data/generated

data:
  anomalous_only: true
  one_target_per_source: true

target:
  min_duration_sec: 1.5
  max_duration_sec: 4.0
  required_before_sec: 3.0
  required_after_sec: 3.0

experiment:
  conditions: [ITE, CTX1, CTX2, CTX3]
  context_seconds:
    ITE: 0
    CTX1: 1
    CTX2: 2
    CTX3: 3

frames:
  master_fps: 8
  main_fps: 4
  ablation_fps: 8
  grid_anchor_sec: 0.0
  selection: nearest_native_frame
  persist_images: false
  persist_sampling_metadata: true

ablation:
  enabled: true
  target_count: 235
  stratify_by: category
  seed: 42

models:
  generators:
    mistral:
      model_id: mistralai/Mistral-7B-Instruct-v0.3
      revision: c170c708c41dac9275d15a8fff4eca08d52bab71
      checkpoint_path: models/generators/mistral/checkpoint
      precision: float16
      quantization: bnb_4bit
      deterministic: true
      prompt_version: mistral_relaxed_distractors_v2
      max_new_tokens: 256
      max_attempts: 3
  evaluators:
    qwen3:
      model_id: Qwen/Qwen3-VL-4B-Instruct
      revision: ebb281ec70b05090aa6165b016eac8ec08e71b17
      precision: bfloat16
      quantization: none
      attn_implementation: flash_attention_2
    internvl35:
      model_id: OpenGVLab/InternVL3_5-8B
      revision: 9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79
      precision: bfloat16
      quantization: bnb_8bit
      attn_implementation: flash_attention_2

inference:
  deterministic: true
  do_sample: false
  max_new_tokens: 8
  prompt_id: tce_target_mcq_v1

statistics:
  primary_metric: accuracy
  cochran_q: true
  comparisons:
    - CTX1_vs_ITE
    - CTX2_vs_CTX1
    - CTX3_vs_CTX2
    - CTX3_vs_ITE
  mcnemar: exact_two_sided
  p_adjustment: holm
  bootstrap:
    enabled: true
    resamples: 10000
    confidence_level: 0.95
    method: percentile
    resampling_unit: source_video
    seed: 42
```

Important terminology note: `context_seconds: ITE: 0` is a machine configuration value meaning no surrounding context. Reader-facing prose should call the condition **ITE — Isolated Target Event**, not “0-second context.”

---

# 25. Core Module Responsibilities

## `data/processes/contexts.py`

Must:

- construct ITE/CTX1/CTX2/CTX3 continuous source-video intervals;
- validate boundary availability;
- avoid any donor/cross-video context logic;
- write `contexts.csv`.

## `data/processes/frames.py`

Must:

- implement the master 8 fps source-time grid;
- derive 4 fps as even master-grid points;
- map timestamps to native frames deterministically;
- preserve sequence order;
- build 4 fps for all 469 targets and 8 fps for exactly the 235-target ablation subset in the same preparation workflow;
- expose no public per-density frame-build CLI;
- write the complete `frame_sampling.csv` atomically.

## `data/processes/process.py`

`tce data prepare` must rebuild contexts, the deterministic ablation subset, main trials, and both required frame-sampling densities. Source videos must be available because frame construction is a mandatory part of preparation.

`tce data validate` must treat missing or incomplete 4 fps or 8 fps sampling as a validation failure.

## `data/processes/trials.py`

Must:

- create four conditions per target;
- attach fixed A/B/C options;
- use target-relative prompt timestamps;
- create deterministic trial IDs;
- write `trials.csv`.


## `data/processes/generate.py`

Must:

- expose the optional `tce data generate` reproducibility utility;
- use the pinned Mistral generator, original prompt version, and deterministic per-target seeds;
- write only to `data/generated/distractors.csv`;
- support safe resume of already generated target IDs;
- never modify approved `data/metadata/distractors.csv` or `human_review.csv`;
- remain completely outside `tce data prepare`.

## `models/downloads.py`

Must:

- implement `tce models download-generator` from generator config;
- implement `tce models download-evaluators` for exactly Qwen3 and InternVL3.5;
- pin exact revisions from `configs/tce.yaml`;
- place weights only in configured checkpoint directories;
- avoid provenance/freeze/release-verification behavior.

## `models/evaluators/*/model.py`

Must:

- load only the pinned checkpoint;
- accept ordered canonical decoded frames;
- apply fixed evaluator-specific preprocessing;
- retain every canonical frame;
- generate deterministically;
- return raw text and runtime information.

## `experiments/runner.py`

Must:

- orchestrate model/trial execution;
- write incremental results;
- support resume;
- expose small-scope smoke/feasibility options;
- avoid scientific interpretation.

## `experiments/scoring.py`

Must:

- parse A/B/C conservatively;
- mark invalid responses;
- calculate correctness;
- retain runtime failures distinctly.

## `experiments/statistics.py`

Must implement:

- condition accuracy;
- Cochran's Q across four conditions;
- exact two-sided McNemar planned contrasts;
- Holm adjustment;
- deterministic 10,000-resample percentile bootstrap;
- ablation density comparison statistics.

## `experiments/tables.py`

Must generate compact CSV/Markdown tables for main and ablation results.

## `experiments/reporting.py`

Must generate a research-facing Markdown report using the new study terminology only.

## `designer/designer.py`

Must generate deterministic research-facing figures for the active ITE/CTX1/CTX2/CTX3 cumulative same-video design. It must not contain legacy TO/RTC/ITC, donor-context, freeze, or benchmark-version semantics.

---

# 26. `scripts/commit.sh` Contract

`commit.sh` must be **pure Bash**.

Required shebang:

```bash
#!/usr/bin/env bash
```

It may use ordinary shell utilities such as:

```text
find
rm
mkdir
git
zip or git archive if explicitly desired
```

Responsibilities:

1. clean known unwanted residual files/caches/build artifacts;
2. show Git status;
3. stage changes;
4. commit with a supplied/default message;
5. optionally push when requested by its interface.

It must **never call Python**.

It must not:

- run scientific tests;
- inspect model results;
- calculate provenance hashes;
- verify checkpoints;
- invoke freeze/release-audit logic;
- regenerate reports;
- invoke TCE Python modules as a gate to committing.

Repository validation and scientific execution are separate explicit commands controlled by the user.

---

# 27. README Requirements

`README.md` is the primary reproducibility guide for future researchers/reviewers.

It must explain, from a clean checkout:

1. study purpose and ITE/CTX1/CTX2/CTX3 definitions;
2. supported dataset and expected local directory structure;
3. how to link/place UCA/UCF-Crime data;
4. Python/environment setup;
5. how to obtain the pinned evaluator checkpoints and optional Mistral generator through `tce models`;
6. how approved target/distractor metadata are used and how optional `tce data generate` output is isolated;
7. how to regenerate contexts, frame sampling, trials;
8. the 4 fps global-grid rule;
9. the 235-target 8 fps ablation rule;
10. how to validate data construction;
11. how to run one-target smoke tests;
12. how to run CTX3 8 fps feasibility tests;
13. how to run the two evaluators;
14. how to resume interrupted inference;
15. how scoring and invalid responses work;
16. how to run statistics/tables/reports;
17. expected output files;
18. hardware considerations;
19. the fact that model weights and source videos are not included in Git/ZIP;
20. responsible-use limitations.

The README should be sufficient for a technically competent reviewer to reproduce the study without a separate provenance/freeze framework.

---

# 28. Testing Strategy

Testing should include unit tests for deterministic logic and interactive local tests for heavy model paths.

## 28.1 Automated lightweight tests

Keep the unit suite deliberately small. A few focused tests should cover only the highest-value contracts:

```text
active study metadata invariants: 469 targets, four cumulative conditions, 235-target ablation, balanced/invariant options
global-grid sampling: cumulative condition nesting and 4 fps subset of 8 fps
paired-analysis behavior: conservative parser, exact McNemar/Holm, deterministic percentile bootstrap
CLI/model utility contract: only the intended top-level modules, model download commands, and generator-output isolation
```

Do not duplicate interactive GPU model tests or create a broad test matrix for every helper function.

## 28.2 Interactive local model tests

Heavy evaluator tests are interactive because the target GPU and local checkpoints are on the user's Ubuntu machine.

The assistant should provide commands; the user runs them and returns output.

Required progression:

### Stage A — Qwen single-target main smoke

Use one representative target under ITE and CTX3 at 4 fps.

### Stage B — InternVL single-target main smoke

Same principle.

### Stage C — frame-integrity spot check

Verify canonical frame identities/nesting across all four conditions.

### Stage D — worst-case 8 fps Qwen CTX3

Use a long target producing near the maximum frame count.

### Stage E — worst-case 8 fps InternVL CTX3

Same target if appropriate.

### Stage F — small paired multi-target benchmark

Use a small deterministic sample across all four conditions and both models only after A-E pass.

### Stage G — full main run

Only after the repository/data/model path is stable.

### Stage H — 8 fps ablation

Only after the 8 fps CTX3 feasibility checks pass.

Do not add unnecessary stress tests after the relevant risk has already been resolved.

---

# 29. Main Frame-Count and Memory Risk

At 4 fps, CTX3 should contain approximately:

```text
30-40 frames
```

This is the intended main-study workload.

At 8 fps, CTX3 should contain approximately:

```text
60-80 frames
```

This higher-density input is a known engineering risk, particularly for the larger InternVL evaluator on a ~15.56 GiB GPU.

Therefore:

- do not assume 8 fps ablation feasibility;
- test it explicitly;
- record peak VRAM during feasibility testing;
- do not redesign the 4 fps main experiment merely to make the ablation fit;
- do not use 16 fps or 32 fps as planned ablation levels.

---

# 30. Failure and Resume Policy

A model-run failure must produce a structured row containing error type/message and trial identity when possible.

The runner may resume missing/failed rows, but reruns should be based on engineering failure state, not on whether the model answered correctly.

If code changes could alter preprocessing or scientific inputs, do not silently mix old and new predictions. The interactive session should decide whether affected result files need to be cleared and rerun.

No separate freeze or manifest system is required; careful explicit run management and README instructions are sufficient.

---

# 31. Packaging Rules for `tce.zip`

The final downloadable archive should contain the complete runnable repository source and small required metadata.

Include:

```text
source code
configs
docs
README
unit tests
small metadata required for the study, where licensing/allocation permits
checkpoint metadata files
empty checkpoint directories/.gitkeep
```

Exclude:

```text
.git/
model checkpoint weights
UCF-Crime video files
large caches
__pycache__/
.pytest_cache/
Hugging Face caches
conda environments
full generated predictions/results unless explicitly requested
temporary logs
local secrets/tokens
```

Before providing `tce.zip`, perform lightweight static/archive checks in the ChatGPT environment where possible. GPU model execution remains the user's interactive local responsibility.

---

# 32. Development Priorities for a New Session

When this document is uploaded into a fresh session and the user asks to build the repository, proceed in this order unless the user gives a more specific starting point:

1. Read this entire `TCE-System.md`.
2. If provided, read `TCE-Research.md` and any current repository/archive/inventory files.
3. Build or revise the clean repository to implement the specification.
4. Remove residual legacy design/code from the active repository.
5. Produce a downloadable `tce.zip`.
6. Begin interactive local testing one task at a time.
7. Review each CLI output before issuing the next test/fix.
8. Update the ZIP when fixes are required.
9. Keep scientific and engineering decisions aligned with this specification.

Do not ask the user to repeat information already contained in this document.

---

# 33. Minimum Acceptance Criteria for the Repository

The repository is ready for full local evaluation only when all of the following hold:

- exactly two evaluator families are registered;
- `tce models download-evaluators` installs exactly those two pinned evaluators from config;
- `tce models download-generator` installs only the pinned Mistral utility from config;
- optional `tce data generate` writes outside authoritative metadata and is not part of `tce data prepare`;
- exactly four main conditions are constructed;
- all 469 targets support all four conditions;
- 4 fps samples use the global grid and are model-independent;
- 4 fps is an exact subset of 8 fps for corresponding trials;
- ITE target frames are preserved in larger contexts at the same density;
- the 235-target ablation subset is deterministic and category-stratified;
- options/order are invariant across conditions, densities, and models;
- deterministic inference configuration is enforced;
- raw responses and invalid outputs are retained;
- scoring and main statistics implement the specified paired analysis;
- bootstrap intervals are percentile, not BCa;
- README documents complete reproduction steps;
- `commit.sh` is pure Bash and calls no Python;
- no freeze/provenance/release-audit subsystem exists;
- no historical scientific outputs are bundled into the active study;
- Qwen main 4 fps smoke tests pass locally;
- InternVL main 4 fps smoke tests pass locally;
- worst-case CTX3 4 fps workload is feasible on both models;
- 8 fps CTX3 feasibility is explicitly established before the ablation is launched.

---

# 34. Final System Position

The TCE repository should implement one clean scientific idea:

> **Evaluate the same human-grounded surveillance event as continuous same-video temporal context expands from isolation to 1, 2, and 3 seconds on both sides, using one deterministic 4 fps sampling rule across the entire visible interval.**

The higher-density study is deliberately secondary:

> **On a predefined stratified half-sample, repeat the same four-condition evaluation at 8 fps using an exact superset of the 4 fps frames to test sampling-density robustness.**

The engineering principle is equally important:

> **Develop and test interactively on the user's Ubuntu machine, one targeted task at a time, with the user returning CLI output for review before the next step.**

The final implementation handoff is a clean downloadable `tce.zip` plus a complete `README.md` explaining how to install, prepare data, run the evaluators, reproduce the main study, run the ablation, and regenerate the analyses.
