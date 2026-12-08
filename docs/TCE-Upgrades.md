# TCE Upgrades — Group A Implementation Guide

**Purpose:** Authoritative implementation handoff for the next TCE repository session.

**Deadline context:** AAIML submission deadline is 10 December 2026 (time unspecified; conference is in Japan). The implementation session should prioritize correctness, isolation from the frozen main experiment, reproducibility, and a fast local-GPU execution path.

## 1. What to upload in the Group A implementation session

Upload together:

1. this `TCE-Upgrades.md` file; and
2. the **latest `tce.zip` repository**.

The repository uploaded in that new session is authoritative. Inspect its actual structure before editing; do not assume it is byte-identical to an earlier copy.

## 2. Required outcome of the implementation session

The assistant must implement **all Group A code in one coherent pass**, run the non-GPU/static/unit checks that are possible in its environment, and return an upgraded `tce.zip` for local execution.

The assistant must **not** try to run the full Qwen3-VL or InternVL3.5 control experiments in a CPU-only environment. Instead, after producing the upgraded repository, it must give concise commands for:

- local CUDA smoke tests in the user's `tce_env` conda environment;
- full frame-matched-control execution;
- full text-only-control execution;
- final diagnostics generation.

If a GPU smoke test is necessary before the full runs, provide it explicitly.

## 3. Non-negotiable frozen-study rule

The completed main TCE study is frozen and must remain scientifically and numerically unchanged.

The frozen primary conditions remain exactly:

- `ITE`
- `CTX1`
- `CTX2`
- `CTX3`

Do **not** add the new controls to the main `CONDITIONS` list or redefine the main experiment.

Do **not** regenerate or overwrite the existing main metadata or results as part of the control implementation.

At minimum, treat these as read-only inputs for Group A:

- `data/metadata/targets.csv`
- `data/metadata/trials.csv`
- `data/metadata/frame_sampling.csv`
- `data/metadata/contexts.csv`
- `data/metadata/distractors.csv`
- `experiments/results/raw_predictions.csv`
- `experiments/results/scores.csv`
- `experiments/results/statistics.json`
- `experiments/results/condition_summary.csv`
- `experiments/results/pairwise_summary.csv`

The existing main runner/statistics/evidence behavior must continue to work unchanged.

Before editing, record hashes or otherwise snapshot the frozen files. After implementation, verify that the frozen inputs/results were not modified.

## 4. Current repository architecture to preserve

The latest repository used when this guide was written contains:

- `cli/experiments.py` — existing main experiment CLI
- `experiments/runner.py` — frozen fixed-4-fps main inference runner
- `experiments/scoring.py`
- `experiments/statistics.py`
- `experiments/evidence.py`
- `experiments/reporting.py`
- `models/evaluators/base.py`
- `models/evaluators/qwen3/model.py`
- `models/evaluators/internvl35/model.py`
- `data/processes/frames.py`
- `data/processes/trials.py`
- `configs/tce.yaml`

The implementation should be additive and isolated. Prefer a new package such as:

```text
experiments/
  controls/
    __init__.py
    common.py
    frame_matched.py
    text_only.py
    diagnostics.py
```

and a small CLI-registration module such as:

```text
cli/experiment_controls.py
```

with only the minimal additive registration hook in `cli/experiments.py` needed to expose the new commands.

Do not restructure the existing project under deadline pressure.

## 5. Final CLI contract

Implement these user-facing commands exactly.

### 5.1 Frame-matched control

```bash
tce experiments frame-matched-controls prepare
tce experiments frame-matched-controls validate
tce experiments frame-matched-controls run
```

`run` with no model option must run **both evaluators sequentially**.

Also support a model override for smoke tests, recovery, or reruns:

```bash
tce experiments frame-matched-controls run --model qwen3
tce experiments frame-matched-controls run --model internvl35
```

It is acceptable and useful to support control-only operational flags such as `--limit`, `--target-id`, and `--force`, provided the default command remains the full two-model run.

### 5.2 Text-only control

```bash
tce experiments text-only-controls validate
tce experiments text-only-controls run
tce experiments text-only-controls analyze
```

`run` with no model option must run both evaluators sequentially. A `--model qwen3|internvl35` override may be supported for smoke/recovery runs. `--limit`, `--target-id`, and `--force` may also be supported if helpful.

### 5.3 Cross-study diagnostics

```bash
tce experiments diagnostics
```

This command reads the **frozen main experiment plus both controls**. It is read-only with respect to the frozen study and generates the manuscript-facing diagnostic outputs described below.

## 6. Frame-matched ITE control — required scientific specification

This control is now a **priority experiment**, not optional.

### 6.1 Goal

Separate the effect of **more frames** from the effect of **adjacent temporal context**.

For each retained target, create a target-only sequence whose frame count exactly equals that target's CTX1 frame count, while using no footage outside the original target interval.

### 6.2 Required target/frame rule

For target interval `[ts, te)`:

- use only frames inside `[ts, te)`;
- the frame-matched count must equal that target's existing CTX1 canonical count;
- under the current design this should equal `ITE count + 8`;
- sample the target interval more densely and evenly;
- no pre-target or post-target context may enter the control.

A robust deterministic implementation is to place `N` sample timestamps at the centers of `N` equal bins spanning `[ts, te)` and map each timestamp to the nearest native frame using the project's existing nearest-frame/tie-later convention.

If native-frame duplication occurs, do not silently reduce the requested count. Resolve deterministically within the target interval if possible; otherwise fail validation with a clear error. The current target durations/native FPS should provide ample unique frames.

### 6.3 Preserve the ITE task exactly

For each frame-matched trial, preserve from the existing ITE trial:

- target ID and source ID;
- A/B/C answer strings;
- option order;
- correct option;
- prompt wording;
- stated target interval in the prompt;
- deterministic decoding settings.

Do not create new answer sets and do not modify `trials.csv`.

Internally the control may use a name such as `ITE_FM`, but it must remain outside the frozen main `CONDITIONS` definition.

### 6.4 Qwen timing metadata

The frame-matched sequence is denser than the main fixed-4-fps ITE sequence. For Qwen, do not falsely label the denser sequence as 4 fps if doing so changes the represented temporal duration.

Pass temporal metadata consistent with the actual frame-matched sampling density, e.g. an effective sampling rate derived from the matched count and target duration. Validate that the video processor interprets the denser sequence as covering the target interval rather than an artificially longer clip.

Do **not** add new timing information to InternVL that the main experiment did not provide; the control should preserve the model-specific input semantics apart from the denser target-only visual sequence.

### 6.5 Frame-matched outputs

Write only under a new isolated result root, for example:

```text
experiments/results/controls/frame_matched/
  sampling.csv
  raw_predictions.csv
  scores.csv
  statistics.json
  summary.md
```

Recommended sampling metadata include:

- target/source ID;
- sequence index;
- requested target-local timestamp;
- source timestamp;
- native frame index/timestamp;
- target duration;
- matched CTX1 count;
- effective FPS metadata passed to Qwen.

### 6.6 Required frame-matched statistics

For each evaluator report:

- ITE accuracy (from frozen main results);
- frame-matched ITE accuracy;
- CTX1 accuracy (from frozen main results);
- paired `frame-matched ITE - ITE` difference;
- paired `CTX1 - frame-matched ITE` difference;
- 95% BCa confidence intervals using 10,000 target-level paired resamples and seed 42;
- valid/nonconforming response counts;
- wrong→right and right→wrong transitions for ITE→frame-matched ITE;
- wrong→right and right→wrong transitions for frame-matched ITE→CTX1.

The main four-condition statistics must not be overwritten.

## 7. Text-only control — required experiment

The text-only baseline is a required Group A task.

### 7.1 Goal

Measure how well each evaluator can choose the correct option from the **answer wording alone**, with no visual input. This directly addresses the concern that distractor wording may make some items partially answerable without video.

### 7.2 Required trial construction

Create one text-only trial per retained target and model (469 × 2 evaluations).

Preserve exactly from the ITE trial:

- target ID;
- A/B/C option strings;
- option order;
- correct option.

Provide **no frames, video, image tokens, category label, source metadata, or annotation beyond the three answer choices**.

Use a dedicated control prompt ID internal to the control outputs, not the frozen main prompt ID. A suitable exact prompt is:

```text
Choose the option that is most likely to be the correct target-event description using only the answer choices below. No video is provided.

A. {option_a}
B. {option_b}
C. {option_c}

Respond with only A, B, or C.
```

Do not expose the correct label or any target/category metadata.

The purpose is to test answer-choice-only cues, so the prompt must not include the main video's target-time sentence.

### 7.3 Model implementation isolation

Do not weaken or change the existing `VLMEvaluator.evaluate(frames, prompt, ...)` contract solely for this control unless an additive method can be introduced without altering main behavior.

Preferred approach: implement text-only inference helpers inside the new control package using the already loaded evaluator objects and their model-specific processor/tokenizer interfaces.

Expected model-specific behavior:

- **Qwen3-VL:** text-only chat message, no `video`/`image` content; deterministic generation with the existing generation settings.
- **InternVL3.5:** text-only chat path with no pixel tensor if supported by the loaded model API; validate this with a local CUDA smoke test. If the remote-code API needs a different supported text-only invocation, implement that inside the control module without changing main video inference semantics.

### 7.4 Text-only outputs

Write only under:

```text
experiments/results/controls/text_only/
  raw_predictions.csv
  scores.csv
  statistics.json
  summary.md
```

### 7.5 Required text-only analysis

`tce experiments text-only-controls analyze` must report for each evaluator:

- text-only accuracy and 95% BCa interval;
- valid/nonconforming counts;
- paired `ITE - text-only` difference with 95% BCa interval;
- text-only→ITE wrong→right / right→wrong transitions;
- enough target-level detail to identify which items are text-only correct if later manuscript inspection is needed.

Use the same target-level bootstrap convention (10,000 BCa resamples, seed 42) for comparability.

## 8. `tce experiments diagnostics` — required analysis scope

This command is **not just a control report builder**. It is the cross-experiment diagnostic/verification layer. It must read:

- frozen main scores/raw predictions;
- frame-matched-control outputs;
- text-only-control outputs;

and write its own outputs under something like:

```text
experiments/results/diagnostics/
  transitions.csv
  mcnemar.csv
  nonconforming_transitions.csv
  duration_splits.csv
  table_v_verification.csv
  relative_expansion.csv
  control_comparisons.csv
  timing_input_notes.md
  summary.md
```

### 8.1 Main-study transition diagnostics

For each evaluator compute, at minimum:

- ITE→CTX1 wrong→right, right→wrong, net, total changed;
- CTX1→CTX2 wrong→right, right→wrong, net, total changed;
- CTX2→CTX3 wrong→right, right→wrong, net, total changed.

Preserve target IDs in a target-level output or supplementary columns so individual changes can be inspected.

### 8.2 Exact McNemar checks

Compute two-sided exact McNemar p-values for the paired adjacent-condition comparisons, especially ITE→CTX1.

Do not replace the paper's estimation-first BCa analysis. These values are sensitivity/diagnostic checks and should be reported alongside, not substituted for, the paired effect estimates.

### 8.3 Qwen nonconforming-transition diagnostic

For Qwen ITE→CTX1, count how many wrong→right transitions started from an ITE response that was runtime-successful but nonconforming to A/B/C.

Also report conforming-only accuracies for ITE and CTX1 as a diagnostic, while retaining the main scoring rule that nonconforming outputs count as incorrect.

### 8.4 Table V interval verification

Independently recompute the existing ≤2 s / >2 s duration-stratified CTX1−ITE BCa intervals from frozen scores using the same configured bootstrap method.

Explicitly verify the Qwen >2 s upper endpoint currently reported as `+6.84 pp`.

Do **not** assume it is wrong simply because it is not an integer multiple of `1/390`; BCa quantile interpolation can yield non-lattice endpoints. Output the independently recomputed value and whether it matches the existing evidence file.

### 8.5 Median-duration split

Compute the actual median target duration from `targets.csv` and generate an additional exploratory median-duration split. Do not hard-code 3.0 s unless it is the actual median according to the authoritative metadata.

For each evaluator/stratum report:

- n;
- mean ITE and CTX1 frame counts;
- ITE accuracy;
- CTX1 accuracy;
- paired CTX1−ITE difference with 95% BCa interval.

### 8.6 Relative temporal expansion

Compute from authoritative target durations:

- mean ITE visible duration;
- mean CTX1 visible duration and percentage expansion relative to ITE;
- CTX2 expansion relative to CTX1;
- CTX3 expansion relative to CTX2.

The expected values from the current study are approximately 2.92→4.92 s (+68%), followed by approximately +41% and +29%, but diagnostics must recompute them from the uploaded repo rather than hard-code the final report.

### 8.7 Timing/input semantics audit

Generate a concise factual note describing what timing information each evaluator receives in the **main study and frame-matched control**.

At minimum confirm from code:

- Qwen main study receives video FPS metadata at 4 fps;
- whether Qwen receives any explicit timestamps beyond the prompt's target interval;
- InternVL receives ordered numbered frames and whether FPS/timestamps are exposed to the model;
- how frame-matched Qwen effective FPS is supplied;
- that frame-matched InternVL does not gain timing metadata absent from the main design.

This note should be factual and based on implemented code, because it will inform manuscript wording/limitations.

### 8.8 Cross-control comparisons

Include a compact manuscript-facing table in `summary.md` with, per model:

- text-only accuracy;
- ITE accuracy;
- frame-matched ITE accuracy;
- CTX1 accuracy;
- ITE−text-only;
- frame-matched ITE−ITE;
- CTX1−frame-matched ITE;
- corresponding 95% BCa intervals where applicable.

## 9. Statistical implementation requirements

Use target-level pairing throughout.

Reuse the existing main BCa implementation where safely possible without modifying frozen behavior. If importing existing internal helpers is cleaner than copying the implementation, do so. If a separate control wrapper is needed, verify it against the existing test fixtures.

Required bootstrap configuration:

- 10,000 resamples;
- BCa 95% confidence intervals;
- seed 42;
- target/source-video resampling unit;
- preserve paired vectors within every comparison.

Do not introduce new multiplicity-adjusted tests.

## 10. Incremental/resumable execution

Both new control runners should be incremental and resume-safe, similar to the main runner:

- persist after each completed trial;
- skip successful existing control predictions unless `--force` is used;
- retain failed trials with explicit runtime/error fields;
- never mix control predictions into `experiments/results/raw_predictions.csv`;
- unload one model before loading the next model during the default two-model run.

## 11. Required validation/tests

Add focused tests, preferably in a new file such as `tests/test_controls.py`.

At minimum verify:

### Frame-matched preparation

- exactly 469 targets are prepared;
- each target's matched count equals its CTX1 canonical count;
- each matched sample lies inside `[ts, te)`;
- no context frame is included;
- selected native frames are chronological;
- selected native frames are unique;
- preparation is deterministic;
- target/options/correct answer match ITE;
- frozen metadata/results remain untouched.

### Text-only construction

- exactly 469 control trials;
- no visual input is attached;
- answer options/order/correct option equal ITE;
- target/category/source information is absent from the control prompt;
- deterministic output parser/scoring is reused.

### Statistics/diagnostics

- paired BCa is deterministic;
- small synthetic fixtures reproduce known transition/McNemar values;
- diagnostics do not write to frozen main files;
- existing `pytest` suite still passes.

## 12. Local CUDA smoke-test commands to provide after implementation

The future implementation session must provide exact commands matching the code it actually wrote. The intended shape is:

```bash
# In the user's existing tce_env environment and repo root.

tce experiments frame-matched-controls prepare
tce experiments frame-matched-controls validate

tce experiments frame-matched-controls run --model qwen3 --limit 1
tce experiments frame-matched-controls run --model internvl35 --limit 1

tce experiments text-only-controls validate
tce experiments text-only-controls run --model qwen3 --limit 1
tce experiments text-only-controls run --model internvl35 --limit 1
```

After successful smoke tests, the intended full sequence is:

```bash
tce experiments frame-matched-controls run
tce experiments text-only-controls run
tce experiments text-only-controls analyze
tce experiments diagnostics
```

Do not blindly copy these commands if the implementation uses slightly different supported operational flags; provide the exact final commands after inspecting the implemented CLI help.

## 13. Required deliverables from the Group A implementation session

Return:

1. an upgraded **`tce.zip`** containing the complete additive implementation;
2. a concise list of files added/modified;
3. confirmation that frozen metadata/results were not changed;
4. results of all non-GPU/unit tests run in the assistant environment;
5. the exact local CUDA smoke-test commands;
6. the exact full-run commands;
7. a short explanation of expected output locations.

Do not claim Group A evidence is complete until the user has run the local GPU commands and the resulting repository/output files have been reviewed.

## 14. Group A completion criteria after local execution

Group A is complete only when the executed upgraded repo contains:

- full frame-matched predictions for both models;
- frame-matched scores/statistics/summary;
- full text-only predictions for both models;
- text-only analysis outputs;
- diagnostics outputs covering all items in Section 8;
- no changes to the frozen main predictions/scores/metadata;
- no unresolved runtime failures unless explicitly documented.

The executed upgraded `tce.zip` then becomes the authoritative evidence input for the Group B paper-upgrade session.

## 15. Initial prompt for the Group A implementation session

Use the prompt supplied with this guide when opening the new session. The guide is the implementation specification; the uploaded latest repository is the code/data authority.
