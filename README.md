# TCE — Temporal Context Evaluation

TCE is the implementation for **Human-Grounded Evaluation of Temporal Context for Criminal Justice Event Profiling with Vision-Language Models**. The active study evaluates how progressively expanding continuous same-video context changes vision-language-model performance on a fixed human-grounded event-description task.

The repository is intentionally narrow. It contains one active experimental design, two evaluator models, one optional distractor-generation utility, deterministic metadata construction, paired inference, and paired statistical analysis.

## Study contract

The active study uses:

- 469 human-validated anomalous-event targets from UCF-Crime;
- one retained target per source video;
- four cumulative conditions: `ITE`, `CTX1`, `CTX2`, and `CTX3`;
- fixed canonical sampling at **4 fps** for every target and condition;
- two evaluator families: `Qwen/Qwen3-VL-4B-Instruct` and `OpenGVLab/InternVL3_5-8B`;
- the same source video, target event, A/B/C options, option order, prompt, evaluator checkpoint, and sampling rule across the four paired conditions for a target.

The four visible intervals are:

```text
ITE  = [ts,     te)
CTX1 = [ts - 1, te + 1)
CTX2 = [ts - 2, te + 2)
CTX3 = [ts - 3, te + 3)
```

All intervals are continuous, bidirectional, same-video context. The target judgment itself does not change as context expands.

The main experiment therefore contains:

```text
469 targets × 4 conditions × 2 evaluators = 3,752 model-trial observations
```

## Repository layout

```text
cli/                  command-line interface
data/
  dataset/uca/        packaged UCA/UCF-Crime annotations and split files
  metadata/           authoritative and deterministic study metadata
  processes/          target, context, trial, frame, and validation logic
designer/             deterministic methodology figure
experiments/          inference, scoring, statistics, reporting
models/
  evaluators/         Qwen3-VL and InternVL3.5 adapters
  generators/         optional Mistral distractor generator
scripts/commit.sh     clean → commit → push → archive workflow
tests/                small high-value test suite
configs/tce.yaml      active study configuration
```

## Included study metadata

The repository includes the 469 approved targets and their human-reviewed answer sets. Important files include:

```text
data/metadata/sources.csv
data/metadata/targets.csv
data/metadata/distractors.csv
data/metadata/human_review.csv
data/metadata/contexts.csv
data/metadata/trials.csv
data/metadata/frame_sampling.csv
```

`targets.csv`, `distractors.csv`, and `human_review.csv` are study inputs. `contexts.csv`, `trials.csv`, and `frame_sampling.csv` are deterministic derivatives of the active design.

The approved answer sets contain 431 distractor sets accepted as generated and 38 human-edited sets. Correct-answer positions are balanced `A=157`, `B=156`, `C=156`.

## Source videos

Large UCF-Crime videos are not included in the archive. Place or symlink the existing `Videos` directory at:

```text
data/dataset/uca/UCF_Crimes/UCF_Crimes/Videos
```

For example:

```bash
ln -s /path/to/UCF_Crimes/UCF_Crimes/Videos \
  data/dataset/uca/UCF_Crimes/UCF_Crimes/Videos
```

The packaged annotation and split files remain under `data/dataset/uca/`.

## Environment

The development target is Ubuntu with an NVIDIA RTX 4080 SUPER-class GPU, Python 3.10, and CUDA-capable PyTorch. The known compatible package versions are pinned or constrained in `requirements.txt` and `pyproject.toml`.

A typical setup is:

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install --no-build-isolation -r requirements.txt
python -m pip install -e . --no-deps
python -m pip check
```

## Model setup

Model weights are local assets and are not stored in Git or in `tce.zip`.

Download the two active evaluator checkpoints:

```bash
tce models download-evaluators
```

This installs the revision-pinned Qwen3-VL and InternVL3.5 checkpoints defined in `configs/tce.yaml`.

The optional Mistral generator can be installed separately:

```bash
tce models download-generator
```

The generator is not part of evaluator inference and is never invoked by `tce data prepare`.

## Optional distractor regeneration

The authoritative experiment uses the human-reviewed answer sets already stored in `data/metadata/distractors.csv` and `data/metadata/human_review.csv`.

For methodological reproduction only:

```bash
tce data generate
```

This uses the pinned `mistralai/Mistral-7B-Instruct-v0.3` revision and the preserved `mistral_relaxed_distractors_v2` procedure. Output is written to:

```text
data/generated/distractors.csv
```

It never overwrites the approved study answer sets. Human-reviewed metadata remains authoritative.

## Deterministic data preparation

After the source-video directory is available:

```bash
tce data prepare
tce data summary
tce data validate
```

`tce data prepare` rebuilds:

- 1,876 cumulative context rows;
- 1,876 fixed-option trials;
- canonical 4 fps frame metadata for all 469 targets under all four conditions.

`tce data validate` checks target and answer-set integrity, deterministic context/trial construction, fixed 4 fps sampling, exact grid timestamp/index consistency, cumulative frame nesting, and preservation of target-event frames as context expands.

## Canonical 4 fps frame sampling

A global temporal grid is anchored to source-video time zero:

```text
g_k = k / 4 seconds
```

For a visible half-open interval `[a,b)`, TCE selects all grid points satisfying:

```text
a <= g_k < b
```

Each selected timestamp is mapped to the nearest native video frame. Exact half-frame ties choose the later native index. If multiple grid points ever map to the same native frame, the duplicate mapping is recorded and the native frame appears only once in the model input.

The same canonical frame identities are reused by both evaluator models. Model-specific image preprocessing occurs only after canonical selection.

Approximate frame counts are:

```text
ITE   6–16 frames
CTX1 14–24 frames
CTX2 22–32 frames
CTX3 30–40 frames
```

Small boundary effects are possible because the grid is anchored to source time zero rather than to each target boundary.

## Model smoke tests

After data preparation and evaluator setup:

```bash
tce experiments smoke --model qwen3
tce experiments smoke --model internvl35
```

Each smoke test evaluates one representative target under `ITE` and `CTX3`.

To exercise the largest canonical main-study input for a model:

```bash
tce experiments feasibility --model qwen3
tce experiments feasibility --model internvl35
```

The feasibility command selects the target with the largest canonical `CTX3` frame count at the fixed 4 fps study rate.

## Run the experiment

Run one evaluator:

```bash
tce experiments run --model qwen3
tce experiments run --model internvl35
```

Or both sequentially:

```bash
tce experiments run --model all
```

Useful narrow scopes include:

```bash
tce experiments run --model qwen3 --target-id <target_id>
tce experiments run --model qwen3 --condition CTX3 --limit 5
```

Successful model/trial rows are skipped on rerun, so interrupted inference resumes naturally. Use `--force` only when selected successful rows intentionally need to be recomputed.

Raw predictions are written incrementally to:

```text
experiments/results/raw_predictions.csv
```

Runtime failures remain failures. Parse-invalid model outputs remain persisted and are scored incorrect rather than silently repaired.

## Scoring and statistics

Run:

```bash
tce experiments score
tce experiments statistics
tce experiments report
```

The paired analysis is performed separately for each evaluator using an estimation-first framework and reports:

- accuracy for `ITE`, `CTX1`, `CTX2`, and `CTX3`;
- the four paired accuracy differences `CTX1−ITE`, `CTX2−CTX1`, `CTX3−CTX2`, and `CTX3−ITE`;
- descriptive incorrect→correct (`gain`) and correct→incorrect (`loss`) transition counts for each contrast;
- 10,000-resample 95% bias-corrected and accelerated (BCa) bootstrap confidence intervals with seed 42, resampling at the retained source-video/target level while preserving each target's complete four-condition vector.

The active analysis does not use null-hypothesis significance tests, p-value thresholds, or multiplicity-adjusted significance labels. The reported 95% BCa intervals are unadjusted for multiplicity. Point estimates and paired BCa intervals are the research-facing inferential summaries.

Generated result files include:

```text
experiments/results/raw_predictions.csv
experiments/results/scores.csv
experiments/results/statistics.json
experiments/results/condition_summary.csv
experiments/results/pairwise_summary.csv
experiments/results/main_results.md
experiments/results/report.md
```

### V1 reproducibility evidence

Generate the manuscript-revision evidence package directly from the finalized V1 scores and metadata:

```bash
tce experiments evidence
```

This command does **not** invoke either evaluator. It produces:

```text
experiments/results/evidence/duration_stratified.csv
experiments/results/evidence/discordant_pairs.csv
experiments/results/evidence/nonconforming_summary.csv
experiments/results/evidence/increment_contrasts.csv
experiments/results/evidence/qualitative_candidates.csv
experiments/results/evidence/evidence_report.md
experiments/results/figures/fig_accuracy.pdf
experiments/results/figures/fig_accuracy.png
```

The duration analysis uses the exploratory `<=2.0 s` versus `>2.0 s` split requested for manuscript robustness checks. Figure 2 is generated from `condition_summary.csv` at **3.45 inches wide**, safely within the 3.5-inch IEEE single-column limit, with a vector PDF and 300-dpi PNG.

Finalized full-run result artifacts are versionable scientific outputs and are intended to be tracked so the repository state preserves the exact analysis associated with the study.

## Designer

Generate the methodology figure with:

```bash
tce designer build
```

The PDF is written to `designer/diagrams/tce-method.pdf`. It depicts the cumulative ITE/CTX1/CTX2/CTX3 design and the fixed 4 fps sampling contract.

## Repository commit and archive workflow

From anywhere inside the Git-backed repository, run:

```bash
./scripts/commit.sh
```

The script has no workflow flags. It automatically:

1. removes common local cache, bytecode, temporary, editor-swap, coverage, and build-residue files while pruning the large video/checkpoint directories;
2. stages all repository changes;
3. creates a commit with the standard TCE implementation message when changes exist;
4. pushes the current branch to its configured Git remote;
5. writes a clean Git-tracked archive to `~/tce.zip`.

The archive is generated from `HEAD`, so ignored videos, model checkpoints, caches, and other local-only assets are not included. Tracked scientific outputs under `experiments/results/`, generated figures, and other versioned research artifacts are included.

## Tests

Run the small automated suite with:

```bash
pytest
```

The tests focus on active study invariants, fixed 4 fps grid construction, cumulative context nesting, statistics, conservative answer parsing, CLI surface, and isolation of the optional Mistral generator.

## Responsible-use boundary

TCE is a controlled research benchmark for event-description evaluation. It does not establish identity, intent, guilt, legal culpability, courtroom reliability, or suitability for autonomous investigative or enforcement use.
