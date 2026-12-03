# TCE System Specification

## 1. Purpose

TCE is a controlled temporal-context evaluation system for surveillance-event understanding. It evaluates a fixed multiple-choice target event under three conditions while holding the target frames, prompt, answer options, and option order constant.

## 2. Scientific contract

For every target:

- TO: 16 target frames.
- RTC: 8 relevant before + 16 target + 8 relevant after frames.
- ITC: 8 donor-before + 16 target + 8 donor-after frames.
- RTC and ITC have equal 32-frame budgets.
- ITC donor video differs from the target source.
- Prompt version is `tce_exam_v2`.
- Inference is deterministic and responses are parsed conservatively as A/B/C.

The repository contains 469 approved targets and 1,407 frozen model-independent trials.

## 3. Evaluator cohort

### Qwen

`Qwen/Qwen3-VL-4B-Instruct`

- Revision: `ebb281ec70b05090aa6165b016eac8ec08e71b17`
- Precision: BF16
- Attention: FlashAttention2
- Qwen visual patch size: 16
- Fixed per-frame visual budget: 65,536–131,072 pixels
- All 16/32 canonical frames retained.

Adapter: `models/evaluators/qwen/model.py`.

### InternVL

`OpenGVLab/InternVL3_5-8B`

- Revision: `9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79`
- Weight loading: BitsAndBytes 8-bit
- Compute/image tensor dtype: BF16
- Attention: FlashAttention2
- Per-frame preprocessing: one 448×448 ImageNet-normalized visual patch
- All 16/32 canonical frames retained.

Adapter: `models/evaluators/internvl/model.py`.

## 4. Model registry

`models/registry.py` exposes exactly two evaluators:

```python
EVALUATORS = {
    "qwen": QwenEvaluator,
    "internvl": InternVLEvaluator,
}
```

The Mistral generator remains separate because it generated the controlled distractors; it is not an evaluated VLM.

## 5. Checkpoint policy

Weights are local and excluded from Git/ZIP archives. Each evaluator has:

```text
models/evaluators/<name>/
  model.py
  checkpoint.json
  checkpoint/
```

`checkpoint.json` must contain the exact model ID, revision, quantization, precision, and `downloaded=true` before inference. Use `python scripts/download_evaluators.py --model all`.

## 6. Benchmark gate

Before the scientific freeze, run:

```bash
tce experiments benchmark --samples 20
```

The seed-42 deterministic sample resolves to benchmark `bench_fb262b2a92a0`. A complete benchmark has 120 rows (20 targets × 3 conditions × 2 models). Every row must succeed and have a valid parsed response. Peak VRAM and runtime are persisted.

## 7. Scientific freeze

`data/processes/freeze.py` binds:

- all 469 selected targets;
- contexts, distractors, trials and canonical frame metadata;
- configuration hash;
- exact checkpoint revisions and quantization;
- successful 20-target two-model benchmark evidence;
- runtime versions.

Create and verify with:

```bash
python -m data.processes.freeze
python -m data.processes.freeze --verify
```

The manifest is `data/metadata/scientific_freeze_v1.json`. It must not be edited after creation.

## 8. Full experiment

`experiments/runner.py` runs 469 × 3 × 2 = 2,814 model-trial pairs. It loads one evaluator at a time, verifies the freeze and model revision, persists every attempt immediately, and resumes missing pairs without overwriting completed rows unless `--force` is explicitly used.

```bash
tce experiments run
```

or sequentially:

```bash
tce experiments run --model qwen
tce experiments run --model internvl
```

## 9. Analysis

The analysis stack uses the persisted raw responses only:

- `experiments/scoring.py` — correctness and invalid-response handling;
- `experiments/statistics.py` — condition accuracy, Cochran Q, exact McNemar, Holm adjustment, source-video bootstrap intervals, category summaries;
- `experiments/tables.py` — paper-ready CSV tables;
- `experiments/reporting.py` — benchmark, experiment, and error Markdown reports.

Primary contrast: RTC vs ITC. Secondary contrast: RTC vs TO.

## 10. Core paths

```text
configs/tce.yaml
data/metadata/
data/processes/
models/evaluators/base.py
models/evaluators/qwen/
models/evaluators/internvl/
models/registry.py
experiments/benchmark.py
experiments/runner.py
experiments/scoring.py
experiments/statistics.py
experiments/tables.py
experiments/reporting.py
scripts/download_evaluators.py
scripts/release.py
```

## 11. Reproducibility rules

- Never change target membership based on evaluator results.
- Never drop canonical frames to make a model fit.
- Never change prompts or option order by model.
- Never rerun selected failures silently; use `--force` explicitly.
- Never alter a scientific freeze in place.
- Treat checkpoint revision, runtime versions, preprocessing, and quantization as part of the scientific configuration.
