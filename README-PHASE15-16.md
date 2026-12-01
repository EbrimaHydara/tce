# Batch D — Phases 15–16 Full Experiment and Analysis

Batch D implements the frozen full-inference runner and connects it to the Phase-14 analysis/reporting pipeline.

## Phase 15 — full experiment runner

`tce experiments run` now executes the Phase-13 frozen exam.

Frozen v1 workload:

- 469 targets;
- 1,407 TO/RTC/ITC trials per evaluator;
- 3 evaluators (`qwen`, `internvl`, `llava`);
- 4,221 evaluator × trial records for the complete experiment.

The run ID is deterministic for the Phase-13 scientific freeze (`run_5e6f780b492a` for v1). This allows separate per-model invocations to write into and resume the same full experiment.

Operational guarantees:

- the Phase-13 scientific freeze is verified before planning or inference;
- real inference also checks the frozen torch/CUDA/transformers/FlashAttention runtime;
- exact frozen checkpoint revisions are required;
- one evaluator is loaded at a time and unloaded before the next evaluator;
- canonical frame metadata and `tce_exam_v2` prompts are used unchanged;
- each raw trial result is atomically persisted immediately;
- interrupted runs resume by skipping already recorded model × trial pairs;
- an existing runtime failure or invalid parse is a durable recorded attempt and is not silently retried;
- `--force` invalidates only the selected evaluator(s) for the deterministic run ID;
- checkpoint preflight occurs before forced invalidation is persisted;
- runtime failures, model-load failures, and invalid/empty parses remain explicit in `predictions.csv`;
- raw model responses and timing/VRAM/provenance fields are retained.

`success` in the full-experiment schema means runtime success. Parse validity remains separate in `parse_status`; a runtime-successful invalid/empty response is scored zero by Phase 14/16.

## Resume and force semantics

Preview the complete workload without loading a VLM:

```bash
cd ~/tce
tce experiments run --dry-run
```

A normal full run resumes all evaluators:

```bash
tce experiments run
```

A single evaluator can be run/resumed independently while sharing the same run ID:

```bash
tce experiments run --model qwen
tce experiments run --model internvl
tce experiments run --model llava
```

Already recorded rows are never overwritten without explicit invalidation. To rerun one evaluator from scratch:

```bash
tce experiments run --model qwen --force
```

`--force` for one evaluator preserves the other evaluators' rows.

## Phase 16 — automatic and repeatable analysis

After inference completes for the present evaluator set, Phase 15 automatically invokes the Phase-14 scoring/statistics/table/report pipeline. If another evaluator has an interrupted partial run, analysis is deferred until that partial evaluator is resumed to a complete TO/RTC/ITC set.

`tce experiments report --run-id <RUN_ID>` remains inference-free and can regenerate all derived outputs from persisted raw responses at any time.

The experiment summary now also records:

- raw completion against the 4,221-pair full-run gate;
- invalid/empty response rates by model and condition;
- deterministic representative paired review pointers for real-context-helpful, real-context-distracting, irrelevant-context-distracting, and irrelevant-context-helpful outcome changes.

These examples are review pointers only; reporting code does not infer causal interpretation.

## Batch-D implementation gate

The implementation was tested in an isolated copy of the exact Phase-14 repository snapshot using real frozen trial metadata and fake evaluators. No mock rows are included in this patch. The tests verified:

- `tce experiments run --dry-run` plans exactly 4,221 rows for the frozen v1 exam;
- simulated hard interruption leaves every prior trial row durably persisted;
- resume skips persisted rows and runs only missing pairs;
- a completed evaluator rerun without `--force` performs zero inference;
- all three evaluator names share one deterministic run ID;
- selective `--force` replaces only the selected evaluator's records;
- automatic scoring/statistics/tables/reports cover every persisted mock row;
- invalid responses are retained and scored under the frozen rule;
- representative paired-example sections regenerate from persisted scores;
- Phase-13 scientific-freeze verification still passes.

## Local verification after installation

```bash
cd ~/tce

python -m py_compile \
  experiments/runner.py \
  experiments/reporting.py \
  cli/experiments.py

python -m data.processes.freeze --verify

tce experiments run --dry-run
```

The dry-run should report:

```text
run_id              : run_5e6f780b492a
frozen targets      : 469
trials/model        : 1407
models              : qwen, internvl, llava
expected rows       : 4221
existing rows       : 0
planned rows        : 4221
full experiment rows: 4221
```

The scientific configuration, `configs/tce.yaml`, and all Phase-13 frozen metadata remain unchanged by Batch D.
