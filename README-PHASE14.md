# Phase 14 — Batch C Analysis Pipeline

Batch C implements the downstream analysis layer before full evaluator inference.

## Implemented

- `experiments/scoring.py`
  - joins persisted predictions to frozen trials;
  - reparses the exact raw response with the evaluator's conservative A/B/C parser;
  - verifies recorded parser state, trial identity, prompt version, frozen evaluator identity, and exact model revision;
  - scores invalid/empty/runtime-failure responses as zero;
  - records whether a valid response selected the original, distractor 1, or distractor 2.
- `experiments/statistics.py`
  - condition accuracy and invalid counts;
  - strict paired TO/RTC/ITC matching by target;
  - Cochran Q over the three paired binary outcomes;
  - exact two-sided McNemar pairwise tests;
  - Holm adjustment across configured pairwise comparisons within each model;
  - deterministic source-video bootstrap confidence intervals using the frozen project seed and configured 10,000 resamples;
  - optional category-level summaries.
- `experiments/tables.py`
  - `table_dataset_models.csv`;
  - `table_main_results.csv`;
  - `table_significance.csv`.
- `experiments/reporting.py`
  - frozen benchmark report;
  - experiment summary;
  - runtime/parse/error summary;
  - report regeneration without evaluator inference.
- `tce experiments report --run-id <RUN_ID>` is now operational.

## Phase-13 protection

Batch C does not change `configs/tce.yaml` or any scientific metadata frozen by Phase 13. Report execution verifies the Phase-13 scientific freeze before deriving outputs.

## Mock gate completed during implementation

The implementation was validated in an isolated copy of the exact Phase-13 repository snapshot using 108 mock prediction rows (12 paired targets × 3 conditions × 3 evaluators), including a deliberate invalid response. The gate verified:

- expected condition accuracies and invalid-response-as-zero behavior;
- complete paired target matching;
- Cochran Q;
- exact McNemar tests;
- Holm-adjusted p-values;
- deterministic 10,000-resample source-video bootstrap output across reruns;
- category summaries;
- all three paper-table CSVs;
- benchmark, experiment-summary, and error-summary Markdown reports;
- rejection of a prediction row with an incorrect frozen model revision;
- unchanged Phase-13 scientific-freeze verification.

No mock prediction or mock derived-result rows are included in the patch; the repository's result placeholders remain clean for Phase 15.

## Local verification after installation

```bash
cd ~/tce

python -m py_compile \
  experiments/scoring.py \
  experiments/statistics.py \
  experiments/tables.py \
  experiments/reporting.py \
  cli/experiments.py

python -m data.processes.freeze --verify

tce experiments report --help
```

Before Phase 15 there are intentionally no real experiment rows in `experiments/results/raw/predictions.csv`, so running `tce experiments report` against the clean repository will correctly report that no experiment run exists yet. Phase 15 will persist real predictions and then invoke/reuse this analysis pipeline.
