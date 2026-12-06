# TCE — Temporal Context Evaluation

TCE is a controlled, human-grounded evaluation of how **continuous same-video temporal context** affects vision-language model interpretation of a fixed surveillance target event. The scientific specification is in `docs/TCE-Research.md`; implementation details are in `docs/TCE-System.md`.

## Study contract

For a target interval `[t_s, t_e)` the four fully paired main conditions are:

```text
ITE  = [t_s,     t_e)
CTX1 = [t_s - 1, t_e + 1)
CTX2 = [t_s - 2, t_e + 2)
CTX3 = [t_s - 3, t_e + 3)
```

All context is continuous and comes from the same source video. The target, three answer options, A/B/C order, prompt, evaluator checkpoint, decoding settings, and frame-selection rule are held fixed within paired comparisons. The main study samples at **4 fps**. A secondary frame-density sensitivity ablation repeats the same four conditions at **8 fps** on a deterministic category-stratified subset of **235** targets.

The active evaluator cohort is exactly:

- `qwen3` — `Qwen/Qwen3-VL-4B-Instruct` at revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`, BF16, no weight quantization, FlashAttention2.
- `internvl35` — `OpenGVLab/InternVL3_5-8B` at revision `9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79`, BitsAndBytes 8-bit weights with BF16 compute, one 448×448 normalized visual patch per canonical frame.

No training or fine-tuning is performed.

## Included study metadata

The repository contains the prepared small metadata needed to reproduce the active study:

```text
944 eligible anomalous/crime source videos
469 human-approved targets (one per retained source video)
469 human-reviewed three-option answer sets
1,876 main 4 fps logical trials (469 × 4 conditions)
235 deterministic 8 fps ablation target IDs
```

The approved target and answer-set files are study inputs. `tce data prepare` does **not** regenerate human judgments; it deterministically rebuilds their dependent contexts, ablation selection, main trial table, the complete 4 fps main frame table, and the complete 8 fps ablation frame table. Source videos must therefore be linked before preparation is run.

## Source videos

Large UCF-Crime videos are not included. Place or symlink the existing `Videos` directory at:

```text
data/dataset/uca/UCF_Crimes/UCF_Crimes/Videos
```

For example:

```bash
ln -s /path/to/UCF_Crimes/UCF_Crimes/Videos \
  data/dataset/uca/UCF_Crimes/UCF_Crimes/Videos
```

The packaged UCA/UCF-Crime annotation and split files remain under `data/dataset/uca/`.

## Environment

The target machine used for development is Ubuntu with an NVIDIA GeForce RTX 4080 SUPER (~15.56 GiB VRAM), Python 3.10.19, and CUDA-capable PyTorch. The known compatible core versions are pinned in `requirements.txt`.

A practical setup is:

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install --no-build-isolation -r requirements.txt
python -m pip install -e . --no-deps
python -m pip check
```

`nvidia-smi` may report a newer driver-supported CUDA version than the CUDA version used to build PyTorch; those values do not need to match.

## Model setup

Model weights are not included in the repository. The CLI downloads the exact revision-pinned checkpoints defined in `configs/tce.yaml` and installs them into their configured local checkpoint directories.

Download/setup the optional Mistral distractor generator with:

```bash
tce models download-generator
```

Download/setup both active evaluator checkpoints with:

```bash
tce models download-evaluators
```

The evaluator command always installs exactly `qwen3` and `internvl35`; the generator command installs only the pinned Mistral utility. Small `checkpoint.json` files beside the checkpoint directories document the expected model/revision/precision/quantization metadata.

## Optional distractor regeneration

The authoritative experiment uses the 469 human-reviewed answer sets already stored in `data/metadata/distractors.csv` and `data/metadata/human_review.csv`. They are **not** regenerated during normal preparation.

For methodological reproduction only, the original Mistral drafting procedure can be rerun separately:

```bash
tce data generate
```

This command uses the pinned `mistralai/Mistral-7B-Instruct-v0.3` revision, the original `mistral_relaxed_distractors_v2` prompt, deterministic per-target seeds derived from project seed 42, greedy decoding, and the configured 4-bit policy. It writes only to:

```text
data/generated/distractors.csv
```

It never overwrites the approved study answer sets. Existing generated rows are resumable by target ID; `--limit N` is available for a small reproduction smoke run, and `--force` starts a fresh generated-output file. Exact text identity across different hardware/software stacks is not treated as a scientific requirement; the preserved human-reviewed final answer sets remain authoritative.

## Deterministic data preparation

After the source-video directory is linked, one command rebuilds **all** machine-generated study inputs required before inference:

```bash
tce data prepare
tce data summary
tce data validate
```

`tce data prepare` always rebuilds, without density-selection flags:

- 1,876 continuous ITE/CTX1/CTX2/CTX3 context rows;
- the deterministic 235-target category-stratified ablation subset;
- 1,876 main 4 fps logical trials;
- canonical 4 fps frames for all 469 targets under all four conditions;
- canonical 8 fps frames for exactly the same 235 ablation targets under all four conditions.

`tce data validate` requires that **both** frame densities are complete and validates the within-density context nesting, ITE target-frame preservation, and the exact 4 fps ⊂ 8 fps relationship on every ablation target/condition. There is no separate top-level frame-preparation command.

Expected metadata counts are 469 targets, 1,876 contexts, 1,876 main trials, and 235 ablation targets. The correct answer positions remain balanced `A=157`, `B=156`, `C=156`.

## Canonical frame sampling

TCE anchors an **8 fps master grid to source-video time zero**:

```text
g_k = k / 8 seconds
```

For a visible half-open interval `[a,b)`, all master-grid points satisfying `a <= g_k < b` are eligible. Main 4 fps frames are exactly the even master-grid indices. Thus the 4 fps grid is an exact subset of the 8 fps grid before native-frame mapping.

Each grid timestamp is mapped to the nearest native frame index using the probed source-video FPS; exact half-frame ties choose the later native index. Duplicate native mappings, if any, are deduplicated without interpolation and recorded in `duplicate_grid_indices`. Frame identities are model-independent and stored in `data/metadata/frame_sampling.csv`.

Both required frame densities are built automatically by `tce data prepare` after the videos are linked. `tce data validate` then requires the full 4 fps main table and the full 8 fps ablation table; a partial density build is not an accepted prepared state.

Approximate main frame counts are ITE 6–16, CTX1 14–24, CTX2 22–32, and CTX3 30–40, with small global-grid boundary effects possible. The corresponding 8 fps ablation counts are approximately 12–32, 28–48, 44–64, and 60–80.

## One-target model smoke tests

After `tce data prepare`, `tce data validate`, and checkpoint setup are complete, test one representative target under ITE and CTX3:

```bash
tce experiments smoke --model qwen3
tce experiments smoke --model internvl35
```

Raw responses are persisted immediately in `experiments/results/raw_predictions.csv`. Runtime-successful but nonconforming outputs are retained as invalid and later scored incorrect. Runtime failures are retained as failures rather than converted to predictions.

## Main 4 fps experiment

Run one evaluator at a time:

```bash
tce experiments run --model qwen3
tce experiments run --model internvl35
```

or both sequentially:

```bash
tce experiments run --model all
```

Useful narrow scopes include:

```bash
tce experiments run --model qwen3 --target-id <target_id>
tce experiments run --model qwen3 --condition CTX3 --limit 5
```

`--limit N` selects the first N target IDs after other filters. Successful model/trial rows are skipped on rerun, so interrupted inference resumes naturally. `--force` explicitly recomputes already-successful selected rows. Do not use correctness to decide what to rerun. If preprocessing or other scientific-input code changes, do not silently mix old and new predictions; clear/re-run the affected rows deliberately before analysis.

## Worst-case main CTX3 feasibility

Before a full main run, explicitly test the largest 4 fps CTX3 workload for each evaluator:

```bash
tce experiments feasibility --fps 4 --condition CTX3 --model qwen3
tce experiments feasibility --fps 4 --condition CTX3 --model internvl35
```

These checks use all 469 main targets when selecting the largest canonical CTX3 input.

## 8 fps frame-density sensitivity ablation

The 8 fps study is restricted to the predefined **235-target** stratified subset selected before inference with seed 42. Its canonical frame table is always built together with the main 4 fps table by `tce data prepare` and is always checked by `tce data validate`; there is no optional frame-build step.

The expected CTX3 range is roughly 60–80 frames. Before any full 8 fps inference run, test the largest canonical CTX3 input separately for each evaluator:

```bash
tce experiments feasibility --fps 8 --condition CTX3 --model qwen3
tce experiments feasibility --fps 8 --condition CTX3 --model internvl35
```

The feasibility row reports the selected canonical frame count in CLI output and persists inference time and peak VRAM. If either model cannot process all canonical frames, do not silently drop frames, reduce only one model's density, or change the 4 fps main study.

After both feasibility checks pass:

```bash
tce experiments run --model qwen3 --sampling-fps 8 --ablation-only
tce experiments run --model internvl35 --sampling-fps 8 --ablation-only
```

The runner rejects unqualified 8 fps full-dataset execution.

## Scoring and statistics

Generate the ordinary results files with:

```bash
tce experiments score
tce experiments statistics
tce experiments report
```

The main analysis is paired by target and performed separately for each evaluator:

- multiple-choice accuracy for ITE, CTX1, CTX2, CTX3;
- Cochran's Q across all four conditions;
- exact two-sided McNemar tests for `CTX1−ITE`, `CTX2−CTX1`, `CTX3−CTX2`, and `CTX3−ITE`;
- Holm adjustment across those four planned tests within each evaluator;
- deterministic 10,000-resample source-video/target-level **percentile** bootstrap 95% confidence intervals with seed 42.

The 8 fps analysis uses the same 235 targets at both densities and reports the temporal pattern at 4/8 fps plus condition-wise `8 fps − 4 fps` differences. It is a robustness analysis, not a third primary research question and not a search for an optimal frame rate.

Generated files are:

```text
experiments/results/
  raw_predictions.csv
  scores.csv
  statistics.json
  condition_summary.csv
  pairwise_summary.csv
  ablation_summary.csv
  main_results.md
  ablation_results.md
  report.md
```

Generated full-run results are intentionally excluded from the repository archive.

## Designer

The top-level CLI modules are `data`, `experiments`, `designer`, and `models`. Generate the current cumulative ITE/CTX1/CTX2/CTX3 methodology figure with:

```bash
tce designer build
```

The deterministic PDF is written to `designer/diagrams/tce-method.pdf` by default. The figure reflects the active 4 fps main study and 8 fps 235-target robustness ablation; it contains no legacy TO/RTC/ITC or donor-context semantics.

## Testing strategy

The unit suite is intentionally minimal. It checks only the core scientific/data invariants, paired-analysis determinism, the small CLI surface, and isolation of optional distractor generation from authoritative metadata:

```bash
pytest
```

Heavy model paths are intentionally tested interactively on the target GPU rather than duplicated in unit tests. The recommended progression is Qwen main smoke → InternVL main smoke → frame-integrity review → worst-case 8 fps Qwen CTX3 → worst-case 8 fps InternVL CTX3 → small paired multi-target run → full main experiment → 8 fps ablation.

## Responsible-use boundary

TCE evaluates controlled descriptions of observable events in research surveillance footage. It does **not** identify individuals, infer protected attributes, determine intent or motive, establish guilt or legal culpability, demonstrate courtroom reliability, or justify replacing human investigators. Model outputs should be treated only as research evidence about a controlled benchmark and, in any applied setting, as human-supervised decision support.

## Repository policy

This repository intentionally contains no cross-video donor-context construction, old condition aliases, scientific-freeze commands, provenance/hash gates, release-audit scripts, benchmark IDs treated as scientific artifacts, historical model predictions, or historical scientific result tables. Reproducibility is provided by the public code, complete README, deterministic configuration, approved study metadata, and ordinary generated experiment files.
