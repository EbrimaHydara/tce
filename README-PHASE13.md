# TCE Phase 13 — Scientific Configuration Freeze

Phase 13 freezes the benchmark-supported TCE v1 scientific configuration before scoring/reporting implementation and full evaluator inference.

## Decision

The final retained dataset is the existing set of **469** human-approved targets. No target/context/trial/frame rebuild is required because the Phase-12 benchmark demonstrated that the complete current configuration is feasible on the target RTX 4080 SUPER environment.

Phase-12 evidence:

- benchmark ID: `bench_fb262b2a92a0`;
- 20 target IDs;
- 3 conditions per target;
- 3 evaluator models;
- 180 raw benchmark rows;
- 180 successful rows;
- 180 valid parses;
- 0 runtime, OOM, context-window, or parse failures;
- peak benchmark VRAM: Qwen 7400.793457 MB, InternVL 11386.769043 MB, LLaVA-32K 5516.537109 MB.

## Frozen v1 design

- final targets: 469;
- model-independent trials: 1,407 (469 each TO/RTC/ITC);
- full three-model evaluator workload: 4,221 trials;
- target duration: 1.5–4.0 seconds;
- RTC: real ±3-second context from the same source;
- ITC: seeded cyclic-shift donor context from another source;
- frames: 16 target frames; RTC/ITC additionally use 8 before + 8 after;
- project seed: 42;
- Qwen: AWQ, fixed 50176–100352 pixels/frame, FlashAttention2;
- InternVL: unquantized, 448-pixel frame processing, FlashAttention2;
- LLaVA: LLaVA-NeXT-Video-7B-32K, bitsandbytes NF4 4-bit, FlashAttention2;
- primary metric: accuracy;
- tests: Cochran Q and paired McNemar with Holm correction;
- confidence intervals: source-video bootstrap, 10,000 resamples, 95% confidence.

## New Phase-13 artifact

`data/metadata/scientific_freeze_v1.json` is generated on the canonical TCE machine by the freeze stage. It records and verifies:

- the final dataset/trial/evaluator-trial counts;
- SHA-256 hashes and row counts for source/target/context/distractor/trial/frame metadata;
- SHA-256 of `configs/tce.yaml`;
- exact Mistral/Qwen/InternVL/LLaVA checkpoint revisions and quantization metadata;
- the exact Phase-12 benchmark subset and summary hashes;
- frozen runtime versions;
- the intended Git tag `tce-benchmark-v1`.

The manifest deliberately binds only benchmark `bench_fb262b2a92a0`; unrelated future benchmark rows do not redefine the evidence supporting v1.

## Run Phase 13

Install the Phase-13 patch, then rerun only validation and freeze. Scientifically defining upstream artifacts are not rebuilt:

```bash
cd ~/tce

tce data process \
  --from-stage validation \
  --until-stage freeze \
  --verbose
```

Expected final freeze detail includes 469 targets, 1,407 frozen trials, and a `freeze_...` manifest ID.

Verify independently:

```bash
cd ~/tce
python -m data.processes.freeze --verify
```

Expected final line:

```text
PHASE 13 SCIENTIFIC FREEZE: PASS
```

## Commit and tag

After verification, commit/push/archive using the repository workflow:

```bash
cd ~/tce
./scripts/commit.sh --message "Freeze Phase 13 scientific configuration"
```

Then tag the exact freeze commit:

```bash
cd ~/tce

if git rev-parse -q --verify "refs/tags/tce-benchmark-v1" >/dev/null; then
  echo "Tag already exists: tce-benchmark-v1"
else
  git tag -a tce-benchmark-v1 -m "TCE benchmark v1 scientific freeze"
  git push origin tce-benchmark-v1
fi
```

The tag must point to the commit containing `scientific_freeze_v1.json`.

## Mutation guard

Once `scientific_freeze_v1.json` exists, `tce data process` refuses to rerun the scientifically defining dataset/exam stages (`dataset` through `frames`) if they would change or be explicitly forced. Validation and freeze verification remain allowed.

A future scientific change must use a new `project.benchmark_version` and a new `freeze.manifest_path`, then undergo a new feasibility benchmark before being frozen. The v1 manifest is never overwritten in place.
