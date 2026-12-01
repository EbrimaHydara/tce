# Temporal Context Evaluation (TCE)

TCE is the public research implementation for **Relevant or Distracting? Human-Grounded Evaluation of Temporal Context in VLM Crime-Event Understanding**.

The repository separates scientific decisions from implementation details:

- `docs/TCE-Research.md` — research questions, methodology, interpretation, and manuscript guidance.
- `docs/TCE-System.md` — authoritative software contract, repository structure, execution sequence, schemas, and reproducibility rules.

## Environment

TCE development uses a dedicated Conda environment cloned from `dfx2_env`:

```bash
conda create --name tce_env --clone dfx2_env
conda activate tce_env
python -m pip install -e .
```

Do not modify `dfx2_env` for TCE work.

## Source dataset

Copy the UCA dataset into:

```text
data/dataset/uca/
```

Preserve the dataset's original internal structure. Do not normalize or redesign that structure before inspection. Large/raw videos are intentionally Git-ignored; appropriate annotations, metadata, splits, and provenance files may be committed after the real local structure has been inspected.

## Public workflow

```bash
tce data process
tce experiments benchmark
tce experiments run
tce experiments report
```

The implementation is intentionally resumable and phase-gated. Follow `docs/TCE-System.md` Section 17 from the first incomplete phase.

## Reproducibility

Scientific frame selection is model-independent. Model-specific preprocessing remains inside evaluator adapters. Raw responses, provenance, metadata, configuration, checkpoint revisions, and derived statistical outputs are persisted according to the contracts in `docs/TCE-System.md`.

The final benchmark version must correspond to one frozen configuration and Git commit.

## Implementation status (Phases 4–18)

The repository implements the complete pre-benchmark data workflow and evaluator benchmark layer:

- anomalous-only `sources.csv` construction with real video probing;
- deterministic one-target-per-source candidate selection and target clips;
- persisted RTC and seeded cyclic ITC context clips/provenance;
- deterministic structured Mistral controlled-alternative generation with checkpoint provenance;
- explicit human review and approved/edited final distractors;
- balanced fixed A/B/C trials and canonical frame sampling;
- automated validation, trial freeze, resumability, `--force`, `--dry-run`, `--from-stage`, and `--until-stage`;
- Qwen2.5-VL-AWQ, InternVL2.5-2B, and native LLaVA-NeXT-Video evaluator adapters;
- deterministic `tce experiments benchmark --samples N` execution with raw runtime/VRAM/failure records and projected-runtime summaries;
- Phase-13 scientific freeze manifest binding the final target/trial/frame/config/model state to the successful benchmark evidence.

Evaluator checkpoints are local and revision-pinned through each model directory's `checkpoint.json`; benchmark execution refuses unpinned or incomplete checkpoints. The selected `lmms-lab/LLaVA-NeXT-Video-7B-32K` checkpoint uses the official native LLaVA-NeXT inference package. Qwen AWQ additionally requires a compatible AWQ runtime in the TCE environment. Qwen retains every canonical frame with a fixed 50176..100352 pixel/frame processor range across TO/RTC/ITC; InternVL keeps its official 448×448 video-frame preprocessing and requires FlashAttention2 for the 32-frame RTC/ITC workload on the 16 GB TCE GPU. Native LLaVA also uses FlashAttention2 and one explicit NF4 bitsandbytes quantization configuration.

The video pipeline requires `ffmpeg` and `ffprobe` on `PATH`. They are system executables rather than Python packages. Model weights remain Git-ignored.

## Phase 11 runtime compatibility (v5)

- The frozen PyTorch runtime remains `torch 2.5.1+cu121`. Qwen FlashAttention2 is pinned to `flash-attn 2.7.4.post1`; FlashAttention 2.8.3 uses `torch.library.wrap_triton`, which is unavailable in PyTorch 2.5.1.
- LLaVA-NeXT-Video-7B-32K remains the selected LLaVA family checkpoint. Its pinned native Mistral `generate()` path does not propagate the video modality into multimodal preparation, so TCE explicitly prepares the canonical frames with `modalities=["video"]` and then runs the parent Mistral generator on the resulting embeddings. No frames are removed or substituted.
- InternVL is unchanged. Because FlashAttention is an environment-wide dependency, rerun the 1-target InternVL smoke test after the FlashAttention pin before declaring the three-model runtime gate complete.


Phase-11 runtime freeze: LLaVA generation passes an explicit attention mask and pad token for the single-example unpadded benchmark path, eliminating GenerationMixin masking warnings without altering inputs.

## Phase 12 benchmark and Phase 13 scientific freeze

The final Phase-12 benchmark ID is `bench_fb262b2a92a0`. It evaluates 20 target IDs across all three conditions and all three evaluators (180 rows total) and completed with 180/180 successful valid parses and no runtime/OOM failures. The maximum observed benchmark VRAM was approximately 7.40 GB for Qwen, 11.39 GB for InternVL, and 5.52 GB for LLaVA-32K.

Phase 13 therefore retains all 469 human-approved selected targets. The scientific freeze is recorded in `data/metadata/scientific_freeze_v1.json` by the `freeze` data stage. The manifest hashes the frozen metadata/config, binds the exact model revisions and quantization choices, and binds only the selected Phase-12 benchmark evidence even if unrelated benchmark runs are added later.

After the manifest exists, TCE refuses to rerun scientifically defining dataset/exam stages for benchmark version `v1`. A scientific change requires a new `project.benchmark_version`, a new freeze-manifest path, and a new benchmark before a replacement configuration can be frozen.

## Phase 14 analysis pipeline

Batch C implements the complete downstream analysis layer before full inference. `tce experiments report --run-id <RUN_ID>` reads persisted raw predictions only and deterministically regenerates `scores.csv`, condition accuracy, paired Cochran-Q/McNemar/Holm tests, source-video bootstrap confidence intervals, optional category summaries, paper-ready CSV tables, and Markdown benchmark/experiment/error reports. Invalid or empty model responses score 0 under the frozen rule; raw responses are never rewritten. The command never runs a VLM and can be safely rerun after presentation/reporting changes.


## Batch D — Phases 15–16 full experiment and analysis

Batch D makes `tce experiments run` operational for the Phase-13 frozen exam. The deterministic v1 run ID is `run_5e6f780b492a`; the complete workload is 469 targets × 3 conditions × 3 evaluators = 4,221 model × trial rows. The runner verifies the scientific freeze and frozen runtime, loads one evaluator at a time, persists each raw output atomically, resumes missing pairs safely, and never replaces a recorded attempt without explicit `--force`. Separate `--model` invocations share the same run ID, while selective force invalidates only that evaluator.

After a complete present-model inference set, the runner automatically regenerates Phase-14 scoring, paired statistics, bootstrap intervals, tables, and reports. `tce experiments report` remains inference-free. The experiment report additionally records the full-run completion gate, invalid-response rates, and deterministic paired review examples. See `README-PHASE15-16.md`.

## Batch E — Phases 17–18 reproducibility release

Batch E completes the implementation. `designer/designer.py` generates the frozen TO/RTC/ITC methodology PDF at `designer/diagrams/tce-method.pdf`. `scripts/release.py` regenerates downstream reports/diagram, exports the canonical software/hardware environment, verifies the complete 4,221-row frozen experiment, and writes a SHA-256 release manifest covering scientific metadata, source/model provenance, raw/scored/statistical outputs, reports/tables, the paper diagram, and environment exports. The scientific freeze and full-run predictions are never regenerated by the release workflow.

Use `python scripts/release.py --dry-run`, then `--prepare`, then `--verify`. The adapted `scripts/commit.sh` verifies a prepared release and supports `--tag tce-release-v1` for the final annotated release tag and committed `../tce.zip` archive. See `README-PHASE17-18.md`.

