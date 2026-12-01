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

## Implementation status (Phases 4–12)

The repository implements the complete pre-benchmark data workflow and evaluator benchmark layer:

- anomalous-only `sources.csv` construction with real video probing;
- deterministic one-target-per-source candidate selection and target clips;
- persisted RTC and seeded cyclic ITC context clips/provenance;
- deterministic structured Mistral controlled-alternative generation with checkpoint provenance;
- explicit human review and approved/edited final distractors;
- balanced fixed A/B/C trials and canonical frame sampling;
- automated validation, trial freeze, resumability, `--force`, `--dry-run`, `--from-stage`, and `--until-stage`;
- Qwen2.5-VL-AWQ, InternVL2.5-2B, and native LLaVA-NeXT-Video evaluator adapters;
- deterministic `tce experiments benchmark --samples N` execution with raw runtime/VRAM/failure records and projected-runtime summaries.

Evaluator checkpoints are local and revision-pinned through each model directory's `checkpoint.json`; benchmark execution refuses unpinned or incomplete checkpoints. The selected `lmms-lab/LLaVA-NeXT-Video-7B-32K` checkpoint uses the official native LLaVA-NeXT inference package. Qwen AWQ additionally requires a compatible AWQ runtime in the TCE environment. Qwen retains every canonical frame with a fixed 50176..100352 pixel/frame processor range across TO/RTC/ITC; InternVL keeps its official 448×448 video-frame preprocessing and requires FlashAttention2 for the 32-frame RTC/ITC workload on the 16 GB TCE GPU. Native LLaVA also uses FlashAttention2 and one explicit NF4 bitsandbytes quantization configuration.

The video pipeline requires `ffmpeg` and `ffprobe` on `PATH`. They are system executables rather than Python packages. Model weights remain Git-ignored.

## Phase 11 runtime compatibility (v5)

- The frozen PyTorch runtime remains `torch 2.5.1+cu121`. Qwen FlashAttention2 is pinned to `flash-attn 2.7.4.post1`; FlashAttention 2.8.3 uses `torch.library.wrap_triton`, which is unavailable in PyTorch 2.5.1.
- LLaVA-NeXT-Video-7B-32K remains the selected LLaVA family checkpoint. Its pinned native Mistral `generate()` path does not propagate the video modality into multimodal preparation, so TCE explicitly prepares the canonical frames with `modalities=["video"]` and then runs the parent Mistral generator on the resulting embeddings. No frames are removed or substituted.
- InternVL is unchanged. Because FlashAttention is an environment-wide dependency, rerun the 1-target InternVL smoke test after the FlashAttention pin before declaring the three-model runtime gate complete.
\n\nPhase-11 runtime freeze: LLaVA generation now passes an explicit attention mask and pad token for the single-example unpadded benchmark path, eliminating GenerationMixin masking warnings without altering inputs.\n