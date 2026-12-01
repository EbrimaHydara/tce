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

## Data-pipeline implementation status (Phases 4–10)

The repository implements the complete pre-benchmark data workflow:

- anomalous-only `sources.csv` construction with real video probing;
- deterministic one-target-per-source candidate selection and target clips;
- persisted RTC and seeded cyclic ITC context clips/provenance;
- deterministic structured Mistral distractor generation with checkpoint provenance;
- explicit human review boundary for target suitability and two controlled alternative-description distractors;
- balanced fixed A/B/C trials and canonical frame sampling;
- automated validation, trial freeze, resumability, `--force`, `--dry-run`, `--from-stage`, and `--until-stage`.

The workflow intentionally **does not auto-approve Phase 8**. `tce data process` stops at `human-validation` until selected targets and final distractors have been reviewed. Approved/edited human material is protected from later automatic generator reruns.

The video pipeline requires `ffmpeg` and `ffprobe` on `PATH`. They are system executables rather than Python packages.

Mistral weights remain Git-ignored. Before distractor generation, place the frozen local checkpoint under `models/generators/mistral/checkpoint/`, set the exact checkpoint `revision` in `models/generators/mistral/checkpoint.json`, and set `downloaded` to `true`.
