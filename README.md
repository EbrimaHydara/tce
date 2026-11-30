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
