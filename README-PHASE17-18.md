# Batch E — Phases 17–18 Paper Diagram and Reproducibility Release

Batch E completes the TCE implementation without changing the Phase-13 scientific freeze or the Phase-15/16 experimental results.

## Phase 17 — paper methodology diagram

`designer/designer.py` implements the one diagram required by the frozen study:

```text
TO:   [ t1_i ]
RTC:  [ t0_i ][ t1_i ][ t2_i ]
ITC:  [ t0_j ][ t1_i ][ t2_j ]
```

The PDF is generated from `configs/tce.yaml` and refuses to render if the frozen v1 condition/frame contract has drifted. It explicitly records:

- TO = 16 target frames;
- RTC = 8 real-before + 16 identical target + 8 real-after frames;
- ITC = 8 donor-before + 16 identical target + 8 donor-after frames;
- ITC donor source `j` differs from target source `i`;
- target event, task wording, answer set/order, and evaluator checkpoint are fixed while context changes;
- RTC vs ITC is the primary matched-length context-relevance contrast.

Generate it with:

```bash
python -m designer.designer
```

Output:

```text
designer/diagrams/tce-method.pdf
```

The PDF uses deterministic ReportLab output (`invariant=1`) so repeated generation in the same dependency stack is byte-stable.

## Phase 18 — reproducibility/release freeze

`scripts/release.py` owns final release preparation and verification. It does not change the scientific configuration.

### Dry-run preflight

```bash
python scripts/release.py --dry-run
```

The preflight verifies the Phase-13 scientific freeze, the completed 4,221-row frozen experiment, zero runtime failures, all seven canonical metadata CSVs, source annotation/provenance files, model checkpoint metadata, result/statistical/report files, and Git-ignore protections.

### Prepare release artifacts

```bash
python scripts/release.py --prepare
```

Preparation:

1. verifies the Phase-13 freeze;
2. verifies `run_5e6f780b492a` is complete at 4,221 raw and scored rows;
3. regenerates Phase-16 scoring/statistics/tables/reports from persisted raw outputs;
4. regenerates `designer/diagrams/tce-method.pdf`;
5. exports the active environment to `docs/env/conda-environment.yml` and `docs/env/pip-freeze.txt`;
6. records Python/Torch/CUDA/GPU/driver/NVCC/package information in `docs/env/hardware.json`;
7. writes `docs/env/release-manifest.json` with SHA-256 hashes, row counts, model provenance, source provenance, the scientific freeze ID, experiment run ID, and intended release tag.

The release manifest covers:

- `configs/tce.yaml` and the scientific freeze manifest;
- all seven canonical metadata CSVs, including `validation.csv`;
- all six committed UCA annotation/provenance files;
- generator/evaluator `checkpoint.json` provenance and the rejected 4K LLaVA provenance when present;
- benchmark raw/summary files;
- the complete raw/scored full experiment;
- all statistical CSVs;
- all paper tables and Markdown reports;
- the methodology PDF;
- environment/hardware exports.

### Verify prepared release

```bash
python scripts/release.py --verify
```

After the final commit, require a clean worktree too:

```bash
python scripts/release.py --verify --require-clean
```

Any hashed artifact changed after preparation causes verification to fail rather than silently refreshing the manifest.

## Final cleanup, commit, tag, and archive

First test cleanup non-destructively:

```bash
./scripts/commit.sh --dry-run
```

Then commit/push the exact prepared release, create the final annotated release tag, and write `../tce.zip` from committed Git state:

```bash
./scripts/commit.sh \
  --message "Complete Batch E Phases 17-18 reproducibility release" \
  --tag tce-release-v1
```

`commit.sh` verifies `docs/env/release-manifest.json` before committing and verifies the committed clean state again before push/tag/archive. It also protects both active checkpoint directories and the archived/rejected LLaVA 4K checkpoint directory from cleanup/staging hazards.

## Batch-E gate

Batch E is complete when all of the following pass on the canonical TCE machine:

```text
Phase-13 scientific freeze verification          PASS
Phase-15/16 full run                             4221 / 4221
Runtime failures                                 0
Phase-17 methodology PDF                         PASS
Phase-18 release dry-run                         PASS
Phase-18 release prepare                         PASS
Phase-18 release verify                          PASS
commit.sh cleanup dry-run                        PASS
final clean release verification                 PASS
release tag                                      tce-release-v1
committed archive                                ../tce.zip
```

The 11 frozen InternVL parse-invalid/empty responses remain preserved and scored under the predeclared invalid-response rule; Batch E does not rerun or replace them.
