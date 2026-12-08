# Cross-study diagnostics

This package reads the frozen ITE/CTX1/CTX2/CTX3 study plus the two isolated Group A controls. It does not write to frozen main-study files.

## Adjacent-condition transitions and exact McNemar checks

| Model | Comparison | Wrong→right | Right→wrong | Net | Exact two-sided p |
|---|---|---:|---:|---:|---:|
| qwen3 | ITE_to_CTX1 | 27 | 13 | +14 | 0.038477 |
| qwen3 | CTX1_to_CTX2 | 17 | 15 | +2 | 0.860050 |
| qwen3 | CTX2_to_CTX3 | 10 | 12 | -2 | 0.831812 |
| internvl35 | ITE_to_CTX1 | 38 | 23 | +15 | 0.072177 |
| internvl35 | CTX1_to_CTX2 | 22 | 19 | +3 | 0.755229 |
| internvl35 | CTX2_to_CTX3 | 23 | 20 | +3 | 0.760792 |

Exact McNemar values are sensitivity diagnostics; the primary paired BCa estimation analysis remains unchanged.

## Qwen nonconforming-transition diagnostic

Qwen ITE→CTX1 has 27 wrong→right transitions; 3 began from runtime-successful but nonconforming ITE outputs. Conforming-only accuracy is 67.25% for ITE (n=461) and 69.68% for CTX1 (n=465). The frozen main scoring rule still counts successful nonconforming outputs as incorrect.

## Table V interval verification and duration split

The actual median target duration is 3 s. `duration_splits.csv` contains both the existing ≤2 s/>2 s split and an exploratory ≤median/>median split.
For Qwen >2 s, the independently recomputed CTX1−ITE upper BCa endpoint is +6.84 pp; existing evidence is +6.84 pp; match=true.

## Relative temporal expansion

Mean visible durations are ITE 2.92 s, CTX1 4.92 s (+68.6% vs ITE), CTX2 6.92 s (+40.7% vs CTX1), and CTX3 8.92 s (+28.9% vs CTX2).

## Cross-control comparison

| Model | Text-only | ITE | Frame-matched ITE | CTX1 | ITE−text-only (95% BCa CI) | FM−ITE (95% BCa CI) | CTX1−FM (95% BCa CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| qwen3 | 39.23% | 66.10% | 68.02% | 69.08% | +26.87 pp [+21.32, +32.20] | +1.92 pp [-0.64, +4.26] | +1.07 pp [-1.71, +3.84] |
| internvl35 | 47.76% | 67.38% | 66.31% | 70.58% | +19.62 pp [+14.07, +25.37] | -1.07 pp [-4.05, +1.92] | +4.26 pp [+0.85, +7.89] |

See `timing_input_notes.md` for the model-specific timing/input-semantics audit and `transitions.csv` for target-level transition IDs.
