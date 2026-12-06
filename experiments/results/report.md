# Temporal Context Evaluation Results

TCE evaluates the same human-grounded target event as continuous same-video bidirectional context expands from ITE to CTX1, CTX2, and CTX3. All trials use the canonical 4 fps global-grid samples.

## Main results

### internvl35

Cochran's Q across ITE/CTX1/CTX2/CTX3: Q=8.07216, p=0.0445436.

| Condition | Accuracy | 95% percentile bootstrap CI | Valid / n |
|---|---:|---:|---:|
| ITE | 0.673774 | [0.63113, 0.716418] | 469 / 469 |
| CTX1 | 0.705757 | [0.665245, 0.746269] | 469 / 469 |
| CTX2 | 0.712154 | [0.671642, 0.752665] | 469 / 469 |
| CTX3 | 0.71855 | [0.678038, 0.759062] | 469 / 469 |

| Planned contrast | Delta | 95% CI | Gain | Loss | Exact McNemar p | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| CTX1_vs_ITE | 0.031983 | [0, 0.063966] | 38 | 23 | 0.072177 | 0.216532 |
| CTX2_vs_CTX1 | 0.006397 | [-0.021322, 0.032036] | 22 | 19 | 0.755229 | 1 |
| CTX3_vs_CTX2 | 0.006397 | [-0.021322, 0.034115] | 23 | 20 | 0.760792 | 1 |
| CTX3_vs_ITE | 0.044776 | [0.004264, 0.08742] | 58 | 37 | 0.039608 | 0.158433 |

### qwen3

Cochran's Q across ITE/CTX1/CTX2/CTX3: Q=7.80952, p=0.0501168.

| Condition | Accuracy | 95% percentile bootstrap CI | Valid / n |
|---|---:|---:|---:|
| ITE | 0.660981 | [0.618337, 0.703625] | 461 / 469 |
| CTX1 | 0.690832 | [0.648188, 0.733475] | 465 / 469 |
| CTX2 | 0.695096 | [0.652452, 0.73774] | 466 / 469 |
| CTX3 | 0.690832 | [0.648188, 0.733475] | 465 / 469 |

| Planned contrast | Delta | 95% CI | Gain | Loss | Exact McNemar p | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| CTX1_vs_ITE | 0.029851 | [0.004264, 0.057569] | 27 | 13 | 0.038477 | 0.153909 |
| CTX2_vs_CTX1 | 0.004264 | [-0.01919, 0.027719] | 17 | 15 | 0.86005 | 1 |
| CTX3_vs_CTX2 | -0.004264 | [-0.023454, 0.014925] | 10 | 12 | 0.831812 | 1 |
| CTX3_vs_ITE | 0.029851 | [-0.002132, 0.061834] | 37 | 23 | 0.092461 | 0.277383 |

## Interpretation boundary

These benchmark results concern controlled selection of visible event descriptions. They do not establish identity, intent, guilt, legal culpability, courtroom reliability, or autonomous investigative capability.
