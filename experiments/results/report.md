# Temporal Context Evaluation Results

TCE evaluates the same human-grounded target event as continuous same-video bidirectional context expands from ITE to CTX1, CTX2, and CTX3. All trials use the canonical 4 fps global-grid samples.

The primary analysis is estimation-focused: condition accuracies and four paired accuracy differences are reported with target-level bias-corrected and accelerated (BCa) bootstrap confidence intervals. The reported 95% BCa intervals are unadjusted for multiplicity; no null-hypothesis significance tests or multiplicity-adjusted p-values are used in the active analysis.

Bootstrap specification: 10,000 paired resamples, 95% BCa intervals, resampling unit = retained source-video target, seed = 42.

## Main results

### internvl35

| Condition | Accuracy | 95% BCa CI | Valid / n |
|---|---:|---:|---:|
| ITE | 67.38% | [63.11%, 71.64%] | 469 / 469 |
| CTX1 | 70.58% | [66.31%, 74.63%] | 469 / 469 |
| CTX2 | 71.22% | [66.95%, 75.27%] | 469 / 469 |
| CTX3 | 71.86% | [67.59%, 75.91%] | 469 / 469 |

| Paired contrast | Accuracy difference | 95% BCa CI | Gain | Loss |
|---|---:|---:|---:|---:|
| CTX1_vs_ITE | +3.20 pp | [+0.21, +6.61] pp | 38 | 23 |
| CTX2_vs_CTX1 | +0.64 pp | [-1.92, +3.41] pp | 22 | 19 |
| CTX3_vs_CTX2 | +0.64 pp | [-1.92, +3.41] pp | 23 | 20 |
| CTX3_vs_ITE | +4.48 pp | [+0.64, +8.74] pp | 58 | 37 |

### qwen3

| Condition | Accuracy | 95% BCa CI | Valid / n |
|---|---:|---:|---:|
| ITE | 66.10% | [61.62%, 70.15%] | 461 / 469 |
| CTX1 | 69.08% | [64.61%, 73.13%] | 465 / 469 |
| CTX2 | 69.51% | [65.03%, 73.56%] | 466 / 469 |
| CTX3 | 69.08% | [64.61%, 73.13%] | 465 / 469 |

| Paired contrast | Accuracy difference | 95% BCa CI | Gain | Loss |
|---|---:|---:|---:|---:|
| CTX1_vs_ITE | +2.99 pp | [+0.43, +5.54] pp | 27 | 13 |
| CTX2_vs_CTX1 | +0.43 pp | [-1.92, +2.77] pp | 17 | 15 |
| CTX3_vs_CTX2 | -0.43 pp | [-2.35, +1.49] pp | 10 | 12 |
| CTX3_vs_ITE | +2.99 pp | [-0.21, +6.18] pp | 37 | 23 |

## Research-question summary

**RQ1 — Does adding continuous bidirectional same-video temporal context improve VLM accuracy relative to the isolated target event?**

Yes. Both evaluator families improve when immediate same-video temporal context is added. The largest end-to-end gain is observed for InternVL3.5 at CTX3 relative to ITE, while Qwen3-VL reaches its strongest accuracy at CTX2 and already captures most of its context benefit at CTX1.

**RQ2 — How does performance change as the bidirectional temporal horizon expands from 1 to 2 to 3 seconds on each side?**

A gain is observed when the first ±1-second temporal neighborhood is introduced for both evaluators, while subsequent one-second increments are small and their 95% BCa intervals include zero. Within this dataset, the results therefore show an early context gain followed by little measurable incremental change. The design cannot separate whether that pattern reflects the evaluator models, the distribution of informative cues in the dataset, target duration, annotation-boundary uncertainty, or the coupled increase in frame count.

## Interpretation boundary

These benchmark results concern controlled selection of visible event descriptions. They do not establish identity, intent, guilt, legal culpability, courtroom reliability, or autonomous investigative capability.
