# TCE V1 Reproducibility Evidence

This package is derived only from the finalized V1 metadata and scores. It does not run either VLM and does not modify predictions.

Human review: 1 researcher served as the sole human reviewer.

## Duration / frame-count stratification

The exploratory split is <=2.0 s versus >2.0 s. Fixed 4 fps sampling means context duration and frame count remain coupled; this stratification describes that relationship but does not identify a causal frame-count effect.

| Model | Duration | n | Mean ITE frames | Mean CTX1 frames | ITE | CTX1 | CTX1-ITE (95% BCa CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| internvl35 | <=2.0s | 79 | 7.15 | 15.15 | 69.62% | 73.42% | +3.80 pp [-5.06, +13.92] |
| qwen3 | <=2.0s | 79 | 7.15 | 15.15 | 63.29% | 62.03% | -1.27 pp [-8.86, +6.33] |
| internvl35 | >2.0s | 390 | 12.57 | 20.57 | 66.92% | 70.00% | +3.08 pp [-0.26, +6.67] |
| qwen3 | >2.0s | 390 | 12.57 | 20.57 | 66.67% | 70.51% | +3.85 pp [+1.28, +6.84] |

## ITE -> CTX1 discordant pairs

| Model | Wrong->right | Right->wrong | Net gain |
|---|---:|---:|---:|
| internvl35 | 38 | 23 | 15 |
| qwen3 | 27 | 13 | 14 |

## Nonconforming responses

Successful inference produced 19 nonconforming responses out of 3752 model-trial observations (0.51%). Such responses are retained and scored incorrect.

## Exploratory increment contrasts

These contrasts were added for manuscript interpretation after the main analysis and should be described as exploratory. Their 95% BCa intervals are unadjusted for multiplicity.

| Model | Contrast | Difference | 95% BCa CI |
|---|---|---:|---:|
| internvl35 | (CTX2-CTX1)-(CTX1-ITE) | -2.56 pp | [-7.04, +1.92] pp |
| internvl35 | (CTX3-CTX2)-(CTX1-ITE) | -2.56 pp | [-7.04, +1.92] pp |
| internvl35 | mean_later_increment-(CTX1-ITE) | -2.56 pp | [-6.72, +1.28] pp |
| qwen3 | (CTX2-CTX1)-(CTX1-ITE) | -2.56 pp | [-6.40, +1.71] pp |
| qwen3 | (CTX3-CTX2)-(CTX1-ITE) | -3.41 pp | [-6.82, +0.00] pp |
| qwen3 | mean_later_increment-(CTX1-ITE) | -2.99 pp | [-6.29, +0.43] pp |

## Qualitative inspection candidates

The deterministic candidate file contains 5 targets where both evaluators move from ITE-wrong to CTX1-right and 3 where both move from ITE-right to CTX1-wrong. Video interpretation remains a human qualitative step.

## Figure 2

`../figures/fig_accuracy.pdf` is the vector manuscript figure and `../figures/fig_accuracy.png` is the 300-dpi raster rendering. The canvas width is 3.45 inches, below the 3.5-inch single-column limit.

All BCa intervals in this evidence package use the configured target-level paired bootstrap and are unadjusted for multiplicity.
