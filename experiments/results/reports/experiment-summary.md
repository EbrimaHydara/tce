# TCE Experiment Summary

- Run ID: `run_ed221dc23815`
- Frozen benchmark version: `v1`
- Freeze ID: `freeze_401fe9fe544c265e`
- Models analyzed: 2
- Paired targets/model: 469
- Raw completion: 2814 / 2814 frozen model × trial pairs
- full-run gate: PASS

## Condition accuracy and deltas

| Model | TO | RTC | ITC | RTC−TO | ITC−TO | RTC−ITC |
|---|---:|---:|---:|---:|---:|---:|
| internvl | 65.88% | 71.00% | 65.46% | 5.12% | -0.43% | 5.54% |
| qwen | 65.03% | 69.51% | 65.03% | 4.48% | 0.00% | 4.48% |

## Paired tests

| Model | Comparison | Test | Statistic | Raw p | Holm p | Significant | Delta |
|---|---|---|---:|---:|---:|---|---:|
| internvl | TO_vs_RTC_vs_ITC | cochran_q | 8.722222222 | 0.01276419733 |  | true |  |
| internvl | RTC_vs_TO | mcnemar | 5.76 | 0.02097873568 | 0.04195747136 | true | 5.12% |
| internvl | RTC_vs_ITC | mcnemar | 7.681818182 | 0.007343408724 | 0.02203022617 | true | 5.54% |
| internvl | TO_vs_ITC | mcnemar | 0.04 | 0.9204107626 | 0.9204107626 | false | 0.43% |
| qwen | TO_vs_RTC_vs_ITC | cochran_q | 8.166666667 | 0.01685120126 |  | true |  |
| qwen | RTC_vs_TO | mcnemar | 6.391304348 | 0.01543229745 | 0.04629689236 | true | 4.48% |
| qwen | RTC_vs_ITC | mcnemar | 5.444444444 | 0.02565435797 | 0.05130871594 | false | 4.48% |
| qwen | TO_vs_ITC | mcnemar | 0 | 1 | 1 | false | 0.00% |

## Bootstrap intervals for paired deltas

| Model | Comparison | Delta | CI lower | CI upper |
|---|---|---:|---:|---:|
| internvl | RTC_vs_ITC | 5.54% | 1.71% | 9.38% |
| internvl | RTC_vs_TO | 5.12% | 1.07% | 9.38% |
| internvl | TO_vs_ITC | 0.43% | -3.62% | 4.48% |
| qwen | RTC_vs_ITC | 4.48% | 0.85% | 8.32% |
| qwen | RTC_vs_TO | 4.48% | 1.07% | 7.89% |
| qwen | TO_vs_ITC | 0.00% | -3.41% | 3.41% |

## Invalid / empty response rates

| Model | Condition | n | Invalid | Invalid rate |
|---|---|---:|---:|---:|
| internvl | TO | 469 | 0 | 0.00% |
| internvl | RTC | 469 | 0 | 0.00% |
| internvl | ITC | 469 | 0 | 0.00% |
| qwen | TO | 469 | 7 | 1.49% |
| qwen | RTC | 469 | 5 | 1.07% |
| qwen | ITC | 469 | 4 | 0.85% |

## Representative paired examples

### internvl

- **Real context helpful (TO wrong → RTC correct):**
  - `tgt_0002c7c4d09e` — TO=C (wrong); RTC=A (correct); ITC=A (correct)
  - `tgt_040313405119` — TO=B (wrong); RTC=C (correct); ITC=B (wrong)
  - `tgt_2469327f19a9` — TO=B (wrong); RTC=A (correct); ITC=B (wrong)
- **Real context distracting (TO correct → RTC wrong):**
  - `tgt_1f834da73b39` — TO=C (correct); RTC=B (wrong); ITC=B (wrong)
  - `tgt_2623c7a0c5af` — TO=A (correct); RTC=C (wrong); ITC=A (correct)
  - `tgt_280bc3149830` — TO=A (correct); RTC=C (wrong); ITC=A (correct)
- **Irrelevant context distracting (RTC correct → ITC wrong):**
  - `tgt_040313405119` — TO=B (wrong); RTC=C (correct); ITC=B (wrong)
  - `tgt_0adb37ad071b` — TO=C (correct); RTC=C (correct); ITC=A (wrong)
  - `tgt_10e303a01151` — TO=C (correct); RTC=C (correct); ITC=B (wrong)
- **Irrelevant context helpful (RTC wrong → ITC correct):**
  - `tgt_0c6c207745b3` — TO=C (wrong); RTC=C (wrong); ITC=A (correct)
  - `tgt_0e83aa7bb0bb` — TO=C (wrong); RTC=C (wrong); ITC=A (correct)
  - `tgt_2623c7a0c5af` — TO=A (correct); RTC=C (wrong); ITC=A (correct)

### qwen

- **Real context helpful (TO wrong → RTC correct):**
  - `tgt_03674db539cc` — TO=B (wrong); RTC=A (correct); ITC=B (wrong)
  - `tgt_0839e7fee6a6` — TO=B (wrong); RTC=A (correct); ITC=B (wrong)
  - `tgt_133eec6e3db4` — TO=B (wrong); RTC=A (correct); ITC=A (correct)
- **Real context distracting (TO correct → RTC wrong):**
  - `tgt_0e83aa7bb0bb` — TO=A (correct); RTC=C (wrong); ITC=C (wrong)
  - `tgt_1a38be1a595c` — TO=A (correct); RTC=C (wrong); ITC=A (correct)
  - `tgt_2f3f056c46c3` — TO=B (correct); RTC=C (wrong); ITC=C (wrong)
- **Irrelevant context distracting (RTC correct → ITC wrong):**
  - `tgt_03674db539cc` — TO=B (wrong); RTC=A (correct); ITC=B (wrong)
  - `tgt_0839e7fee6a6` — TO=B (wrong); RTC=A (correct); ITC=B (wrong)
  - `tgt_0c6c207745b3` — TO=A (correct); RTC=A (correct); ITC=C (wrong)
- **Irrelevant context helpful (RTC wrong → ITC correct):**
  - `tgt_117558dfcfc4` — TO=A (wrong); RTC=A (wrong); ITC=B (correct)
  - `tgt_1a38be1a595c` — TO=A (correct); RTC=C (wrong); ITC=A (correct)
  - `tgt_2623c7a0c5af` — TO=C (wrong); RTC=C (wrong); ITC=A (correct)

These examples are deterministic review pointers selected from persisted scores; the reporting code does not assign causal interpretation.

These are measured descriptive/statistical outputs from the persisted run. No causal interpretation is inferred by the reporting code.
