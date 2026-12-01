# TCE Experiment Summary

- Run ID: `run_5e6f780b492a`
- Frozen benchmark version: `v1`
- Freeze ID: `freeze_5947d361d832a835`
- Models analyzed: 3
- Paired targets/model: 469
- Raw completion: 4221 / 4221 frozen model × trial pairs
- Phase-15 full-run gate: PASS

## Condition accuracy and deltas

| Model | TO | RTC | ITC | RTC−TO | ITC−TO | RTC−ITC |
|---|---:|---:|---:|---:|---:|---:|
| internvl | 63.11% | 65.67% | 64.82% | 2.56% | 1.71% | 0.85% |
| llava | 38.38% | 38.17% | 37.53% | -0.21% | -0.85% | 0.64% |
| qwen | 63.75% | 64.39% | 61.19% | 0.64% | -2.56% | 3.20% |

## Paired tests

| Model | Comparison | Test | Statistic | Raw p | Holm p | Significant | Delta |
|---|---|---|---:|---:|---:|---|---:|
| internvl | TO_vs_RTC_vs_ITC | cochran_q | 1.931034483 | 0.3807861904 |  | false |  |
| internvl | RTC_vs_TO | mcnemar | 2.571428571 | 0.1408954236 | 0.4226862708 | false | 2.56% |
| internvl | RTC_vs_ITC | mcnemar | 0.1818181818 | 0.7493290032 | 0.9114825589 | false | 0.85% |
| internvl | TO_vs_ITC | mcnemar | 0.7272727273 | 0.4557412794 | 0.9114825589 | false | -1.71% |
| llava | TO_vs_RTC_vs_ITC | cochran_q | 0.8965517241 | 0.6387284588 |  | false |  |
| llava | RTC_vs_TO | mcnemar | 0.07692307692 | 1 | 1 | false | -0.21% |
| llava | RTC_vs_ITC | mcnemar | 0.4285714286 | 0.6636238098 | 1 | false | 0.64% |
| llava | TO_vs_ITC | mcnemar | 0.6666666667 | 0.5412561893 | 1 | false | 0.85% |
| qwen | TO_vs_RTC_vs_ITC | cochran_q | 4.064516129 | 0.1310392916 |  | false |  |
| qwen | RTC_vs_TO | mcnemar | 0.1525423729 | 0.794843654 | 0.794843654 | false | 0.64% |
| qwen | RTC_vs_ITC | mcnemar | 3.169014085 | 0.09592363141 | 0.2877708942 | false | 3.20% |
| qwen | TO_vs_ITC | mcnemar | 2.571428571 | 0.1408954236 | 0.2877708942 | false | 2.56% |

## Bootstrap intervals for paired deltas

| Model | Comparison | Delta | CI lower | CI upper |
|---|---|---:|---:|---:|
| internvl | RTC_vs_ITC | 0.85% | -2.99% | 4.90% |
| internvl | RTC_vs_TO | 2.56% | -0.64% | 5.54% |
| internvl | TO_vs_ITC | -1.71% | -5.54% | 2.13% |
| llava | RTC_vs_ITC | 0.64% | -1.28% | 2.56% |
| llava | RTC_vs_TO | -0.21% | -1.71% | 1.28% |
| llava | TO_vs_ITC | 0.85% | -1.07% | 2.99% |
| qwen | RTC_vs_ITC | 3.20% | -0.21% | 6.82% |
| qwen | RTC_vs_TO | 0.64% | -2.56% | 3.84% |
| qwen | TO_vs_ITC | 2.56% | -0.43% | 5.76% |

## Invalid / empty response rates

| Model | Condition | n | Invalid | Invalid rate |
|---|---|---:|---:|---:|
| internvl | TO | 469 | 4 | 0.85% |
| internvl | RTC | 469 | 4 | 0.85% |
| internvl | ITC | 469 | 3 | 0.64% |
| llava | TO | 469 | 0 | 0.00% |
| llava | RTC | 469 | 0 | 0.00% |
| llava | ITC | 469 | 0 | 0.00% |
| qwen | TO | 469 | 0 | 0.00% |
| qwen | RTC | 469 | 0 | 0.00% |
| qwen | ITC | 469 | 0 | 0.00% |

## Representative paired examples

### internvl

- **Real context helpful (TO wrong → RTC correct):**
  - `tgt_0839e7fee6a6` — TO=B (wrong); RTC=A (correct); ITC=B (wrong)
  - `tgt_2626fddb33c2` — TO=C (wrong); RTC=B (correct); ITC=B (correct)
  - `tgt_2a0c75f61144` — TO=B (wrong); RTC=C (correct); ITC=B (wrong)
- **Real context distracting (TO correct → RTC wrong):**
  - `tgt_0113570573c3` — TO=B (correct); RTC=A (wrong); ITC=C (wrong)
  - `tgt_0611f62d1bbf` — TO=A (correct); RTC=C (wrong); ITC=A (correct)
  - `tgt_09e4ca1d867c` — TO=B (correct); RTC=C (wrong); ITC=B (correct)
- **Irrelevant context distracting (RTC correct → ITC wrong):**
  - `tgt_0839e7fee6a6` — TO=B (wrong); RTC=A (correct); ITC=B (wrong)
  - `tgt_0cf9187bc824` — TO=C (correct); RTC=C (correct); ITC=B (wrong)
  - `tgt_0f88d6bd1dfc` — TO=B (correct); RTC=B (correct); ITC=C (wrong)
- **Irrelevant context helpful (RTC wrong → ITC correct):**
  - `tgt_0611f62d1bbf` — TO=A (correct); RTC=C (wrong); ITC=A (correct)
  - `tgt_084452cbb56e` — TO=C (wrong); RTC=C (wrong); ITC=B (correct)
  - `tgt_09e4ca1d867c` — TO=B (correct); RTC=C (wrong); ITC=B (correct)

### llava

- **Real context helpful (TO wrong → RTC correct):**
  - `tgt_2964d6aa6cdc` — TO=A (wrong); RTC=B (correct); ITC=B (correct)
  - `tgt_2a0c75f61144` — TO=A (wrong); RTC=C (correct); ITC=B (wrong)
  - `tgt_2d2acadd0a0c` — TO=A (wrong); RTC=C (correct); ITC=A (wrong)
- **Real context distracting (TO correct → RTC wrong):**
  - `tgt_01f8b1bd124d` — TO=A (correct); RTC=B (wrong); ITC=B (wrong)
  - `tgt_0dcb24b8840d` — TO=C (correct); RTC=A (wrong); ITC=A (wrong)
  - `tgt_13d406f7c9b0` — TO=B (correct); RTC=A (wrong); ITC=B (correct)
- **Irrelevant context distracting (RTC correct → ITC wrong):**
  - `tgt_02f6e49e0c00` — TO=C (correct); RTC=C (correct); ITC=A (wrong)
  - `tgt_2a0c75f61144` — TO=A (wrong); RTC=C (correct); ITC=B (wrong)
  - `tgt_2d2acadd0a0c` — TO=A (wrong); RTC=C (correct); ITC=A (wrong)
- **Irrelevant context helpful (RTC wrong → ITC correct):**
  - `tgt_07b7e66e694e` — TO=A (wrong); RTC=A (wrong); ITC=C (correct)
  - `tgt_0d15e6021f3d` — TO=B (wrong); RTC=B (wrong); ITC=A (correct)
  - `tgt_13d406f7c9b0` — TO=B (correct); RTC=A (wrong); ITC=B (correct)

### qwen

- **Real context helpful (TO wrong → RTC correct):**
  - `tgt_15b7a17e548b` — TO=B (wrong); RTC=C (correct); ITC=C (correct)
  - `tgt_23b77fddfcab` — TO=B (wrong); RTC=C (correct); ITC=C (correct)
  - `tgt_29b953486db1` — TO=C (wrong); RTC=A (correct); ITC=A (correct)
- **Real context distracting (TO correct → RTC wrong):**
  - `tgt_09e4ca1d867c` — TO=B (correct); RTC=C (wrong); ITC=B (correct)
  - `tgt_24398bb65d12` — TO=C (correct); RTC=A (wrong); ITC=C (correct)
  - `tgt_2d55d3a4b83c` — TO=A (correct); RTC=B (wrong); ITC=A (correct)
- **Irrelevant context distracting (RTC correct → ITC wrong):**
  - `tgt_03a7b45d4e33` — TO=B (correct); RTC=B (correct); ITC=C (wrong)
  - `tgt_1cae155c1d72` — TO=C (correct); RTC=C (correct); ITC=B (wrong)
  - `tgt_204ea956fcc3` — TO=B (correct); RTC=B (correct); ITC=C (wrong)
- **Irrelevant context helpful (RTC wrong → ITC correct):**
  - `tgt_09e4ca1d867c` — TO=B (correct); RTC=C (wrong); ITC=B (correct)
  - `tgt_1d3ff2ce1bb5` — TO=A (wrong); RTC=A (wrong); ITC=B (correct)
  - `tgt_220974e45cff` — TO=A (wrong); RTC=A (wrong); ITC=C (correct)

These examples are deterministic review pointers selected from persisted scores; the reporting code does not assign causal interpretation.

These are measured descriptive/statistical outputs from the persisted run. No causal interpretation is inferred by the reporting code.
