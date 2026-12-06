# TCE Main Results

| Model | ITE | CTX1 | CTX2 | CTX3 |
|---|---:|---:|---:|---:|
| internvl35 | 67.38% | 70.58% | 71.22% | 71.86% |
| qwen3 | 66.10% | 69.08% | 69.51% | 69.08% |

| Model | Contrast | Accuracy difference | 95% BCa CI | Gain | Loss |
|---|---|---:|---:|---:|---:|
| internvl35 | CTX1_vs_ITE | +3.20 pp | [+0.21 pp, +6.61 pp] | 38 | 23 |
| internvl35 | CTX2_vs_CTX1 | +0.64 pp | [-1.92 pp, +3.41 pp] | 22 | 19 |
| internvl35 | CTX3_vs_CTX2 | +0.64 pp | [-1.92 pp, +3.41 pp] | 23 | 20 |
| internvl35 | CTX3_vs_ITE | +4.48 pp | [+0.64 pp, +8.74 pp] | 58 | 37 |
| qwen3 | CTX1_vs_ITE | +2.99 pp | [+0.43 pp, +5.54 pp] | 27 | 13 |
| qwen3 | CTX2_vs_CTX1 | +0.43 pp | [-1.92 pp, +2.77 pp] | 17 | 15 |
| qwen3 | CTX3_vs_CTX2 | -0.43 pp | [-2.35 pp, +1.49 pp] | 10 | 12 |
| qwen3 | CTX3_vs_ITE | +2.99 pp | [-0.21 pp, +6.18 pp] | 37 | 23 |
