# TCE Error Summary

- Run ID: `run_5e6f780b492a`
- Raw prediction rows: 4221

| Model | Condition | Runtime failures | Invalid/empty responses | Parse errors | OOMs |
|---|---|---:|---:|---:|---:|
| internvl | ITC | 0 | 3 | 3 | 0 |
| internvl | RTC | 0 | 4 | 4 | 0 |
| internvl | TO | 0 | 4 | 4 | 0 |
| llava | ITC | 0 | 0 | 0 | 0 |
| llava | RTC | 0 | 0 | 0 | 0 |
| llava | TO | 0 | 0 | 0 | 0 |
| qwen | ITC | 0 | 0 | 0 | 0 |
| qwen | RTC | 0 | 0 | 0 | 0 |
| qwen | TO | 0 | 0 | 0 | 0 |

## Error types

- parse: 11

## Representative diagnostics

- `internvl / trl_125cc6065446`: invalid response: A, B
- `internvl / trl_602393d588bd`: invalid response: B, C
- `internvl / trl_6228d47c0924`: invalid response: B, C
- `internvl / trl_1f1b0d6c87a6`: invalid response: A, B
- `internvl / trl_37c383be1194`: invalid response: A, B
- `internvl / trl_47cfa5a0780a`: invalid response: A, B
- `internvl / trl_1e7b0d320f63`: invalid response: B, A
- `internvl / trl_98a2ede4949d`: invalid response: B, A
- `internvl / trl_ee68c509cadf`: invalid response: A, C
- `internvl / trl_b3e681d81d7c`: invalid response: B, C
