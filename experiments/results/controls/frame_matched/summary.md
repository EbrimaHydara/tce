# Frame-matched ITE control

Target-only sequences use exactly each target's frozen CTX1 canonical frame count, sampled only inside the original target interval.

| Model | ITE | Frame-matched ITE | CTX1 | FM-ITE (95% BCa CI) | CTX1-FM (95% BCa CI) |
|---|---:|---:|---:|---:|---:|
| qwen3 | 66.10% | 68.02% | 69.08% | +1.92 pp [-0.64, +4.26] | +1.07 pp [-1.71, +3.84] |
| internvl35 | 67.38% | 66.31% | 70.58% | -1.07 pp [-4.05, +1.92] | +4.26 pp [+0.85, +7.89] |


- qwen3: ITE→frame-matched wrong→right=22, right→wrong=13; frame-matched→CTX1 wrong→right=24, right→wrong=19.
- qwen3: valid/nonconforming — ITE 461/8, frame-matched 462/7, CTX1 465/4.

- internvl35: ITE→frame-matched wrong→right=24, right→wrong=29; frame-matched→CTX1 wrong→right=47, right→wrong=27.
- internvl35: valid/nonconforming — ITE 469/0, frame-matched 469/0, CTX1 469/0.
