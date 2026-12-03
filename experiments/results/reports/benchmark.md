# TCE Benchmark Report

- Benchmark version: `v1`
- Freeze ID: `freeze_401fe9fe544c265e`
- Benchmark ID: `bench_fb262b2a92a0`
- Sample targets: 20
- Benchmark rows: 120
- Success/failure: 120 / 0
- Valid parses: 120
- Final target decision: 469

## Frozen runtime

- cuda: `12.1`
- flash_attn: `2.7.4.post1`
- torch: `2.5.1+cu121`
- transformers: `4.57.4`

## Evaluators

| Model | Checkpoint | Revision | Quantization |
|---|---|---|---|
| internvl | OpenGVLab/InternVL3_5-8B | `9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79` | bnb_8bit |
| qwen | Qwen/Qwen3-VL-4B-Instruct | `ebb281ec70b05090aa6165b016eac8ec08e71b17` | none |

## Runtime / VRAM by condition

| Model | Condition | n | Success | Mean total (s) | P95 total (s) | Peak VRAM (MB) | Projected all targets (h) |
|---|---:|---:|---:|---:|---:|---:|---:|
| internvl | TO | 20 | 20 | 1.4326 | 1.694903 | 10724.621582 | 0.970707 |
| internvl | RTC | 20 | 20 | 2.989293 | 3.356346 | 12008.945801 | 0.970707 |
| internvl | ITC | 20 | 20 | 3.029161 | 3.348063 | 12008.976074 | 0.970707 |
| qwen | TO | 20 | 20 | 0.345243 | 0.453051 | 8730.827148 | 0.224572 |
| qwen | RTC | 20 | 20 | 0.697015 | 0.902581 | 8890.502441 | 0.224572 |
| qwen | ITC | 20 | 20 | 0.681532 | 0.843997 | 8890.502441 | 0.224572 |

## Freeze decision evidence

Retain all 469 approved targets after the two-evaluator benchmark verifies the complete TO/RTC/ITC canonical-frame contract with valid parses, no runtime/OOM failures, and acceptable peak VRAM on the target GPU.

This report records feasibility evidence only; it does not interpret evaluator accuracy.
