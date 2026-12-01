# TCE Benchmark Report

- Benchmark version: `v1`
- Freeze ID: `freeze_5947d361d832a835`
- Benchmark ID: `bench_fb262b2a92a0`
- Sample targets: 20
- Benchmark rows: 180
- Success/failure: 180 / 0
- Valid parses: 180
- Final target decision: 469

## Frozen runtime

- cuda: `12.1`
- flash_attn: `2.7.4.post1`
- torch: `2.5.1+cu121`
- transformers: `4.49.0`

## Evaluators

| Model | Checkpoint | Revision | Quantization |
|---|---|---|---|
| internvl | OpenGVLab/InternVL2_5-2B | `573169ee54df216786bb9a189e9a32a060a008cf` | none |
| llava | lmms-lab/LLaVA-NeXT-Video-7B-32K | `c57a4c3d929968c32e0883cbfece239bdd0246bc` | bnb_4bit |
| qwen | Qwen/Qwen2.5-VL-7B-Instruct-AWQ | `536a35794df8831aa814970ee8f89eff577e7718` | awq |

## Runtime / VRAM by condition

| Model | Condition | n | Success | Mean total (s) | P95 total (s) | Peak VRAM (MB) | Projected all targets (h) |
|---|---:|---:|---:|---:|---:|---:|---:|
| internvl | TO | 20 | 20 | 0.629567 | 0.765721 | 8105.046875 | 0.435553 |
| internvl | RTC | 20 | 20 | 1.370293 | 1.639838 | 11386.769043 | 0.435553 |
| internvl | ITC | 20 | 20 | 1.343405 | 1.469017 | 11386.769043 | 0.435553 |
| llava | TO | 20 | 20 | 0.760518 | 0.867118 | 4810.677734 | 0.50384 |
| llava | RTC | 20 | 20 | 1.529835 | 1.818838 | 5516.537109 | 0.50384 |
| llava | ITC | 20 | 20 | 1.577072 | 1.710776 | 5516.537109 | 0.50384 |
| qwen | TO | 20 | 20 | 0.60751 | 0.808904 | 7089.119629 | 0.314322 |
| qwen | RTC | 20 | 20 | 0.89876 | 1.16795 | 7400.793457 | 0.314322 |
| qwen | ITC | 20 | 20 | 0.906439 | 1.067075 | 7400.793457 | 0.314322 |

## Freeze decision evidence

Retain all 469 approved targets because the Phase-12 benchmark completed 180 of 180 evaluator trials successfully across Qwen, InternVL, and LLaVA-32K, with valid parses, no runtime/OOM failures, and peak VRAM within the available 16 GB RTX 4080 SUPER budget.

This report records feasibility evidence only; it does not interpret evaluator accuracy.
