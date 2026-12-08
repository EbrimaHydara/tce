# Text-only answer-choice control

No frames, video/image tokens, source metadata, category labels, or target-time sentence are provided to either evaluator.

| Model | Text-only accuracy (95% BCa CI) | ITE accuracy | ITE-text-only (95% BCa CI) |
|---|---:|---:|---:|
| qwen3 | 39.23% [34.75, 43.71] | 66.10% | +26.87 pp [+21.32, +32.20] |
| internvl35 | 47.76% [43.28, 52.24] | 67.38% | +19.62 pp [+14.07, +25.37] |


- qwen3: valid/nonconforming=469/0; text-only→ITE wrong→right=161, right→wrong=35.
- qwen3: target-level correctness is retained in `scores.csv` (and `statistics.json` lists the text-only-correct target IDs).

- internvl35: valid/nonconforming=469/0; text-only→ITE wrong→right=147, right→wrong=55.
- internvl35: target-level correctness is retained in `scores.csv` (and `statistics.json` lists the text-only-correct target IDs).
