# TCE Research Design

## Research question

Can modern vision-language models use temporally relevant context to identify a short surveillance event, and can they distinguish relevant context from equally sized irrelevant context?

## Experimental conditions

Each target event is evaluated under three conditions:

- **TO**: 16 target frames only.
- **RTC**: 8 relevant frames before the target, 16 target frames, and 8 relevant frames after it.
- **ITC**: 8 frames from an unrelated donor before the target, the identical 16 target frames, and 8 donor frames after it.

RTC and ITC therefore have an equal visual budget. Their intended difference is contextual relevance.

## Evaluators

The study evaluates two open-weight VLMs:

1. `Qwen/Qwen3-VL-4B-Instruct` (BF16).
2. `OpenGVLab/InternVL3_5-8B` (BitsAndBytes 8-bit weights, BF16 compute).

Both are required to consume the complete canonical frame sequence.

## Dataset and trial construction

The experiment uses UCA/UCF-Crime surveillance material. The repository metadata defines 469 approved targets. Each target has exactly one TO, RTC, and ITC trial, producing 1,407 model-independent trials. Target events are restricted to the configured duration range and require valid relevant context on both sides. ITC donor material is selected deterministically and must come from a different source video.

Each question contains one annotation-derived correct description and two controlled alternatives. Correct-answer positions are balanced. Human-validation and automated-validation state are persisted in the metadata.

## Frame control

Canonical sampling is fixed:

- target: 16 uniform-center frames;
- before: 8 frames;
- after: 8 frames.

The target-frame identities are identical across all three conditions. Model-specific resizing is allowed only if it is condition-independent and does not remove canonical frames.

## Prompt and parsing

Prompt version `tce_exam_v2` tells the evaluator to identify the TARGET event and to respond only with A, B, or C. Generation is deterministic. The parser accepts explicit A/B/C forms conservatively and does not semantically repair arbitrary prose.

## Hypotheses and comparisons

The primary contrast is **RTC vs ITC**, because both conditions contain 32 frames while differing in contextual relevance. The secondary contrast is **RTC vs TO**, which tests whether relevant temporal context improves over the target-only baseline. TO vs ITC is also reported.

For each evaluator the analysis reports condition accuracy, paired correctness transitions, exact McNemar tests for pairwise contrasts, Cochran Q across all three conditions, Holm-adjusted p-values, and bootstrap confidence intervals clustered by source video.

## Bias diagnostics

A/B/C prediction frequencies and invalid-response rates must be inspected for answer-position collapse. Correct-answer position is fixed by the model-independent trial manifest, so evaluator output distributions can be compared without changing the exam.

## Prospective freeze

Before full inference, the two evaluator adapters must pass a deterministic 20-target runtime benchmark covering all three conditions. The benchmark must show successful execution of the complete 16/32-frame contract, valid parsing, and acceptable GPU memory. The scientific freeze then binds the exact target/trial/frame artifacts, configuration, runtime, model revisions, quantization and benchmark evidence.

## Interpretation

A positive temporal-context claim requires a coherent RTC advantage, especially over ITC, not merely high absolute model accuracy. The design separates event-recognition ability from sensitivity to context relevance by holding the target clip and answer structure fixed. Null or negative effects remain scientifically interpretable.
