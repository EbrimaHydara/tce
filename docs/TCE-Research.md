# TCE Research Record

## Human-Grounded Evaluation of Temporal Context for Criminal Justice Event Profiling with Vision-Language Models

**Venue context:** AAIML 2027  
**Study status:** Completed full-run study; active BCa estimation analysis  
**Scientific variable:** Amount of continuous same-video temporal context visible around a fixed target event  
**Frame sampling:** Fixed 4 fps for every trial  
**Evaluator cohort:** Qwen3-VL-4B-Instruct and InternVL3.5-8B

This document is the scientific authority for the active TCE study. Repository engineering, CLI behavior, testing, and packaging belong in `TCE-System.md`.

# 1. Research Position

Temporal Context Evaluation (TCE) studies whether vision-language models make more accurate event-description judgments when a fixed surveillance target event is shown with progressively more continuous temporal context from the same source video.

The target event, human-grounded answer set, answer order, prompt, evaluator checkpoint, decoding settings, and frame-sampling rule are held fixed within each paired target. The intended intervention is therefore the **temporal horizon visible around the target**.

TCE does not ask whether a model can identify a person, infer intent, assign guilt, predict legal culpability, or operate autonomously in an investigative setting. It evaluates a constrained multiple-choice event-description task under controlled changes in temporal context.

# 2. Criminal-Investigation Motivation

Surveillance evidence is temporal. A short event fragment can be ambiguous when viewed in isolation, while immediately preceding or following footage can clarify motion, interaction, object handling, entry/exit behavior, or the progression of an event.

At the same time, additional footage is not guaranteed to help. More context may add useful evidence, irrelevant motion, visual clutter, or distractors that increase model uncertainty. This creates an empirical question: **how does model judgment change as the visible temporal horizon expands while the target judgment itself remains fixed?**

# 3. Research Questions

## RQ1 — Temporal-context benefit

Does adding continuous bidirectional same-video context improve VLM accuracy relative to the isolated target event?

The central comparison begins with `CTX1 − ITE` and also includes the overall `CTX3 − ITE` contrast.

## RQ2 — Temporal-context extent

How does performance change as temporal context expands cumulatively from 1 to 2 to 3 seconds on both sides of the target?

The incremental planned contrasts are:

```text
CTX1 − ITE
CTX2 − CTX1
CTX3 − CTX2
CTX3 − ITE
```

## Cross-model interpretation

The same paired intervention is evaluated independently with two VLM families. Agreement strengthens evidence that an observed temporal-context pattern is not specific to one architecture; disagreement is itself informative and should be reported rather than averaged away.

## Completed-study answers

The completed experiment contains 469 retained targets, four paired conditions, and two evaluators for a total of 3,752 model-trial observations.

**Answer to RQ1.** Yes. Both evaluator families improve when immediate same-video temporal context is added to the isolated target. InternVL3.5 rises from 67.38% at ITE to 70.58% at CTX1 and reaches 71.86% at CTX3, an overall CTX3−ITE gain of +4.48 percentage points (95% BCa CI: +0.64 to +8.74 pp). Qwen3-VL rises from 66.10% at ITE to 69.08% at CTX1, a +2.99-point immediate-context gain (95% BCa CI: +0.43 to +5.54 pp), and reaches 69.51% at CTX2.

**Answer to RQ2.** For both evaluators, the largest observed marginal change occurs when the first ±1-second temporal neighborhood is introduced. The subsequent CTX2−CTX1 and CTX3−CTX2 increments are small and their 95% BCa intervals include zero. Within this dataset, the evidence therefore supports an early context gain followed by little measurable incremental change across the remaining evaluated horizon. The design does not determine whether this pattern is a property of the VLMs, the distribution of informative cues in UCA/UCF-Crime, target duration, annotation-boundary uncertainty, or the coupled increase in frame count under fixed 4 fps sampling.

The research-facing interpretation is effect-size based: point estimates, paired BCa intervals, and cross-model patterns are reported directly rather than converted into binary significance labels.

# 4. Scope and Non-Goals

## In scope

- fixed, human-validated anomalous-event targets from UCF-Crime;
- one retained target per source video;
- cumulative continuous same-video context;
- bidirectional context before and after each target;
- fixed 4 fps canonical sampling;
- controlled three-option event-description judgments;
- deterministic evaluator inference;
- paired target-level statistical analysis;
- cross-model comparison of the same temporal intervention.

## Out of scope

- identity recognition;
- person re-identification;
- intent or motive attribution;
- guilt or innocence determination;
- legal conclusions;
- anomaly localization as a new task;
- donor-video or matched-control context;
- variable frame-rate experiments;
- optimization of a “best” frame rate;
- autonomous investigative or enforcement use.

# 5. Novelty Boundary and Closest Work

The contribution is not a claim that temporal information is generally useful for video understanding. Prior video-language, anomaly-understanding, and surveillance work already establishes that sampled frames and temporal structure matter.

The narrower contribution is a **human-grounded paired intervention** in which the same target judgment is evaluated under four nested, continuous, same-video temporal horizons while the answer set and all other experimental factors remain fixed.

The closest conceptual comparison is therefore not ordinary video classification with different clips, but a repeated-measures design that asks how one target judgment changes as immediately adjacent evidence is revealed.

# 6. Dataset and Target Selection

## 6.1 Source data

TCE uses the UCF-Crime surveillance dataset together with the UCA annotation resources packaged in the repository.

The active metadata represents 944 anomalous source videos and 469 retained human-validated targets spanning 13 represented crime/anomalous-event categories.

## 6.2 One target per source video

At most one target is retained from a source video. This keeps the statistical unit aligned with the source video and avoids within-video dependence from multiple retained targets.

## 6.3 Target eligibility

A retained target must satisfy all of the following:

- anomalous/crime source video;
- target duration between 1.5 and 4.0 seconds;
- at least 3.0 seconds of source footage before the target;
- at least 3.0 seconds of source footage after the target;
- non-empty event annotation;
- human validation;
- one-target-per-source constraint.

## 6.4 Final target set

The final study contains:

```text
469 targets
469 distinct source videos
13 represented categories
```

Each target has a stable target ID and source ID in `data/metadata/`.

## 6.5 Why fixed seconds are used

The intervention is defined in source time, not by a fixed number of model frames. This preserves the scientific meaning of “1 second,” “2 seconds,” and “3 seconds” of added temporal context across targets of different durations.

# 7. Cumulative Temporal-Context Conditions

Let the target interval be the half-open interval:

```text
[ts, te)
```

The four conditions are:

## 7.1 ITE — Isolated Target Event

```text
ITE = [ts, te)
```

Only the target event is visible.

## 7.2 CTX1 — 1-second bidirectional context

```text
CTX1 = [ts - 1, te + 1)
```

One second before and one second after the target are added.

## 7.3 CTX2 — cumulative 2-second bidirectional context

```text
CTX2 = [ts - 2, te + 2)
```

Two seconds before and two seconds after the target are visible.

## 7.4 CTX3 — cumulative 3-second bidirectional context

```text
CTX3 = [ts - 3, te + 3)
```

Three seconds before and three seconds after the target are visible.

## 7.5 Cumulative relationship

The visible intervals are nested:

```text
ITE ⊂ CTX1 ⊂ CTX2 ⊂ CTX3
```

The additional footage is always adjacent footage from the same source video. Nothing is substituted, shuffled, or taken from another video.

## 7.6 Experimental meaning

The intervention asks what happens when more continuous temporal evidence around the same target becomes available. Because the target event is retained in every condition and all answer-side variables are fixed, changes in accuracy can be interpreted as sensitivity to the visible temporal horizon within the limits of the benchmark.

# 8. Fixed Frame-Sampling Methodology

## 8.1 Principle

All four conditions use one fixed source-time sampling rule. The sampling rule does not change with target duration, condition, evaluator, or model family.

## 8.2 Sampling rate

The active study uses:

```text
4 fps
```

This rate is fixed throughout the full experiment.

## 8.3 Global temporal grid

A 4 fps grid is anchored to source-video time zero:

```text
g_k = k / 4 seconds
```

For a visible half-open interval `[a,b)`, the selected grid timestamps are exactly those satisfying:

```text
a <= g_k < b
```

Anchoring the grid to source time zero makes canonical frame selection independent of the condition boundary and evaluator implementation.

## 8.4 Mapping timestamps to native video frames

Each grid timestamp is mapped to the nearest native frame index using the probed native frame rate of the source video.

If a grid timestamp lies exactly halfway between two native frames, the later native frame index is chosen. Selected native frames remain in chronological order. If multiple grid timestamps ever map to the same native frame, that frame is included once and the duplicate mapping is recorded in metadata.

No interpolation is used.

## 8.5 Expected frame counts

For target durations of 1.5–4.0 seconds, approximate canonical frame counts are:

```text
ITE   6–16
CTX1 14–24
CTX2 22–32
CTX3 30–40
```

Small boundary differences are expected because the source-time grid is fixed globally rather than reset at each target start.

## 8.6 Target visibility across conditions

Because the visible intervals are cumulative and sampled on the same global 4 fps grid, target-event frames present in ITE must remain present when context expands to CTX1, CTX2, and CTX3.

This nesting is a required data-integrity property.

## 8.7 Model-specific preprocessing

Canonical frame selection is model-independent. Qwen and InternVL receive the same ordered native frame identities for a given target-condition pair. Each evaluator may then apply its documented image resizing, patching, normalization, or processor-specific transforms.

# 9. Human-Grounded Multiple-Choice Task

## 9.1 Correct answer

The correct option is the retained UCA event annotation associated with the target.

## 9.2 Controlled alternative descriptions

Each target has two plausible alternative descriptions. These alternatives were drafted using the preserved Mistral procedure and then human-reviewed.

The final experimental answer set is stored directly in repository metadata and is authoritative.

## 9.3 Distractor generator

The preserved drafting model is:

```text
mistralai/Mistral-7B-Instruct-v0.3
revision: c170c708c41dac9275d15a8fff4eca08d52bab71
```

The preserved generation configuration uses 4-bit loading, deterministic per-target seeds derived from project seed 42, greedy decoding, and prompt version `mistral_relaxed_distractors_v2`.

Generator reproduction is an optional methodology utility. It is not part of evaluator inference and does not overwrite the approved study answer sets.

## 9.4 Human validation

The final 469 answer sets contain:

```text
431 accepted as generated
38 human edited
0 pending
0 rejected
```

A single researcher served as the sole human reviewer for all 469 target and answer-set validations. The reviewer checked visual suitability, consistency with the retained UCA annotation, and whether both alternatives remained plausible but visibly incorrect. The UCA annotation, rather than the reviewer, defines the correct answer.

Because human edits are part of the final scientific input, exact regeneration of the approved answer sets from the generator alone is neither required nor expected.

## 9.5 Option-order control

A/B/C order is deterministic and fixed per target across all four temporal conditions and both evaluator models.

The final correct-option balance is:

```text
A = 157
B = 156
C = 156
```

# 10. Evaluated Vision-Language Models

The active evaluator cohort contains exactly two models.

## 10.1 Qwen3-VL-4B-Instruct

```text
model: Qwen/Qwen3-VL-4B-Instruct
revision: ebb281ec70b05090aa6165b016eac8ec08e71b17
precision: bfloat16
quantization: none
attention: flash_attention_2
```

This model represents the Qwen vision-language family at a size compatible with the target local GPU.

## 10.2 InternVL3.5-8B

```text
model: OpenGVLab/InternVL3_5-8B
revision: 9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79
precision: bfloat16
quantization: 8-bit
attention: flash_attention_2
```

This model provides a second architecture family and a larger evaluator under the same scientific intervention.

## 10.3 Cross-family purpose

The evaluator pair is intended to test whether the temporal-context pattern is broadly reproducible across two contemporary VLM families. TCE does not average them into a single model score.

# 11. Prompt and Inference Protocol

Each trial is a surveillance event-description multiple-choice question. The model is told that a target interval is present in the visible sequence and is shown options A, B, and C.

The required output is only one option letter:

```text
A
B
or
C
```

Inference is deterministic:

```text
do_sample = false
max_new_tokens = 8
```

A conservative parser accepts a bare option letter and a small set of syntactically explicit leading-answer forms. Ambiguous responses are marked invalid and scored incorrect rather than repaired by semantic interpretation.

Runtime failures remain runtime failures and are not converted into predictions.

# 12. Experimental Size

The full active study is:

```text
469 targets × 4 conditions × 2 evaluators = 3,752 model-trial observations
```

Each evaluator contributes:

```text
469 × 4 = 1,876 observations
```

The experimental unit for paired analysis is the retained source-video target.

# 13. Scoring

Primary outcome:

```text
multiple-choice accuracy
```

For a runtime-successful trial:

- valid parsed choice equal to the correct option → `1`;
- valid parsed choice not equal to the correct option → `0`;
- invalid parse → `0`.

Runtime failures are not silently treated as ordinary incorrect predictions; they block complete paired analysis until resolved under the study's failure policy.

# 14. Statistical Analysis

The analysis is performed separately for Qwen and InternVL using an estimation-first paired framework. The research-facing inferential summaries are point estimates and 95% bias-corrected and accelerated (BCa) bootstrap confidence intervals. These intervals are unadjusted for multiplicity; the active study does not use null-hypothesis significance tests, p-value thresholds, or multiplicity-adjusted significance labels.

## 14.1 Primary estimands

The primary outcome is condition accuracy for each of the four repeated conditions:

```text
ITE, CTX1, CTX2, CTX3
```

The four paired accuracy differences are:

```text
CTX1 - ITE
CTX2 - CTX1
CTX3 - CTX2
CTX3 - ITE
```

The first three contrasts quantify the marginal change as the visible bidirectional horizon expands by one second per side. `CTX3 - ITE` quantifies the total change across the evaluated context range.

For each contrast, report the accuracy difference and the descriptive target-level transition counts: incorrect→correct (`gain`) and correct→incorrect (`loss`).

## 14.2 Paired BCa confidence intervals

Use 10,000 deterministic BCa bootstrap resamples with seed 42 and a two-sided confidence level of 95%.

The resampling unit is the retained source-video target. Each bootstrap draw resamples target units with replacement while preserving the complete paired vector:

```text
(ITE_i, CTX1_i, CTX2_i, CTX3_i)
```

Condition-accuracy intervals are computed from the corresponding bootstrapped condition means. Paired-difference intervals are computed from the corresponding bootstrapped within-target accuracy differences. The BCa correction uses the bootstrap bias-correction term and the leave-one-target-out jackknife acceleration term.

BCa is used instead of a simple percentile interval because it adjusts interval endpoints for estimated bootstrap bias and acceleration/skewness. The implementation follows the standard BCa construction described by DiCiccio and Efron (1996), *Bootstrap Confidence Intervals*, Statistical Science, 11(3), 189–228, doi:10.1214/ss/1032280214.

## 14.3 Reporting rule

Report the point estimate together with its 95% BCa interval. Do not convert interval endpoints into binary “significant/non-significant” labels. Interpretation should focus on the direction, magnitude, uncertainty, and cross-model pattern of the estimated context effects.

## 14.4 Secondary summaries

Category-level and duration-stratified descriptive summaries may be reported if useful, but they are secondary and should not replace the main paired estimation analysis.

# 15. Interpretation Rules

Results should be phrased as evidence about model performance under controlled visibility of temporal context.

Appropriate language includes:

- “accuracy increased when 1 second of bidirectional context was added”;
- “the largest observed gain occurred when the first ±1 s of context was introduced”;
- “subsequent increments were small relative to their uncertainty”;
- “CTX3 improved accuracy relative to ITE for this benchmark.”

Avoid claims that the experiment establishes:

- causal understanding of criminal behavior;
- intent recognition;
- guilt or legal culpability;
- operational investigative reliability;
- general superiority of longer video inputs outside this design.

# 16. Why the Design Is Strong

The central strengths are:

1. **Human-grounded target judgments.** The correct event description is anchored in retained human annotations and reviewed answer sets.
2. **Paired cumulative manipulation.** The same target is re-evaluated as only the adjacent visible temporal horizon expands.
3. **Same-video continuity.** Context is natural adjacent footage rather than donor or synthetic context.
4. **Fixed answer-side variables.** Option text, order, correct answer, and prompt remain unchanged across conditions.
5. **Canonical model-independent frames.** The same selected native frames are presented to both evaluator families.
6. **Paired estimation.** Target-level contrasts and BCa confidence intervals preserve the repeated-measures structure and quantify effect magnitude directly.

# 17. Bidirectional-Context Limitation

The study adds context symmetrically before and after the target. It therefore cannot determine whether preceding context, following context, or their interaction is primarily responsible for any observed performance change.

That directional decomposition is a possible future study, not part of the active TCE design.

# 18. Computational Considerations as Scientific Safeguards

The fixed 4 fps design keeps the longest CTX3 inputs at roughly 30–40 canonical frames, which is compatible with the intended local hardware and avoids condition-specific frame dropping.

Before a full run, the largest canonical CTX3 input should be exercised for each evaluator. If a model cannot process the active canonical input, the failure should be reported and resolved without changing the scientific sampling rule for only that model.

# 19. Ethics and Responsible Use

UCF-Crime contains surveillance footage of anomalous and criminal events. TCE should be framed as a controlled benchmark study rather than as a deployment-ready criminal-justice system.

The study does not support autonomous enforcement, identification, guilt attribution, sentencing, or legal decision-making. Model outputs are benchmark responses to a constrained question format and may contain errors or biases.

Human oversight remains essential for any real-world interpretation of surveillance evidence.

# 20. Limitations

## Dataset scope

The study is limited to the retained UCF-Crime/UCA target set and may not generalize to other camera systems, environments, cultures, event taxonomies, or video qualities.

## Task format

Three-option multiple-choice accuracy is controlled and easy to score, but it does not measure open-ended narrative quality or complete scene understanding.

## Bidirectional context

Before/after contributions are not separated.

## Maximum horizon

The active design stops at 3 seconds on each side of the target. It does not establish what happens with much longer temporal histories.

## Fixed frame sampling

The study uses one fixed 4 fps sampling rule. It does not claim that 4 fps is universally optimal, and conclusions should remain tied to this operationalization.

## Model coverage

Only two evaluator families are included.

## Pretraining provenance

As with contemporary foundation models generally, complete provenance of all pretraining data may be unavailable, limiting claims about possible overlap with benchmark content.

## Distractor construction and review

The final alternatives are human-reviewed, but the multiple-choice formulation remains partly dependent on the quality and difficulty of those alternatives. Because one researcher conducted the final validation, inter-rater agreement cannot be assessed; future replication should include multiple independent reviewers.

## Operational interpretation

Benchmark accuracy is not equivalent to evidentiary reliability in a real investigation or legal process.

# 21. Main Paper Contributions

The paper should emphasize three contributions:

1. **A human-grounded paired temporal-context benchmark design** for surveillance event profiling, keeping the target judgment fixed while continuous same-video context expands.
2. **A cumulative temporal-horizon evaluation** across ITE, CTX1, CTX2, and CTX3 using one fixed canonical 4 fps frame-sampling rule.
3. **Cross-family evidence from two off-the-shelf VLM evaluators** under identical targets, prompts, answer sets, option order, and canonical frames.

# 22. AAIML Manuscript Guidance

## Final title

**Human-Grounded Evaluation of Temporal Context for Criminal Justice Event Profiling with Vision-Language Models**

## Recommended structure

A compact six-page paper can use:

1. Introduction and motivation
2. Related work and novelty boundary
3. TCE design and human-grounded task
4. Evaluators and statistical protocol
5. Main results
6. Discussion, limitations, ethics, and conclusion

## Primary methodology figure

The main figure should show one target event and the four nested conditions:

```text
ITE
CTX1 = target + 1s before/after
CTX2 = target + 2s before/after
CTX3 = target + 3s before/after
```

The caption should state that all conditions use the same target, answer set, option order, evaluator checkpoint, and source-time-anchored 4 fps frame rule.

## Main table

For each evaluator, report condition accuracy with 95% BCa confidence intervals plus the four planned paired accuracy differences, their 95% BCa intervals, and descriptive gain/loss transition counts.

## Writing style

Use “temporal context,” “visible temporal horizon,” “same-video adjacent footage,” and “paired target-level evaluation.” Avoid language implying that longer context is inherently better or that the benchmark measures legal truth.

# 23. Final Research Position

The active TCE study can be summarized as:

> **For each human-grounded surveillance target, TCE holds the event judgment and evaluation task fixed while continuously expanding the same-video temporal horizon from the isolated target to 1, 2, and 3 seconds of bidirectional context. One source-time-anchored 4 fps frame rule is used throughout, making temporal extent the experimental variable evaluated across two vision-language-model families.**
