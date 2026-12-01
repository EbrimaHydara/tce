# TCE Research Record

## Relevant or Distracting? Human-Grounded Evaluation of Temporal Context in VLM Crime-Event Understanding

**Framework:** Temporal Context Evaluation (**TCE**)  
**Target venue:** AAIML 2027  
**Paper type:** Full paper, target length **6 pages including references**  
**Document scope:** Research questions, scientific methodology, novelty, evaluation, interpretation, and manuscript guidance only.  

> **Purpose.** This document is the research authority for TCE. It intentionally excludes repository layout, source-code organization, CLI design, checkpoint storage, environment setup, execution commands, and implementation sequencing. Those concerns belong in `TCE-System.md`.

---

# 1. Research Position

TCE studies whether temporal context helps or distracts vision-language models (VLMs) when they must understand a short event in crime-surveillance footage.

The study uses human-authored temporal annotations from UCA, which annotates UCF-Crime videos. **Only anomalous/crime categories are included. Normal/non-crime videos are excluded from target selection, context construction, evaluation, and reported results.**

For each selected target event, denoted **t1**, the same VLM is tested under three paired conditions:

1. **Target Only (TO):** only `t1` is provided.
2. **Relevant Temporal Context (RTC):** genuine footage immediately before and after `t1` from the same source video is provided with the target.
3. **Irrelevant Temporal Context (ITC):** the same `t1` is surrounded by equally sized context taken from another anomalous/crime source video.

For every target, the answer set is fixed across all conditions:

- the original human-authored UCA annotation for `t1`;
- two controlled alternative-description distractors that remain close to the human annotation while containing one or a few visually incorrect or unsupported details.

The VLM must choose the description that **most accurately** describes the target event.

The central control is:

> **The target event, sampled target frames, answer options, option order, task wording, and evaluated model remain fixed. Only the temporal context changes.**

TCE is therefore a controlled evaluation study, not a new VLM architecture and not a general leaderboard.

---

# 2. Motivation

Short surveillance events are often ambiguous in isolation. Nearby footage may reveal the progression of an incident, clarify objects or actors, or establish what immediately preceded or followed an action. Human reviewers naturally inspect surrounding footage, but it is not established that current VLMs benefit from additional video in the same way.

More footage can have at least three effects: it can provide useful evidence, make no meaningful difference, or distract the model. A simple comparison between a short clip and a longer clip cannot isolate these possibilities because the longer input changes both context and input length.

TCE therefore compares **relevant** and **irrelevant** context while holding the target event and answer set fixed. This isolates whether the semantic relevance of surrounding footage matters rather than merely whether a model receives more frames.

---

# 3. Research Questions

## RQ1 — Human-grounded target understanding

> How accurately can general-purpose VLMs identify the human-authored description that most accurately matches a short target event from anomalous/crime surveillance footage?

RQ1 establishes the baseline competence of each evaluated model on the target-description discrimination task.

## RQ2 — Effect of context relevance

> How does relevant temporal context, compared with target-only and irrelevant temporal context, affect VLM understanding of the same target event?

RQ2 is the primary scientific question. The most important paired contrast is **RTC vs ITC**, because both conditions contain additional surrounding footage but differ in whether that footage belongs to the target event's real temporal neighborhood.

---

# 4. Scope and Non-Goals

## In scope

TCE focuses on:

- anomalous/crime UCF-Crime/UCA source videos only;
- one human-grounded target event per eligible source video;
- three paired conditions: TO, RTC, and ITC;
- fixed local temporal context immediately before and after the target;
- objective three-option description selection;
- two controlled alternative-description distractors;
- zero-shot deterministic evaluation of three open VLM families;
- paired accuracy analysis and statistical testing;
- practical interpretation of relevant versus distracting temporal evidence.

## Out of scope for the six-page paper

TCE does not primarily study:

- normal/non-crime surveillance videos;
- anomaly detection as a binary normal/abnormal task;
- temporal localization as a standalone task;
- unrestricted free-form caption generation;
- causal or intent inference beyond what is visually supported;
- previous-only versus future-only context as separate primary conditions;
- textual context supplied from neighboring annotations;
- training or fine-tuning the evaluated VLMs;
- a new VLM architecture;
- a large model leaderboard;
- the future context-gating mitigation system as an implemented contribution.

These may be considered in later work but should not dilute the six-page TCE study.

---

# 5. Novelty Boundary and Closest Work

The defensible novelty is **not** that TCE is the first work to use temporal context, the first to evaluate VLMs on surveillance video, or the first to use distractor descriptions.

The contribution is the **controlled relevant-versus-irrelevant temporal-context intervention** on a fixed human-grounded target judgment.

## UCVL

UCVL benchmarks large multimodal models on crime-surveillance video across tasks including anomaly classification, event description, anomaly description, temporal grounding, and multiple-choice questions. It establishes that VLM evaluation on crime surveillance is already an active area.

TCE differs by making context relevance itself the manipulated variable while keeping the target and answer set fixed.

## SurveillanceVQA-589K

SurveillanceVQA-589K provides a large surveillance video question-answer benchmark and evaluates multiple VLMs on contextual, temporal, causal, and detail-oriented understanding.

TCE is narrower and more controlled: it asks whether the same target judgment changes when genuine surrounding footage is replaced by irrelevant surrounding footage.

## Holmes-VAU

Holmes-VAU studies long-term video anomaly understanding at multiple granularities and demonstrates the importance of hierarchical temporal information for anomaly reasoning.

TCE does not propose a specialized anomaly-understanding architecture. It evaluates general-purpose VLMs under controlled context conditions.

## VALU — closest methodological competitor

VALU evaluates video anomaly temporal localization and understanding, including anomaly description choice with generated distractors. Therefore, **description-choice with altered distractors is not itself a novel TCE contribution**.

TCE must be differentiated by its paired TO/RTC/ITC protocol, especially the replacement of genuine local context with irrelevant raw-video context while keeping the target and candidate answers fixed.

## ConTra

ConTra shows that local neighboring clips can improve cross-modal clip-sentence retrieval. This establishes prior evidence that temporal neighbors can be useful in video-language tasks.

TCE asks a different question: whether modern VLMs distinguish useful local context from equally sized irrelevant context in crime-surveillance event understanding.

## StreamWatch

StreamWatch uses recent temporal information for streaming surveillance anomaly reasoning. It should be acknowledged as surveillance-specific temporal-context work.

TCE differs by performing a controlled intervention on **raw surrounding video**, with both genuine and deliberately irrelevant context around the exact same target.

## Safe novelty statement

> We study whether general-purpose VLMs distinguish useful from distracting temporal evidence in crime-surveillance video. Using human-authored UCA target descriptions, we hold each target event and candidate answer set fixed while replacing its genuine surrounding footage with context imported from another anomalous/crime source video. This controlled design isolates the effect of temporal-context relevance rather than simply measuring performance with longer video input.

Avoid absolute “first” claims unless a final literature search immediately before submission supports them.

---

# 6. Dataset and Target-Selection Methodology

## 6.1 Source dataset

TCE uses UCA annotations over UCF-Crime surveillance videos. The correct description for each target is grounded in the original human-authored UCA annotation.

The existing project source snapshot previously identified 8,347 annotated UCA events from 944 anomalous-category parent videos after normal-video paths were removed. These counts are useful planning figures; the final paper must report the counts produced by the finalized TCE dataset construction and validation process.

## 6.2 Anomalous/crime categories only

This is a fixed methodological constraint:

> **Only source videos belonging to anomalous/crime categories are eligible.**

Normal/non-crime source videos must not be used as targets or as ITC donors.

## 6.3 One target per source video

At most one target event is selected from each eligible parent video. This avoids overweighting videos that contain many UCA annotations and makes the source video the natural unit for paired analysis and bootstrap resampling.

## 6.4 Target eligibility

A target candidate must:

- belong to an anomalous/crime parent video;
- have a valid human-authored UCA description;
- have valid timestamps and decodable video;
- have sufficient footage before and after the target for the planned context window;
- visually match its UCA annotation after human inspection;
- be suitable for constructing two plausible alternative-description distractors.

A provisional target-duration range of **1.5–4.0 seconds** may be used to keep events compact and computationally manageable. If benchmarking or dataset inspection shows that this range excludes too much valid material, the final range should be revised before the benchmark is frozen and then reported transparently.

## 6.5 Candidate selection

Where multiple eligible UCA events exist in the same source video, selection should follow a deterministic, reproducible rule rather than choosing the most visually dramatic event after seeing model behavior.

Human inspection is used for quality control, not for optimizing expected model accuracy.

## 6.6 Dataset size

The final number of targets is **not fixed in advance**. A runtime/VRAM benchmark will be conducted before committing to the final sample size. Candidate scales include approximately 100, 300, or a larger/all-eligible validated set depending on measured throughput and time available.

The final paper must report the decision rule and final number used.

---

# 7. Temporal-Context Conditions

Let `t1_i` be the target event from source video `i`.

## 7.1 Target Only (TO)

```text
TO_i = [ t1_i ]
```

The model sees only the target event.

## 7.2 Relevant Temporal Context (RTC)

Let `t0_i` be a fixed-duration segment immediately before `t1_i`, and `t2_i` a fixed-duration segment immediately after it.

```text
RTC_i = [ t0_i ][ t1_i ][ t2_i ]
```

A current default is **3.0 seconds before + 3.0 seconds after**. The final value must be frozen before the full experiment.

RTC context is always genuine footage from the same parent video.

## 7.3 Irrelevant Temporal Context (ITC)

ITC keeps the target `t1_i` but replaces its before/after footage with context taken from another eligible anomalous/crime source video `j`:

```text
ITC_i = [ t0_j ][ t1_i ][ t2_j ]
```

The donor must never be the same parent video as the target.

## 7.4 Deterministic ITC assignment

Eligible source videos are placed in a deterministic seeded permutation. Each target receives context from the next source video in that permutation, with cyclic wraparound at the end.

This gives every target one donor and, under a one-to-one cyclic assignment, uses every donor once. The fixed seed and final assignments must be preserved as part of the benchmark provenance.

## 7.5 Why fixed windows are used

RTC is defined by direct footage immediately before and after the target, not by “neighboring UCA annotations.” UCA annotation intervals can overlap and vary in duration. Fixed windows produce a cleaner experimental manipulation and matched context lengths between RTC and ITC.

---

# 8. Frame-Control Methodology

Frame control is essential. If each model independently samples from the complete TO/RTC/ITC videos, longer context conditions may reduce the density of target frames and create an apparent “context effect” that is actually a sampling artifact.

The scientific frame set should therefore be defined before model-specific preprocessing.

A current planned allocation is:

```text
TO:   16 target frames
RTC:   8 relevant-before + 16 target + 8 relevant-after = 32 frames
ITC:   8 irrelevant-before + 16 target + 8 irrelevant-after = 32 frames
```

The exact sampled target frames for `t1_i` must be identical across TO, RTC, and ITC. Context-frame counts must be matched between RTC and ITC.

Frames should be uniformly sampled at deterministic timestamps/indices. The **frame-selection metadata must be persisted**, but the extracted frame image files do not need to be stored permanently.

If benchmarking requires changing the frame budget, the change must occur before the final experimental configuration is frozen.

---

# 9. Human-Grounded Exam Construction

Each target has exactly three candidate descriptions.

## 9.1 Correct answer

The correct answer is the untouched original UCA human annotation associated with `t1`.

## 9.2 Controlled alternative-description distractors

Each target has two model-assisted distractors. A distractor should describe broadly the same scene/event context and remain similar in style and level of detail to the human annotation, but it must contain at least one visually incorrect or unsupported detail. The generator may make one or a few related visible changes and may paraphrase naturally; exact lexical editing is not required.

Useful changes may involve:

- actors or actor attributes;
- objects;
- visible actions;
- quantities;
- directions or locations;
- visible outcomes or consequences.

The two distractors must be distinct from the original and from each other. They should remain plausible enough that the VLM must inspect the target footage rather than exploit obviously broken language.

## 9.3 Relaxed generation strategy

Mistral drafts the two alternative sentences directly. TCE performs only basic structural checks: both outputs must be present, different from the original, and different from each other. TCE does **not** require exact span replacement, one-word edits, token-count equality, or a fixed insertion/omission error type.

This deliberately shifts semantic quality control to the human-grounding stage instead of encoding fragile lexical rules in software. The same approved answer set is then reused unchanged across TO, RTC, and ITC, so target-specific distractor difficulty is held constant within the paired context comparison.

## 9.4 Distractor generator

The planned generator is:

```text
mistralai/Mistral-7B-Instruct-v0.3
```

Mistral is deliberately outside the three model families being evaluated. This reduces concern that an evaluated model family generated its own exam material.

Generation is deterministic and structured. The model returns two candidate alternative descriptions; it does **not** determine the final benchmark truth.

## 9.5 Human validation

Every final target and its answer set must be inspected so that:

- the original annotation remains the best description of the target;
- both distractors are grammatical and plausible;
- each distractor contains at least one visually incorrect or unsupported detail;
- each distractor remains sufficiently close to the original event/context to be a meaningful competitor;
- neither distractor accidentally becomes correct or more accurate than the original;
- distractors do not depend on audio/speech content, private thoughts, motives, intent, causality, or unseen/off-screen information;
- the target itself is appropriate for the anomalous/crime-only study.

The benchmark is therefore **human-grounded**, even though a text model assists distractor drafting.

## 9.6 Option-order control

The correct A/B/C position should be balanced across targets. The exact option order for a target must remain fixed across TO, RTC, ITC and across all evaluated models.

---

# 10. Evaluated VLMs

Three model families are sufficient for the six-page paper because the contribution is the controlled context experiment rather than leaderboard breadth.

## M1 — Qwen

```text
Qwen/Qwen2.5-VL-7B-Instruct-AWQ
```

A strong 7B-class open VLM, evaluated using the same fixed target/context frames as all other models.

## M2 — InternVL

```text
OpenGVLab/InternVL2_5-2B
```

A smaller model from a different multimodal family, useful for checking whether context effects persist at a lower parameter scale.

## M3 — LLaVA

```text
lmms-lab/LLaVA-NeXT-Video-7B-32K
```

A third distinct video-capable family. Quantized loading may be used to fit the available GPU, but the precision/quantization configuration for each model must remain fixed across all three conditions.

## Why these three

The selected set provides cross-family evidence while remaining feasible on a single 16 GB GPU. TCE does not require proprietary-model evaluation to answer its primary research question.

---

# 11. Prompt and Inference Protocol

The instruction must explicitly focus the model on the target interval rather than asking it to describe the whole contextual sequence.

Recommended task wording:

```text
You are evaluating a target event in surveillance footage.

Choose the option that most accurately describes the TARGET event.
The footage before and after the target, if present, is context only.

Target interval: {target_start_in_input:.2f}s to {target_end_in_input:.2f}s

A. {option_a}
B. {option_b}
C. {option_c}

Respond with only A, B, or C.
```

For TO, the target begins at the start of the input. For RTC and ITC, the target begins after the fixed before-context duration.

Inference rules:

- zero-shot evaluation;
- deterministic decoding;
- no conversational history between trials;
- one target/question per inference instance;
- identical option order for the same target across conditions/models;
- raw outputs preserved before parsing;
- invalid or unparsable responses counted and reported rather than silently repaired.

---

# 12. Experimental Design

For `N` validated targets and three evaluated VLMs:

```text
N targets × 3 conditions × 3 models = 9N inference trials
```

Examples:

- 100 targets → 900 trials;
- 300 targets → 2,700 trials.

The final `N` will be chosen after the benchmark measures actual runtime and memory behavior on the development machine.

The design is fully paired: every retained target is evaluated under TO, RTC, and ITC for each model.

---

# 13. Metrics and Statistical Analysis

## 13.1 Primary metric — accuracy

For each model and condition:

```text
Accuracy = correct target-description selections / total evaluated targets
```

Invalid outputs should be reported separately and treated consistently according to the predefined scoring rule.

## 13.2 Context deltas

Report at least:

```text
ΔRTC-TO  = Accuracy(RTC) - Accuracy(TO)
ΔITC-TO  = Accuracy(ITC) - Accuracy(TO)
ΔRTC-ITC = Accuracy(RTC) - Accuracy(ITC)
```

`ΔRTC-ITC` is the most direct measure of context relevance because RTC and ITC both add context while differing in whether that context is genuinely related to the target.

## 13.3 Confidence intervals

Use source-video bootstrap confidence intervals with a planned **10,000 resamples**. Because one target is retained per source video, the target/source-video unit remains straightforward.

## 13.4 Paired significance tests

Within each model:

1. use **Cochran's Q** across TO, RTC, and ITC to test for an overall condition effect;
2. if appropriate, use pairwise **McNemar tests** for paired binary outcomes;
3. apply **Holm correction** to the pairwise comparisons.

The paper should report effect sizes/deltas and confidence intervals alongside p-values.

---

# 14. Optional Secondary Analysis

Only include a compact secondary analysis if space permits and it does not weaken the main story. Possible analyses include:

- accuracy by crime/anomaly category;
- performance versus target duration;
- performance versus annotation length;
- cases where RTC changes a TO error to correct;
- cases where ITC changes a TO/RTC correct answer to an error.

Do not expand the main paper into a broad error-taxonomy study.

---

# 15. Interpretation of Possible Outcomes

The study is useful regardless of whether RTC improves accuracy.

## RTC > TO and RTC > ITC

Relevant context provides useful evidence beyond the target alone, and models distinguish genuine temporal context from irrelevant context.

## RTC ≈ TO but RTC > ITC

Relevant context may not add much beyond a sufficiently clear target, but irrelevant context is measurably distracting.

## RTC > TO but RTC ≈ ITC

Additional footage may help through generic cues or increased visual evidence rather than because the model distinguishes contextual relevance.

## ITC < TO while RTC ≈ TO

The strongest finding becomes robustness: irrelevant context can actively damage target understanding even when relevant context offers little benefit.

## RTC < TO

Even genuine context may distract the model or dilute target attention. This would directly motivate relevance gating or target-focused context mechanisms.

## TO ≈ RTC ≈ ITC

Current models may be largely insensitive to the supplied local context under this task, suggesting that simply increasing video context is not enough to improve event understanding.

Non-significance must not be described as proof of no effect.

---

# 16. Main Paper Contributions

The manuscript should use approximately three contributions:

1. **Controlled temporal-context evaluation.** A paired protocol comparing target-only, relevant temporal context, and irrelevant temporal context while holding the target event and answer set fixed.
2. **Human-grounded crime-surveillance benchmark construction.** Original UCA target descriptions serve as the correct answers while two plausible controlled alternative descriptions create detail-discrimination trials.
3. **Cross-family empirical evidence and deployment guidance.** Three open VLM families reveal whether surrounding footage helps, has no effect, or distracts target-event understanding.

Do not claim that generated distractor descriptions themselves are novel.

---

# 17. Practical Contribution and Future Mitigation

The practical question is not merely “which model scored highest?” It is whether surrounding footage should be supplied to VLM-assisted surveillance systems without first establishing its relevance.

Possible deployment implications are:

- if RTC consistently helps, nearby footage should be retained rather than aggressively trimming events;
- if ITC hurts, systems need context filtering before inference;
- if RTC and ITC behave similarly, models may not reliably distinguish relevant from irrelevant temporal evidence;
- if RTC does not help, simply giving the model longer video is insufficient.

A natural future mitigation system is a **context-relevance gate** that scores candidate before/after segments relative to the target and passes only useful context to the main VLM. Such a system could choose past context, future context, both, or no context. This is future work, not part of the current TCE contribution.

---

# 18. Threats to Validity and Limitations

## Dataset scope

The study is restricted to anomalous/crime UCF-Crime/UCA surveillance videos. Results may not generalize to other surveillance domains, camera systems, environments, or event taxonomies.

## Annotation quality

UCA provides human temporal descriptions, but boundaries and sentence detail may be imperfect. Human validation of the final target set mitigates but does not eliminate this limitation.

## Distractor construction

Controlled alternative-description distractors are artificial candidates. Their difficulty and degree of rewriting may vary across targets, so final answer sets require human review. Because each target uses the identical approved answer set across TO, RTC, and ITC, this target-specific difficulty is held constant within the paired context comparison.

## Context-window definition

A fixed local window captures immediate temporal context but not necessarily long-range causal context.

## Model coverage

Three open VLM families provide cross-family evidence but do not represent all current models, especially proprietary systems.

## Quantization

Resource constraints may require quantized inference for 7B models. Each model's precision setting must remain constant across conditions, and the results should not be presented as full-precision leaderboard scores.

## Crime-event terminology

All parent videos come from anomalous/crime categories, but an individual annotated segment may not itself depict the central anomalous act. If the manuscript states that every `t1` is itself a crime/anomaly event, the human-validation criterion must explicitly verify that property. Otherwise use careful wording such as **target events from anomalous/crime surveillance videos**.

---

# 19. Ethics and Responsible Use

TCE evaluates machine understanding of research surveillance footage. The study does not attempt to identify real individuals, infer protected attributes, or make autonomous legal judgments.

VLM outputs should not be treated as evidence of guilt, intent, or identity. Practical implications should be framed around assisting video review and system design rather than replacing human forensic judgment.

---

# 20. Manuscript Plan for AAIML

## Draft abstract template

> Short surveillance events are often interpreted within the footage that surrounds them, yet it remains unclear whether current vision-language models (VLMs) benefit from temporally relevant context or are distracted by additional video. We introduce Temporal Context Evaluation (TCE), a controlled human-grounded study using UCA annotations of anomalous UCF-Crime surveillance videos. For each target event, VLMs select the description that most accurately matches the target from the original human-authored annotation and two minimally altered distractors. We evaluate each target under three paired conditions: target only, relevant temporal context from the same source video, and irrelevant temporal context imported from another anomalous/crime source video. The target frames and answer options remain fixed across conditions, allowing the effect of context relevance to be isolated. We evaluate three open VLM families and report paired accuracy differences and statistical tests. [RESULT SENTENCES]. Our findings show [PRACTICAL INTERPRETATION], providing evidence for how temporal context should be selected when VLMs are used to interpret short surveillance events.

## Six-page structure

### 1. Introduction — ~0.6 page

Cover short-event ambiguity, why surrounding surveillance footage matters, risk of distraction, the controlled research gap, two RQs, and three contributions.

### 2. Related Work — ~0.6 page

Prioritize UCA, UCVL, SurveillanceVQA-589K, Holmes-VAU, VALU, ConTra, and StreamWatch. VALU should receive the clearest methodological differentiation.

### 3. TCE Method — ~1.4 pages

Include source-video pool, target selection, anomalous-only rule, TO/RTC/ITC, ITC donor assignment, frame control, distractor construction, and one methodology figure.

### 4. Experimental Setup — ~0.7 page

Include the three VLMs, distractor generator, hardware/precision as appropriate, zero-shot deterministic inference, prompt, metrics, and statistics.

### 5. Results and Discussion — ~1.5 pages

Include the main accuracy table, paired context deltas, significance/CI results, and one compact secondary analysis if useful.

### 6. Limitations, Practical Implications, Conclusion — ~0.4 page

State dataset/model/context limitations, practical guidance, and context-relevance gating as future work.

### References — ~0.8 page

Keep citations tightly relevant.

---

# 21. Recommended Paper Figures and Tables

## Figure 1 — TCE protocol

The primary methodology figure should visually show:

```text
TO:   [ t1_i ]
RTC:  [ t0_i ][ t1_i ][ t2_i ]
ITC:  [ t0_j ][ t1_i ][ t2_j ]
```

The same three answer options should appear beside all conditions. The figure should make it immediately clear that the target is fixed while context changes.

## Table 1 — Dataset/model setup

Potential columns:

```text
Validated targets | Crime categories | Context length | Models | Target frames | Context frames
```

## Table 2 — Main results

| Model | TO Acc. | RTC Acc. | ITC Acc. | ΔRTC-TO | ΔRTC-ITC |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-VL-7B | | | | | |
| InternVL2.5-2B | | | | | |
| LLaVA-NeXT-Video-7B-32K | | | | | |

Mark statistically significant paired differences compactly.

---

# 22. Results-Writing Rules

Use neutral language such as:

- “RTC increased accuracy by …”
- “RTC did not significantly differ from …”
- “ITC reduced accuracy relative to …”
- “The model remained insensitive to context relevance …”

Avoid:

- “as expected” unless the hypothesis was formally preregistered;
- causal claims beyond the controlled input manipulation;
- interpreting non-significance as proof of equivalence;
- claiming operational forensic reliability from one benchmark.

---

# 23. Terminology

Use consistently:

- **target event** = `t1`;
- **Target Only (TO)**;
- **Relevant Temporal Context (RTC)**;
- **Irrelevant Temporal Context (ITC)**;
- **context donor** = source video supplying `t0_j` and `t2_j` for ITC;
- **human-grounded description** = original UCA annotation;
- **controlled alternative-description distractor**;
- **context relevance effect** = RTC–ITC difference.

Avoid switching among “shuffled context,” “fake context,” “false context,” and “irrelevant context.” The formal term is **Irrelevant Temporal Context (ITC)**. “Shuffled” may describe the construction procedure but not the condition name.

---

# 24. Research Decisions to Freeze Before Full Experiment

The following must be finalized before the full inference run:

```text
Paper title:
Relevant or Distracting? Human-Grounded Evaluation of Temporal Context in VLM Crime-Event Understanding

Framework:
TCE — Temporal Context Evaluation

Research questions:
2

Dataset scope:
anomalous/crime categories only

Conditions:
TO, RTC, ITC

Targets per source video:
1

Context duration:
current default 3.0 s before + 3.0 s after

Target duration:
current default 1.5–4.0 s; revise only before freeze if benchmarking/data inspection justifies it

Target count:
to be chosen after runtime/VRAM benchmark

ITC assignment:
seeded random permutation + cyclic shift by one

Global seed:
42 unless deliberately revised before freeze

Answer options:
original UCA + two controlled alternative descriptions

Distractor generator:
mistralai/Mistral-7B-Instruct-v0.3

Correct-option wording:
most accurately describes the target event

Frame plan:
current default 16 target + 8 before + 8 after for context conditions

Phase-13 final target count:
469 approved targets

Evaluated models:
Qwen/Qwen2.5-VL-7B-Instruct-AWQ
OpenGVLab/InternVL2_5-2B
lmms-lab/LLaVA-NeXT-Video-7B-32K

Model training:
none

Primary metric:
accuracy

Primary context comparison:
RTC vs ITC

Statistical tests:
Cochran Q + pairwise McNemar with Holm correction

Confidence intervals:
source-video bootstrap, 10,000 resamples
```

---

# 25. Research/Submission Checklist

## Research

- [ ] final literature search completed immediately before submission;
- [ ] novelty claim checked carefully against VALU, StreamWatch, and other new work;
- [ ] anomalous/crime-only source pool confirmed;
- [ ] final target-selection rules frozen;
- [ ] all target annotations human validated;
- [ ] RTC/ITC constructions validated;
- [ ] distractors human validated;
- [ ] runtime benchmark completed and final target count justified;
- [ ] full inference complete;
- [ ] paired statistics complete;
- [ ] representative failure cases inspected.

## Manuscript

- [ ] two RQs only;
- [ ] approximately three contributions;
- [ ] no claim that description-choice itself is novel;
- [ ] RTC-vs-ITC contrast emphasized;
- [ ] target-frame control explained;
- [ ] anomalous/crime-only rule stated clearly;
- [ ] practical “and now what?” included;
- [ ] limitations explicit;
- [ ] context-relevance gate framed as future work;
- [ ] paper fits six pages including references.

---

# 26. References and Core Sources

Use formal published versions where available. arXiv/project references are acceptable when no archival version exists; replace them if a peer-reviewed version becomes available before submission.

## Dataset, surveillance, anomaly-understanding, and temporal-context references

1. Sultani, W., Chen, C., and Shah, M. **Real-world Anomaly Detection in Surveillance Videos.** CVPR, 2018. (UCF-Crime.)
2. Yuan, T. et al. **Towards Surveillance Video-and-Language Understanding: New Dataset, Baselines, and Challenges.** CVPR, 2024. (UCA.)
3. Fragomeni, A., Wray, M., and Damen, D. **ConTra: (Con)text (Tra)nsformer for Cross-Modal Video Retrieval.** ACCV, 2022.
4. Chen, H. et al. **UCVL: A Benchmark for Crime Surveillance Video Analysis with Large Models.** 2025.
5. Zhang, H. et al. **Holmes-VAU: Towards Long-term Video Anomaly Understanding at Any Granularity.** CVPR, 2025.
6. Liu, B. et al. **SurveillanceVQA-589K: A Benchmark for Comprehensive Surveillance Video-Language Understanding with Large Models.** 2025.
7. He, Y. et al. **VALU: A Benchmark for Video Anomaly Temporal Localization and Understanding at Multiple Semantic Levels.** ACL, 2026.
8. Wang, Z., Wu, H., Tong, J., and Shen, X. **StreamWatch: Decoupled streaming video understanding for interpretable surveillance anomaly detection.** *Knowledge-Based Systems*, 353, Article 117173, 2026.

## Evaluated-model and generator references

9. Bai, S. et al. **Qwen2.5-VL Technical Report.** arXiv:2502.13923, 2025.
10. Chen, Z. et al. **Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling.** arXiv:2412.05271, 2024. (InternVL2.5.)
11. Zhang, Y. et al. **LLaVA-NeXT: A Strong Zero-shot Video Understanding Model.** 2024 project/technical reference.
12. Zhang, Y. et al. **Video Instruction Tuning With Synthetic Data.** arXiv:2410.02713, 2024. (LLaVA-Video background.)
13. Jiang, A. Q. et al. **Mistral 7B.** arXiv:2310.06825, 2023.

### Citation priority for a six-page paper

If reference space becomes tight, prioritize UCF-Crime, UCA, UCVL, SurveillanceVQA-589K, Holmes-VAU, VALU, ConTra, StreamWatch, and the model-family references for the actually evaluated models. Cite Mistral if the distractor-generation procedure is described with the model name in the manuscript.

---

# 27. Final Research Position

TCE should remain a **controlled evaluation paper**.

> A short event from anomalous/crime surveillance footage is evaluated in isolation, with its genuine temporal neighbors, and with equally sized but irrelevant temporal neighbors. By keeping the target frames and human-grounded answer choices fixed, TCE tests whether VLMs actually exploit temporally relevant evidence or are merely affected by additional video input.

The paper succeeds whether relevant context helps, fails to help, or distracts the model, because each outcome provides actionable evidence about how temporal context should be handled in VLM-assisted surveillance analysis.
