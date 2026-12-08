# AAIML Paper Upgrades — V3 Section-by-Section Manuscript Revision Guide

**Purpose:** Authoritative workflow and scientific-integration guide for upgrading the AAIML V2 manuscript to V3 using the completed TCE repository as the study/evidence authority.

**Paper:** *Human-Grounded Evaluation of Temporal Context for Criminal Justice Event Profiling with Vision-Language Models*

**Target version:** V3

**Final artifact names:**

- `AAIML-Draft-V3-LaTeX.zip`
- `AAIML-Draft-V3.docx`
- `AAIML-Draft-V3.pdf`

The V3 revision must be developed **section by section through explicit user review and approval**. Do not perform another one-pass manuscript rewrite.

Direct user instructions in the active session override this guide if a conflict arises.

---

## 1. Files to upload for the V3 paper-upgrade session

Upload together:

1. the latest executed `tce.zip` repository, containing this updated `docs/AAIML-Paper-Upgrades.md` and the completed main study, controls, diagnostics, and figure assets;
2. the latest AAIML V2 LaTeX package;
3. the latest AAIML V2 Word `.docx` manuscript; and
4. the latest AAIML V2 PDF manuscript.

A Markdown manuscript is **not** part of the V3 workflow and must not be requested, created, synchronized, or returned as a paper artifact.

The V2 files are the manuscript starting point. The executed TCE repository is the scientific/evidentiary authority.

---

## 2. Authority hierarchy

Use the following hierarchy whenever sources differ or wording is uncertain.

### 2.1 Scientific and numerical truth

The executed repository is authoritative for:

- target metadata and study population;
- condition construction and canonical frame sampling;
- answer sets and human-review metadata;
- evaluator implementation and actual input semantics;
- frozen main-study predictions, scores, and statistics;
- frame-matched-control results;
- text-only-control results;
- diagnostic analyses;
- manuscript figure assets produced by the repository.

Read the actual files rather than relying on chat memory.

### 2.2 Scientific interpretation and design context

Use:

- `docs/TCE-Research.md` for the scientific study definition, research questions, scope, interpretation boundaries, and contribution framing;
- `docs/TCE-System.md` for implementation details that are scientifically relevant to what the evaluators actually received;
- `docs/TCE-Upgrades.md` for the rationale and specification of the frame-matched control, text-only control, and cross-study diagnostics.

If an older prose statement in these documents conflicts with an executed result or implemented behavior, use the executed repository output/code for the factual claim and revise the prose accordingly.

### 2.3 Manuscript baseline

Use the V2 LaTeX source as the primary textual/layout baseline. Use the V2 PDF to inspect the rendered six-page IEEE layout and the V2 Word file as the existing single-column manuscript counterpart.

Do not copy values from prior chat messages when they can be read from the uploaded files.

---

## 3. Phase 0 — consolidate the study truth before rewriting any section

Before proposing manuscript prose, inspect the full TCE repository and create a compact working **Study Truth Sheet** in the chat. This is a working analysis aid, not a paper artifact.

At minimum, consolidate and verify:

1. study population and target eligibility;
2. human-grounded answer construction and review;
3. ITE/CTX1/CTX2/CTX3 intervention definitions;
4. canonical 4 fps sampling and frame-count behavior;
5. evaluator models and model-specific input/timing semantics;
6. deterministic inference, parsing, and scoring;
7. paired BCa estimation procedure;
8. frozen main results;
9. frame-matched-control method and results;
10. text-only-control method and results;
11. transition, McNemar, duration, relative-expansion, and nonconforming diagnostics;
12. current repository figure assets and which V2 assets are stale;
13. limitations that remain after the new controls;
14. claims that the evidence now supports more strongly than V2 states.

Do not begin rewriting the Methodology until this truth consolidation is complete enough to prevent contradictions between sections.

---

## 4. Current executed TCE truth snapshot to verify in the new session

The following values were present in the executed repository used to write this guide. Re-read and verify them from the newly uploaded `tce.zip`; do not treat this section as a substitute for inspecting the repository.

### 4.1 Main study design

- 469 retained human-grounded targets from 469 distinct source videos;
- 13 anomalous/crime categories;
- target duration eligibility: 1.5–4.0 s;
- at least 3 s of source footage available before and after each retained target;
- conditions: ITE, CTX1 (±1 s), CTX2 (±2 s), CTX3 (±3 s);
- fixed source-time-anchored 4 fps canonical sampling in the frozen main study;
- evaluators: Qwen3-VL-4B-Instruct and InternVL3.5-8B;
- 469 × 4 × 2 = 3,752 main model-trial observations;
- correct-option positions: A=157, B=156, C=156;
- answer-set review: 431 accepted as generated and 38 edited by one researcher;
- primary paired analysis: 10,000 target-level BCa bootstrap resamples, 95% intervals, seed 42;
- all runtime inference calls in the frozen main result file completed successfully;
- 19 successful but nonconforming main responses, all from Qwen3-VL, retained and scored incorrect.

### 4.2 Frozen main accuracies and paired effects

| Model | ITE | CTX1 | CTX2 | CTX3 |
|---|---:|---:|---:|---:|
| InternVL3.5 | 67.38% | 70.58% | 71.22% | 71.86% |
| Qwen3-VL | 66.10% | 69.08% | 69.51% | 69.08% |

| Model | Contrast | Difference | 95% BCa CI | Wrong→Right | Right→Wrong |
|---|---|---:|---:|---:|---:|
| InternVL3.5 | CTX1−ITE | +3.20 pp | [+0.21, +6.61] | 38 | 23 |
| InternVL3.5 | CTX2−CTX1 | +0.64 pp | [−1.92, +3.41] | 22 | 19 |
| InternVL3.5 | CTX3−CTX2 | +0.64 pp | [−1.92, +3.41] | 23 | 20 |
| InternVL3.5 | CTX3−ITE | +4.48 pp | [+0.64, +8.74] | 58 | 37 |
| Qwen3-VL | CTX1−ITE | +2.99 pp | [+0.43, +5.54] | 27 | 13 |
| Qwen3-VL | CTX2−CTX1 | +0.43 pp | [−1.92, +2.77] | 17 | 15 |
| Qwen3-VL | CTX3−CTX2 | −0.43 pp | [−2.35, +1.49] | 10 | 12 |
| Qwen3-VL | CTX3−ITE | +2.99 pp | [−0.21, +6.18] | 37 | 23 |

The core empirical finding is positive and should be stated directly: **adding the first ±1 s of continuous same-video context increased accuracy by about three percentage points for both evaluated models; later one-second increments produced much smaller net changes with intervals spanning zero.**

### 4.3 Frame-matched ITE control

The frame-matched control uses only the original target interval `[ts, te)` but samples it densely enough to match that target's frozen CTX1 canonical frame count. It is a separate post-hoc control, not a fifth primary condition.

| Model | ITE | Frame-matched ITE | CTX1 | FM−ITE (95% BCa CI) | CTX1−FM (95% BCa CI) |
|---|---:|---:|---:|---:|---:|
| Qwen3-VL | 66.10% | 68.02% | 69.08% | +1.92 pp [−0.64, +4.26] | +1.07 pp [−1.71, +3.84] |
| InternVL3.5 | 67.38% | 66.31% | 70.58% | −1.07 pp [−4.05, +1.92] | +4.26 pp [+0.85, +7.89] |

Current evidence does **not** support a single identical decomposition for both models. For InternVL3.5, denser target-only sampling did not reproduce the CTX1 gain and CTX1 remained higher than the frame-matched control. For Qwen3-VL, the frame-matched value lay numerically between ITE and CTX1 and both paired control intervals included zero. The manuscript should therefore say that additional frame count alone does not consistently explain the CTX1 improvement across the two evaluators, while avoiding a stronger universal causal claim.

Frame-matched nonconforming responses in the executed repository: Qwen3-VL 7/469; InternVL3.5 0/469.

### 4.4 Text-only answer-choice control

The text-only control supplies only the A/B/C answer strings and no video, image tokens, source metadata, category, or target-time sentence.

| Model | Text-only accuracy | 95% BCa CI | ITE−Text-only | 95% BCa CI |
|---|---:|---:|---:|---:|
| Qwen3-VL | 39.23% | [34.75, 43.71] | +26.87 pp | [+21.32, +32.20] |
| InternVL3.5 | 47.76% | [43.28, 52.24] | +19.62 pp | [+14.07, +25.37] |

Both models performed above the nominal three-choice chance level from answer wording alone, especially InternVL3.5. The paper should acknowledge exploitable answer-choice structure while also stating that visual ITE performance was substantially higher for both models. The control probes linguistic choice cues in this MCQ task; it does not validate or invalidate open-ended video understanding.

Text-only nonconforming responses: 0 for both models.

### 4.5 Transition and sensitivity diagnostics

Adjacent-condition transition counts:

- Qwen3-VL: ITE→CTX1 27 wrong→right / 13 right→wrong; CTX1→CTX2 17/15; CTX2→CTX3 10/12.
- InternVL3.5: ITE→CTX1 38/23; CTX1→CTX2 22/19; CTX2→CTX3 23/20.

The later steps have small net changes but still contain target-level movement in both directions. Do not equate a near-zero net increment with no changed judgments.

Exact two-sided McNemar sensitivity values in the executed diagnostics:

- Qwen3-VL: ITE→CTX1 `p=0.038477`, CTX1→CTX2 `p=0.860050`, CTX2→CTX3 `p=0.831812`;
- InternVL3.5: ITE→CTX1 `p=0.072177`, CTX1→CTX2 `p=0.755229`, CTX2→CTX3 `p=0.760792`.

BCa estimation remains the primary analysis. McNemar is only a sensitivity/diagnostic check and must not replace the effect-size narrative with binary significance language.

For Qwen3-VL, 3 of the 27 ITE→CTX1 wrong→right transitions began from successful but nonconforming ITE outputs.

### 4.6 Relative temporal expansion

Mean visible durations in the executed diagnostics:

- ITE: 2.915 s;
- CTX1: 4.915 s, +68.6% relative to ITE;
- CTX2: 6.915 s, +40.7% relative to CTX1;
- CTX3: 8.915 s, +28.9% relative to CTX2.

The first increment is therefore also the largest relative expansion of visible duration. This is a plausible explanatory factor, not an identified causal mechanism.

### 4.7 Duration diagnostics

The existing ≤2 s / >2 s Table V values are independently reproduced by the diagnostics, including the Qwen3-VL >2 s CTX1−ITE upper BCa endpoint of +6.84 pp.

The actual median target duration is 3 s. The repository also contains an exploratory ≤3 s / >3 s split. Use it only if it improves the paper's interpretation enough to justify the space; do not add it mechanically.

### 4.8 Timing/input semantics

The implemented evaluators do not receive identical temporal metadata:

- Qwen3-VL main study receives the ordered canonical video frames with 4 fps metadata and the prompt's target interval in input-relative seconds; no explicit per-frame timestamps are supplied.
- InternVL3.5 receives ordered numbered image frames plus the same text prompt, but the adapter does not pass FPS or per-frame timestamps to `model.chat`.
- In the frame-matched Qwen control, model-input FPS is adjusted to preserve the target-duration semantics of the denser target-only frame sequence.
- Frame-matched InternVL receives denser ordered target-only frames without adding FPS/timestamp information that it did not receive in the main study.

Do not imply that InternVL can map the prompt's target-time values to exact frame indices from explicit FPS/timestamp metadata.

### 4.9 Current figure-asset audit

In the repository state used for this guide:

- the V2 methodology figure asset matches `designer/diagrams/tce-method.pdf`;
- the V2 `fig_accuracy.pdf` is not byte-identical to the latest repository `experiments/results/figures/fig_accuracy.pdf`.

V3 must use the latest repository-produced accuracy figure unless a later approved redesign supersedes it.

---

## 5. Supervisor guidance — claim posture for V3

The governing writing rule is:

> **Neither overclaim nor over-defend—draw the exact line where the findings hold.**

Scientific honesty requires limitations, but limitations must define the boundary of the contribution rather than erase it.

Accordingly:

- Abstract and Conclusion must clearly state what the evidence **does support**;
- the approximately three-point CTX1 improvement for both models should be stated directly;
- the frame-matched and text-only controls should sharpen, not obscure, the interpretation;
- broader generalizability, deployment, forensic, causal, and universality caveats belong primarily in Limitations;
- do not end the Abstract or Conclusion with a sentence whose dominant function is to withdraw the paper's contribution.

The paper must remain calibrated: do not claim that ±1 s is universally optimal, that temporal context is always beneficial, that the control proves a single causal mechanism, or that benchmark accuracy establishes forensic reliability.

---

## 6. Adopted V3 section order

Use this order unless the user explicitly changes it:

1. **Methodology**
2. **Results and Discussion**
3. **Limitations, Ethics, and Future Work**
4. **Conclusion**
5. **Related Work**
6. **Introduction**
7. **Abstract and Index Terms**
8. **References**
9. **Final cross-section integration, layout, and QA**

This order is deliberate. It establishes the factual experimental core first, then fixes interpretation boundaries, then writes the conclusion and broader framing from the settled evidence. The Abstract is written only after the full paper's claims are stable. References are maintained during the process but receive a dedicated final verification pass at the end.

---

## 7. Mandatory section-by-section approval workflow

For **every** manuscript section, use the following cycle. Do not skip directly to adoption.

### Stage A — show the existing V2 content

First provide the current manuscript section exactly enough for review:

- section/subsection text;
- equations when present;
- figure/table callouts;
- figure/table captions;
- table contents/values relevant to the section;
- citations/reference numbers used in that section.

Use the V2 LaTeX source as the textual baseline and the V2 PDF to understand rendered placement. Do not paraphrase the old prose when the purpose is to show what currently exists.

### Stage B — discuss what must improve

Before proposing replacement prose, explain the section-specific gaps against the Study Truth Sheet and repository evidence. Distinguish:

- incorrect or outdated statements;
- missing evidence;
- overclaims;
- unnecessary caveats/underselling;
- duplicated material that should move elsewhere;
- wording/grammar/narrative problems;
- figure/table issues;
- citation/reference issues;
- page-space implications.

The user and assistant discuss these changes before a replacement draft is treated as ready.

### Stage C — propose the upgraded replacement

After the improvement direction is established, provide the complete proposed replacement for the section, including revised figure/table captions or table content where applicable.

The prose must read as natural human academic writing, with correct grammar, coherent paragraph transitions, precise claims, and no workflow/internal jargon.

### Stage D — user review and revision

The user may request changes. Revise the proposed section until the user is satisfied.

A requested revision is **not** the same as approval to adopt unless the user clearly approves the resulting text.

### Stage E — explicit approval before adoption

Only after the user explicitly approves the section should the assistant replace the old section in the working V3 manuscript.

After adoption, report concisely what was replaced and any dependencies that later sections must honor.

### Stage F — do not silently rewrite approved text later

Once a section is approved, treat its wording as frozen for the remainder of the discussion unless:

- the user requests another change; or
- a later section exposes a factual/citation/layout inconsistency that genuinely requires revisiting it.

In the latter case, bring the proposed change back to the user for approval rather than silently modifying previously approved prose.

---

## 8. Figures and tables are part of the section approval, not a final cleanup task

When a section contains a figure or table, address the visual/statistical object at the same time as its surrounding prose.

For each figure/table:

1. show or summarize the current V2 object and caption;
2. identify correctness, clarity, density, and placement problems;
3. identify the authoritative repository source for values/assets;
4. propose the V3 content/caption/layout change;
5. obtain user approval with the section;
6. adopt the approved object in the working V3 source.

Do not defer substantive table/figure corrections until the end.

IEEE rules to preserve:

- first figure/table citations in numerical order;
- explicit in-text citation for every float;
- first callout before the float where feasible;
- figures near their first mention;
- figure captions below figures;
- table titles/captions above tables;
- no illegible scaling, clipping, overlap, or font reduction below template norms.

Use repository-produced vector figures where available rather than reconstructing them from screenshots.

If the current nonconforming-response table remains in V3, retain the caption exactly:

> **Nonconforming A/B/C responses retained as incorrect.**

Whether every current table remains separate should be decided during the Results discussion. Consolidation is allowed when it improves clarity and recovers page space without hiding required evidence.

---

## 9. Methodology upgrade priorities

Methodology is the first substantive section because every later claim depends on it.

The discussion must verify and decide how to present the following.

### 9.1 Human-grounded study population

Retain the core selection facts:

- UCA annotations over UCF-Crime;
- anomalous/crime videos;
- one retained target per source video;
- 1.5–4.0 s target duration;
- ≥3 s usable footage on each side;
- 469 targets from 469 videos;
- 13 categories;
- target-duration summary and category imbalance where useful.

Avoid language suggesting category-balanced inference.

### 9.2 Answer-set construction

Publication-level provenance should state that:

- the retained UCA description is the correct answer;
- two alternatives were initially drafted with Mistral-7B-Instruct-v0.3;
- one researcher reviewed all 469 answer sets against the target footage;
- 431 were accepted as generated and 38 edited;
- correct-option positions are balanced 157/156/156 and fixed across conditions/models.

Do not include low-level generator revision hashes, prompt IDs, hardware, generation-attempt counts, or other implementation-stage provenance unless scientifically necessary.

The weak V2 Fighting example (“quarrel” vs. “heated debate”) should not remain merely because it was previously printed. Either remove the second example for space/clarity or replace it only when the replacement can be supported by visual evidence actually available to the session. Do not claim visual discriminability from answer text alone.

### 9.3 Main cumulative intervention

Retain the four nested source-time intervals:

```text
ITE  = [ts, te)
CTX1 = [ts − 1, te + 1)
CTX2 = [ts − 2, te + 2)
CTX3 = [ts − 3, te + 3)
```

State clearly that the added footage is continuous adjacent material from the same source video and that target/answer-side variables remain fixed.

### 9.4 Canonical frame sampling

Describe the frozen main-study rule accurately:

- global source-time grid anchored at zero;
- 4 fps;
- half-open visible intervals;
- nearest native frame;
- ties to the later frame;
- canonical frames chosen before model-specific preprocessing;
- target frames retained as context expands.

The main-study temporal-horizon manipulation is coupled to frame count under fixed 4 fps. However, V3 must not stop at the old statement that this coupling is completely unexamined, because the frame-matched post-hoc control now directly probes part of that concern.

### 9.5 Evaluator input semantics

Explain only the timing information the models actually receive. In particular, avoid implying equivalent FPS/timestamp awareness for Qwen3-VL and InternVL3.5.

### 9.6 Evaluators and model citations

Add/verify scholarly references for:

- Qwen3-VL-4B-Instruct;
- InternVL3.5-8B;
- Mistral-7B-Instruct-v0.3.

Verify bibliographic details from authoritative current sources before final insertion.

Keep model description publication-level. Do not add checkpoint hashes or hardware/runtime detail merely for provenance.

### 9.7 Inference, parsing, scoring

Preserve deterministic inference and the end-to-end scoring rule. Successful nonconforming A/B/C outputs remain in the denominator as incorrect.

Avoid repeating the full nonconforming breakdown in multiple places. Put the methodological rule in Methods and the empirical counts in Results/table if retained.

### 9.8 Primary paired estimation

Retain:

- separate analysis by evaluator;
- condition accuracies;
- CTX1−ITE, CTX2−CTX1, CTX3−CTX2, CTX3−ITE;
- 10,000 paired target-level BCa resamples;
- 95% intervals;
- seed 42;
- complete paired-vector preservation;
- intervals unadjusted for multiplicity;
- estimation-first interpretation.

McNemar can be described briefly as a post-hoc sensitivity diagnostic if it is reported in Results; it must not displace the primary BCa framework.

### 9.9 Post-hoc controls

V3 Methodology should contain a compact, explicit description of two controls **separate from the frozen four-condition main study**:

1. **Frame-matched ITE:** target-only frames, matched to the target's CTX1 frame count, with model-specific timing handling as implemented.
2. **Text-only answer-choice control:** A/B/C options only, no visual input or target/source/timing metadata.

Do not present either control as an original fifth/sixth main condition.

### 9.10 Figure 1

Review Figure 1 and its surrounding explanation with the Methodology prose. The V2 method asset already matches the repository asset in the current package, but its caption/callout may still be revised for accuracy, brevity, and space.

---

## 10. Results and Discussion upgrade priorities

Results must integrate the completed controls and diagnostics rather than preserve the V2 main-study-only interpretation.

### 10.1 Main condition results

Retain the authoritative main accuracies and paired BCa differences. The paper should state the CTX1 result positively and precisely for both models.

### 10.2 RQ1 — immediate context

The evidence supports saying that accuracy was higher at CTX1 than ITE for both evaluated models by about three percentage points under the paired design.

Use the transition counts to show that the positive average effect remains heterogeneous at the target level.

### 10.3 RQ2 — later increments

State that later one-second-per-side increments have much smaller net changes and BCa intervals spanning zero.

Also explain that the first increment is the largest relative expansion of visible duration (+68.6% vs. +40.7% and +28.9% for later steps). Present this as a compatible explanation, not a proven mechanism.

Do not equate small net differences with no target-level response changes; later transitions still occur in both directions.

### 10.4 Frame-count control

This is a required V3 result.

The interpretation must preserve the model difference:

- InternVL3.5: frame-matched ITE is near/slightly below ITE, while CTX1 is +4.26 pp above frame-matched ITE with a BCa interval above zero;
- Qwen3-VL: frame-matched ITE is numerically between ITE and CTX1, but both FM−ITE and CTX1−FM intervals include zero.

A defensible cross-model statement is that **matching CTX1 frame count within the target did not consistently reproduce the CTX1 context improvement across evaluators**, with stronger separation for InternVL3.5 and an inconclusive decomposition for Qwen3-VL.

Do not collapse these results into a claim that frame count has no effect.

### 10.5 Text-only control

Report that text-only accuracy is above the nominal three-choice chance level for both models, indicating that some answer-choice-only structure is exploitable. Also report that ITE visual performance is substantially higher, with large positive paired ITE−text-only differences.

This result should improve scientific honesty without turning the paper into a critique of its own task. The controlled MCQ remains useful because the same fixed answer set is used within each paired temporal comparison.

### 10.6 McNemar sensitivity

If included, report it compactly and transparently. The Qwen ITE→CTX1 exact result is below 0.05 while InternVL's is above 0.05, despite both positive BCa effect estimates. This is precisely why the manuscript should remain estimation-first and avoid binary significance rhetoric.

### 10.7 Duration analyses

Verify the existing ≤2 s / >2 s table against repository diagnostics. Consider whether the median-duration split adds enough interpretive value to justify its space.

Do not claim the duration split proves that target duration causes the CTX1 effect.

### 10.8 Nonconforming behavior

Retain the scoring transparency but avoid repeating the same counts in Methods, Results prose, and tables.

For Qwen ITE→CTX1, the diagnostic that 3 of 27 wrong→right transitions began from nonconforming ITE outputs may be mentioned if useful for interpreting robustness.

### 10.9 Practical implications

Keep the practical subsection concise and human-supervised. It may support context-aware triage, retrieval, or candidate-description review, but not identity, intent, guilt, courtroom reliability, autonomous enforcement, or deployment safety.

### 10.10 Figure 2 and result tables

Use the latest `experiments/results/figures/fig_accuracy.pdf` from the repository.

During the Results discussion, decide whether the existing six separate tables remain the best six-page presentation. It is acceptable to consolidate main/control/diagnostic values into fewer compact tables if the evidence remains readable and every reported number is authoritative.

---

## 11. Limitations, Ethics, and Future Work upgrade priorities

This section should absorb the caveats that V2 currently repeats in the Abstract, Results, and Conclusion.

Retain or update, as supported:

- only two VLM evaluators and one benchmark family;
- controlled three-option discrimination rather than open-ended reporting;
- above-chance text-only performance indicates some answer-choice linguistic cues;
- asymmetric contributions of preceding versus following context are not separated;
- tested context horizon ends at ±3 s;
- annotation-boundary uncertainty;
- dataset/model cue-distribution dependence;
- uneven category frequencies;
- one human reviewer/no inter-rater reliability;
- possible foundation-model pretraining overlap;
- target-time interpretation differs by evaluator input representation;
- frame-matched control only partially decomposes temporal extent from frame count and does not yield an identical pattern across models;
- the frame-matched control changes within-target sampling density and has model-specific temporal-input handling, so it is not a universal causal isolation of “frame count”;
- surveillance/criminal-justice ethical boundaries and need for qualified human oversight.

Update future work to reflect what has already been done. In particular, **frame-matched context is no longer merely future work**. Future directions can instead include:

- directional past-only versus future-only context;
- additional models/datasets;
- longer or adaptive horizons;
- matched designs that further isolate temporal span, sampling density, and model temporal metadata;
- multi-reviewer answer validation;
- open-ended event descriptions;
- human-in-the-loop benefit/calibration studies.

Limitations should define the boundaries of the contribution, not cancel it.

---

## 12. Conclusion upgrade priorities

Write the Conclusion only after Methodology, Results, and Limitations are approved.

The V3 Conclusion should state confidently that:

- TCE evaluated the same human-grounded targets under progressively expanded continuous same-video temporal context;
- both evaluated VLMs improved by about three percentage points when the first ±1 s was added;
- later increments produced little measurable additional net change across the tested horizon;
- the frame-matched control shows that denser target-only sampling does not consistently reproduce the CTX1 improvement across both evaluators, with stronger evidence for adjacent-context contribution in InternVL3.5 and a less resolved decomposition in Qwen3-VL;
- the text-only control reveals some answer-choice linguistic cues but visual ITE performance remains substantially higher;
- the evidence supports treating temporal-context presentation as an explicit input-design variable in controlled, human-supervised video analysis.

Do not end by primarily saying what the study cannot claim. Keep the final sentence substantive and bounded.

---

## 13. Related Work upgrade priorities

Revise Related Work after the evidence-based sections are stable so the novelty boundary matches what V3 actually demonstrates.

Maintain the distinction between:

- surveillance anomaly/video-language understanding;
- temporal reasoning/video benchmarks;
- context-aware retrieval or long-video evidence;
- TCE's narrower paired intervention on the same human-grounded target judgment.

Do not claim novelty for the general proposition that temporal information matters.

Verify current bibliographic details for cited recent work and any new model references. Avoid expanding Related Work merely to accumulate citations; every paragraph should sharpen the paper's positioning.

---

## 14. Introduction upgrade priorities

Write the Introduction after Related Work so the motivation, gap, and contribution claims are aligned with the final novelty boundary.

The contribution framing should emphasize:

1. **Experimental formulation:** temporal context is a controlled variable while target judgment, answer set, option order, instruction, and main sampling rule are fixed.
2. **Human-grounded paired evidence:** 469 distinct surveillance targets repeatedly evaluated under the same intervention across two contemporary VLMs.
3. **Empirical characterization strengthened by controls:** an immediate-context gain for both evaluators, limited later net gains, and post-hoc frame-count/text-only evidence that clarifies what the main effect does and does not reflect.

Do not return to a weak “protocol / dataset / result” list.

The Introduction should motivate why the study matters without previewing every caveat that belongs in Limitations.

---

## 15. Abstract and Index Terms upgrade priorities

Write the Abstract only after all body sections are approved.

The V3 Abstract should compactly include:

- the temporal-context problem;
- the 469-target paired design;
- the four main conditions;
- the two evaluated VLMs;
- the approximately three-point CTX1 gains;
- the small/uncertain later increments;
- the frame-matched-control interpretation;
- the text-only result only if it materially improves the central interpretation within the space limit.

End on the substantive result/utility, not on a universality disclaimer.

Index Terms should be reviewed for fit after the final Abstract, not mechanically copied from V2.

---

## 16. References upgrade priorities

References are maintained as citations are added during each section, then audited as the final scholarly section.

Required final checks:

- every in-text citation resolves;
- no unused reference remains unless intentionally retained;
- first citation order is consistent with IEEE numbering;
- bibliographic details are verified for recent works;
- model citations for Qwen3-VL, InternVL3.5, and Mistral are added where appropriate;
- DOI/venue/year/page details are correct where available;
- citation wording does not attribute claims more strongly than the cited work supports.

Do not add code revision hashes, Hugging Face commit hashes, or implementation identifiers as paper references merely for provenance.

---

## 17. Natural academic prose and narrative tense

The V3 prose should sound like a careful human-authored scientific paper rather than a checklist converted into sentences.

Use:

- direct topic sentences;
- connected reasoning across sentences;
- varied sentence structure;
- precise technical terms;
- explicit quantitative evidence where it advances the argument;
- caveats in the section where they are analytically useful.

Avoid:

- repeated “These results…” / “This finding…” sentence templates;
- defensive repetition of the same limitation;
- internal workflow language;
- conversational/editorial meta-commentary;
- claims about “the evidence package,” “Group A,” “V1,” “V2,” “Claude,” or manuscript-upgrade activity inside the paper.

Maintain this tense system:

- **Introduction:** present for the problem/current paper; past or present perfect for prior work as appropriate;
- **Contributions:** present;
- **Related Work:** past for what individual studies did; present for enduring implications;
- **Methodology:** past for completed experimental actions; present for mathematical/design definitions and figure/table descriptions;
- **Results/Discussion:** present for reported numerical results/interpretation; past for analyses/actions performed;
- **Limitations:** present;
- **Conclusion:** past for what the study did/observed; present for what the evidence supports.

---

## 18. Six-page, IEEE, and double-blind constraints

The anonymous V3 submission must remain within six pages.

Do not obtain space by:

- reducing fonts below the IEEE template;
- shrinking margins;
- abusing vertical spacing;
- relying on the absent anonymous author block to consume space that camera-ready will need;
- deleting necessary scientific evidence merely to preserve decorative spacing.

Recover space through:

- de-duplication;
- tighter scientific prose;
- compact tables;
- removing redundant examples;
- moving caveats to their proper section;
- reducing repetitive practical-implication prose.

Double-blind V3 must contain no visible author names, affiliations, email addresses, or identifying PDF metadata.

At final QA, perform a private camera-ready footprint check with the established author block restored and verify that it does not create page 7. Do not return that private author-restored version as a requested final artifact.

---

## 19. No new model inference during the manuscript workflow by default

The executed repository already contains the required main study, frame-matched control, text-only control, and diagnostics.

Do not run new VLM inference merely to rewrite the paper unless the user explicitly requests a new experiment.

It is acceptable to recompute/check statistics from existing repository outputs when needed for verification, provided this does not alter the frozen main results.

If a desired claim cannot be supported by the uploaded evidence, state that clearly instead of inventing a result.

---

## 20. Working-manuscript policy during section review

The assistant may maintain internal working V3 LaTeX/Word copies after each section is approved, but must not return rolling intermediate manuscript artifacts unless the user explicitly asks.

The purpose of the approval loop is to settle scholarly content first.

Only the final three V3 artifacts are required deliverables.

Do not create a V3 Markdown manuscript at any stage.

---

## 21. Final assembly after all sections are approved

Only after all eight scholarly sections are approved:

1. assemble all approved prose, equations, citations, figures, tables, and references into the V3 LaTeX source;
2. ensure the Word manuscript contains the same scholarly content in a clean single-column format;
3. compile the LaTeX to the anonymous six-page PDF;
4. use the latest approved/repository figure assets;
5. visually inspect every page;
6. audit all figure/table callouts and captions;
7. verify reference numbering and citation parity;
8. verify no approved content changed silently during layout work;
9. verify the private author-restored footprint remains within six pages;
10. perform a final cross-format parity check.

If page-limit/layout pressure requires a substantive wording/table change, bring that change back to the user for approval rather than silently editing approved text.

---

## 22. Final QA checklist

### 22.1 Scientific truth

- main-study counts and results match the frozen repository;
- controls are clearly separated from the original four-condition design;
- frame-matched results preserve the model-specific difference;
- text-only results are reported accurately;
- later-step transition activity is not hidden by small net changes;
- BCa is primary and McNemar is sensitivity-only;
- duration and relative-expansion values match diagnostics;
- timing/input-semantics statements match the implemented evaluators;
- nonconforming counts and scoring rule are correct.

### 22.2 Claim calibration

- Abstract states the positive main finding;
- Conclusion states the positive main finding;
- limitations define scope rather than erase contribution;
- no universal ±1 s optimum is claimed;
- no causal mechanism is claimed beyond what controls support;
- no forensic/deployment reliability is claimed.

### 22.3 Writing

- natural academic narrative;
- consistent tense;
- correct grammar;
- no internal workflow/version language;
- no duplicated caveats;
- no stale “frame-matched control as future work” statement;
- no weak visually ambiguous example presented as if it were demonstrably discriminable.

### 22.4 Figures/tables

- all values come from authoritative repository outputs;
- latest approved figure assets are used;
- all floats cited in order;
- captions and callouts are accurate;
- tables are legible and not over-dense;
- no clipping/overlap;
- current Table VI caption retained exactly if that table remains.

### 22.5 IEEE/double blind

- anonymous PDF is exactly six pages;
- template margins/fonts unchanged;
- no author/affiliation/email or identifying PDF metadata;
- private author-restored footprint does not create page 7.

### 22.6 Cross-format parity

- LaTeX, Word, and PDF contain the same approved scholarly content;
- figures/tables/captions/values/citations are synchronized;
- no Markdown paper artifact exists.

---

## 23. Required final deliverables

Return exactly these manuscript artifacts unless the user explicitly requests something additional:

1. `AAIML-Draft-V3-LaTeX.zip`
2. `AAIML-Draft-V3.docx`
3. `AAIML-Draft-V3.pdf`

Provide the final QA/change summary in the chat rather than as a separate QA artifact.

Do **not** return:

- a Markdown manuscript;
- a Markdown manuscript package;
- a separate publication bundle;
- a separate QA-report file;
- intermediate V3 drafts that were not requested.

---

## 24. Expected behavior at the start of the new V3 session

The new session must **not** immediately rewrite the whole paper.

Its first manuscript-upgrade response should:

1. inspect the uploaded `tce.zip` and all relevant `docs/*` files;
2. inspect the V2 LaTeX, Word, and PDF manuscript files;
3. verify completion and internal consistency of the main study, frame-matched control, text-only control, and diagnostics;
4. present a compact Study Truth Sheet;
5. confirm the adopted section order;
6. present the current V2 **Methodology** content, including Figure 1/caption and any methodology-linked visual issues;
7. identify the Methodology improvements required by the repository truth;
8. discuss those improvements with the user.

Do **not** propose or adopt the final Methodology replacement before the discussion step has occurred. After the direction is agreed, draft the complete replacement for user review. Adopt it only after explicit approval, then proceed to Results and Discussion using the same cycle.

---

## 25. Session-end principle

The V3 workflow is evidence-first, section-by-section, and approval-gated:

> **consolidate the study truth → show the current section → discuss the required improvements → propose the replacement → revise with the user → obtain explicit approval → adopt the approved section → continue.**

The final paper should be more accurate than V2, more complete because it incorporates the executed controls/diagnostics, and more confident about the findings that the evidence actually supports—without overclaiming beyond the controlled benchmark.
