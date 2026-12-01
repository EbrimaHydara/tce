# AAIML-TCE-Paper-Init

## Purpose of this document

This file is the initialization brief for a **new ChatGPT session** that will help draft the final **6-page, double-column AAIML conference paper** for the Temporal Context Evaluation (TCE) study.

Treat this document as the working handoff for the paper-writing phase. The implementation and experiment are essentially complete. The next session should **review the frozen results first, establish the scientifically defensible findings, and only then draft the manuscript**.

The intended paper is concise and evidence-driven. The user wants the **last full page reserved for references**, so the main scientific paper content should fit within approximately **pages 1–5**, with **page 6 used primarily or entirely for references**.

Do not expand the paper beyond the official AAIML page limit. Do not use formatting tricks such as reducing font size, margins, line spacing, or citation font below the official template requirements. Verify the current AAIML author/template instructions before final formatting.

---

# 1. Paper objective

Draft a strong 6-page double-column conference paper presenting the **Temporal Context Evaluation (TCE)** framework and its empirical findings.

The paper asks a focused question:

> **Does temporal context help or distract vision-language models when interpreting short crime-surveillance events?**

The study deliberately separates:

- **Target-only evidence**
- **Real temporal context from the same source**
- **Irrelevant temporal context from another anomalous/crime source**

The central methodological principle is that the **target event itself remains identical across conditions**. Only the surrounding temporal context changes.

The paper should emphasize controlled causal interpretation rather than treating the experiment as a generic video-VLM accuracy benchmark.

---

# 2. Required writing behavior in the new session

The next session must follow these rules.

1. **Do not invent numerical findings.**
   Inspect the actual result files from the latest repository snapshot before writing the Results, Discussion, Abstract, or Conclusion.

2. **Do not rerun failed/invalid model responses selectively.**
   The 11 InternVL invalid/empty responses are part of the frozen experiment and must remain as recorded.

3. **Keep the scientific freeze intact.**
   The final paper must describe the study as actually frozen and executed.

4. **Distinguish implementation facts from interpretation.**
   Counts, model revisions, frame budgets, trial counts, and statistical procedures are fixed facts. Claims such as “real context improves accuracy” must be supported by the actual result tables.

5. **Use the strongest statistically defensible wording.**
   Prefer effect sizes, confidence intervals, paired differences, and corrected significance results over vague statements.

6. **Keep the manuscript compact.**
   This is a 6-page double-column paper with page 6 reserved for references. Every paragraph must earn its space.

7. **Do not spend excessive space describing software engineering.**
   Reproducibility matters, but the paper is about the scientific experiment, not the implementation process.

8. **Preserve the terminology used by the frozen TCE system.**
   In particular:
   - TO = Target Only
   - RTC = Real Temporal Context
   - ITC = Irrelevant Temporal Context

9. **Do not revert to the earlier insertion/omission distractor design.**
   The final experiment uses the relaxed controlled-alternative-description design.

10. **Before final submission, verify the current official AAIML template, page-limit rules, reference treatment, anonymization policy, and submission requirements.**

---

# 3. Frozen study state

The final frozen scientific configuration is:

- **Scientific freeze ID:** `freeze_5947d361d832a835`
- **Final targets:** 469
- **Conditions per target:** 3
- **Frozen trials per evaluator:** 1,407
- **Evaluator models:** 3
- **Total evaluator trials:** 4,221
- **Final experiment run ID:** `run_5e6f780b492a`

The complete experiment successfully produced:

- **4,221 raw prediction rows**
- **4,221 scored rows**
- **0 runtime failures**
- **11 invalid/empty responses**
- all 11 invalid/empty responses came from InternVL
- Qwen and LLaVA produced valid parsed responses for all 1,407 trials each

The 11 InternVL parse-invalid/empty responses are distributed as:

- TO: 4
- RTC: 4
- ITC: 3

These are **not runtime failures**. They are frozen model outputs and must remain in the analysis under the predetermined invalid-response handling rule.

---

# 4. Dataset and target construction

The experiment uses anomalous/crime surveillance sources from the UCA/UCF-Crime-derived dataset used in the repository.

Important frozen counts:

- 944 eligible anomalous source videos
- 8,347 annotated event rows considered during construction
- 469 final selected targets
- at most one selected target per source video
- 938 context records:
  - 469 RTC
  - 469 ITC

Target duration policy:

- target duration approximately 1.5–4.0 seconds
- activity/crime event must be confirmed
- individual event annotations that extend beyond the physical source duration are rejected
- source videos themselves remain eligible when only particular event annotations are invalid

Human validation was completed before trial freeze.

All 469 final targets are:

- selected
- approved
- crime-event confirmed

---

# 5. Experimental conditions

## 5.1 TO — Target Only

The model receives only the target event.

Frame budget:

- 16 target frames

Conceptually:

`[ target t1_i ]`

---

## 5.2 RTC — Real Temporal Context

The model receives:

- real context immediately before the target
- the identical target event
- real context immediately after the target

All context is drawn from the same source video as the target.

Frame budget:

- 8 before frames
- 16 target frames
- 8 after frames
- total = 32 frames

Conceptually:

`[ real before t0_i ] [ identical target t1_i ] [ real after t2_i ]`

---

## 5.3 ITC — Irrelevant Temporal Context

The model receives:

- context from a different anomalous/crime source video
- the identical target event
- context from that donor source

Frame budget:

- 8 donor-before frames
- 16 target frames
- 8 donor-after frames
- total = 32 frames

Conceptually:

`[ donor before t0_j ] [ identical target t1_i ] [ donor after t2_j ]`

where `j != i`.

---

# 6. Core experimental control

This control is central to the paper and should be stated clearly.

Across TO, RTC, and ITC for a given target, the following remain fixed:

- the target event
- the target frames
- the answer options
- the answer-option ordering
- the task wording
- the evaluator model
- the evaluator checkpoint/revision

Only the **temporal context condition** changes.

RTC and ITC are matched in total context size, so the primary contrast does not simply compare “more frames” against “fewer frames.”

The **primary scientific contrast is RTC vs ITC** because both use the same 32-frame budget but differ in whether context is temporally relevant to the target.

TO acts as the target-only baseline.

---

# 7. Multiple-choice task construction

Each target has one original description and two controlled alternative description distractors.

The final distractor strategy is:

`controlled_alternative_descriptions`

Final generator:

- `mistral_relaxed_distractors_v2`
- model family: Mistral-7B-Instruct-v0.3

The final distractors are natural standalone alternative descriptions rather than insertion/omission perturbations.

The final validation requirements were intentionally relaxed enough to avoid grammatical/artificial distractors while preserving a controlled three-option multiple-choice task.

Final distractor status:

- 469 total target sets
- 431 approved directly
- 38 human-edited
- 0 pending
- 0 rejected
- all final rows human-reviewed

Do **not** describe the final paper as using the abandoned insertion/omission design.

---

# 8. Evaluator models

The frozen evaluator set contains three distinct vision-language/video-language model configurations.

## Qwen

Model:

`Qwen/Qwen2.5-VL-7B-Instruct-AWQ`

Frozen revision:

`536a35794df8831aa814970ee8f89eff577e7718`

Important runtime details:

- AWQ quantized
- FlashAttention 2
- fixed image pixel bounds across all conditions
- same frozen runtime for all trials

---

## InternVL

Model:

`OpenGVLab/InternVL2_5-2B`

Frozen revision:

`573169ee54df216786bb9a189e9a32a060a008cf`

Important final observation:

- all 1,407 trials completed at runtime
- 11 responses were parse-invalid/empty

---

## LLaVA-NeXT-Video

Final model:

`lmms-lab/LLaVA-NeXT-Video-7B-32K`

Frozen revision:

`c57a4c3d929968c32e0883cbfece239bdd0246bc`

Important methodological point:

The original 4K-context LLaVA-NeXT-Video checkpoint was rejected before the final experiment because the 32-frame RTC/ITC protocol would exceed its practical context capacity. The final experiment therefore used the official 32K-context variant from the same model family.

Do not describe the rejected 4K model as one of the final evaluators.

---

# 9. Frozen runtime/provenance facts worth mentioning selectively

The experiment ran on an NVIDIA RTX 4080 SUPER system.

Key frozen software/runtime facts include:

- Python 3.10.x environment
- PyTorch 2.5.1 + CUDA 12.1
- Transformers 4.49.0
- FlashAttention 2.7.4.post1
- one evaluator loaded at a time
- exact checkpoint revisions persisted in the frozen metadata

These details should appear compactly in the reproducibility/method section or supplementary/repository material rather than consuming substantial paper space.

---

# 10. Phase 12 feasibility benchmark

Before freezing the final target count, the system ran a benchmark:

- benchmark ID: `bench_fb262b2a92a0`
- 20 targets
- 3 conditions
- 3 models
- 180 evaluator rows
- 180 runtime successes
- 0 runtime failures

This benchmark established runtime/VRAM feasibility and justified retaining all 469 targets.

The benchmark was **not** used to choose targets based on accuracy.

Do not present the benchmark as an accuracy experiment.

---

# 11. Statistical analysis plan

The final analysis pipeline implements:

- condition-level accuracy
- invalid-response accounting
- strict within-target pairing
- Cochran’s Q
- exact two-sided McNemar tests
- Holm correction for multiple comparisons
- source-video bootstrap
- 10,000 deterministic bootstrap resamples
- 95% confidence intervals
- category-level summaries
- paired error-transition analysis

The paper should prioritize paired comparisons because every target appears under all three conditions.

Expected comparison structure:

1. TO vs RTC
2. TO vs ITC
3. RTC vs ITC

The **RTC vs ITC comparison is the key context-quality contrast**.

When reporting significance:

- report exact/adjusted p-values where space permits
- report absolute accuracy differences
- report 95% confidence intervals
- avoid interpreting statistical significance without effect magnitude
- make clear that tests are paired by target

---

# 12. Files that must be inspected before drafting numerical results

When the latest repository snapshot is available in the new session, inspect the actual files rather than relying only on this initialization brief.

Priority files:

```text
experiments/results/raw/predictions.csv
experiments/results/scored/scores.csv

experiments/results/statistics/condition_accuracy.csv
experiments/results/statistics/paired_tests.csv
experiments/results/statistics/confidence_intervals.csv
experiments/results/statistics/category_results.csv

experiments/results/tables/table_dataset_models.csv
experiments/results/tables/table_main_results.csv
experiments/results/tables/table_significance.csv

experiments/results/reports/benchmark.md
experiments/results/reports/experiment-summary.md
experiments/results/reports/error-summary.md
```

Also inspect:

```text
data/metadata/scientific_freeze_v1.json
configs/tce.yaml
docs/TCE-System.md
docs/TCE-Research.md
README-PHASE13.md
README-PHASE14.md
README-PHASE15-16.md
README-PHASE17-18.md
```

If available, also inspect the final methodology figure:

```text
designer/diagrams/tce-method.pdf
```

---

# 13. Required results-review workflow before manuscript drafting

Do not begin with prose.

First create a concise results memo containing the following.

## A. Main accuracy table

For each model and each condition:

- n
- number correct
- accuracy
- number invalid
- invalid-response rate
- 95% confidence interval

Models:

- Qwen
- InternVL
- LLaVA

Conditions:

- TO
- RTC
- ITC

---

## B. Paired contrasts

For each model, extract:

- RTC − TO
- ITC − TO
- RTC − ITC

For each contrast record:

- absolute percentage-point difference
- McNemar discordant counts
- raw p-value
- Holm-adjusted p-value
- bootstrap CI if available
- direction of effect

---

## C. Omnibus results

For each model:

- Cochran Q statistic
- degrees of freedom
- p-value
- interpretation

---

## D. Cross-model pattern

Determine whether the three evaluators show:

- the same direction of RTC effect
- the same direction of ITC effect
- similar or different sensitivity to irrelevant context
- meaningful differences in absolute baseline accuracy

Do not force a common narrative if model behavior differs.

---

## E. Category-level patterns

Review `category_results.csv`.

Identify only robust/high-value patterns that fit in the paper.

Do not turn the short paper into a long per-category catalog.

Prefer one compact statement such as:

> Effects were strongest in categories requiring temporal disambiguation...

only if the data actually support it.

---

## F. Invalid responses

Characterize the 11 InternVL invalid/empty responses.

Important:

- do not rerun them
- do not delete them
- do not reinterpret them as runtime failures
- describe their treatment explicitly and briefly

If useful, report:

- 11 / 1,407 for InternVL
- 4 TO
- 4 RTC
- 3 ITC

Because invalids are balanced fairly closely across the three conditions, assess whether they materially affect paired comparisons.

---

## G. Representative paired cases

Use the deterministic Phase 16 review pointers to identify a very small number of illustrative cases such as:

- TO wrong → RTC correct
- RTC correct → ITC wrong
- TO correct → RTC wrong
- ITC-induced failure

These cases are for qualitative illustration only.

Do not cherry-pick them as statistical evidence.

---

# 14. Core research questions

The manuscript should be organized around a small number of explicit questions.

Recommended RQs:

### RQ1
**Does real temporal context improve VLM interpretation of short crime-surveillance events compared with target-only viewing?**

Primary comparison:

RTC vs TO

---

### RQ2
**Does temporally irrelevant crime-surveillance context alter or degrade VLM interpretation relative to matched real context?**

Primary comparison:

RTC vs ITC

This should be treated as the strongest controlled test because RTC and ITC have equal frame budgets.

---

### RQ3
**Are temporal-context effects consistent across different VLM architectures and capacities?**

Compare Qwen, InternVL, and LLaVA without turning the paper into a leaderboard.

---

### Optional RQ4

Only include if category-level findings are strong:

**Do temporal-context effects vary across crime/event categories?**

If category evidence is weak or fragmented, omit this as a formal RQ and mention category findings briefly.

---

# 15. Main contribution framing

The introduction should converge on approximately three contributions.

A strong version is:

1. **A controlled temporal-context evaluation protocol** for short crime-surveillance event understanding that keeps the target evidence and answer space fixed while varying only surrounding context.

2. **A three-condition design (TO/RTC/ITC)** that separates the value of real temporal context from the effect of simply supplying additional video frames.

3. **A multi-model empirical evaluation** over 469 human-validated crime-surveillance targets and 4,221 frozen evaluator trials, using paired statistical testing and reproducible model/checkpoint provenance.

A possible fourth contribution, if space permits:

4. **Evidence about context sensitivity in VLMs** relevant to forensic and criminal-justice use, where irrelevant surrounding footage may alter interpretation even when the evidential target frames are unchanged.

The fourth contribution must be worded only after inspecting the actual results.

---

# 16. Suggested working title

Primary working title:

**Does Temporal Context Help or Distract Vision-Language Models? A Controlled Evaluation on Crime-Surveillance Events**

Shorter alternative:

**Temporal Context Evaluation of Vision-Language Models for Crime-Surveillance Understanding**

More forensic framing:

**When Context Changes the Answer: Evaluating Vision-Language Models on Crime-Surveillance Events**

Choose the final title after reviewing the direction and strength of the results.

---

# 17. Six-page double-column paper budget

The user wants **page 6 reserved for references**.

Therefore the main text, figures, and tables should be designed to fit within approximately **5 double-column pages**.

The exact word count depends on the AAIML template, equations, figures, table density, and bibliography style. Do not treat the estimates below as hard limits.

A practical target is approximately **3,000–3,500 words of main text**, with aggressive use of compact tables and one strong methodology figure.

---

## Page 1 — Title, abstract, introduction

Target content:

- title
- author block
- abstract
- Introduction
- problem motivation
- research gap
- TCE idea
- contributions

Approximate text budget:

- Abstract: 150–180 words
- Introduction: 550–700 words

Do not put a large figure on page 1 unless the final template leaves enough room.

The introduction should reach the contributions quickly.

---

## Page 2 — Related work + start of methodology

Target content:

### 2. Related Work

Keep this concise and citation-dense.

Suggested subthemes:

- video/VLM understanding
- long/temporal video context
- surveillance event understanding
- context sensitivity / irrelevant context
- multimodal reasoning reliability
- forensic/criminal-justice AI considerations

Then begin:

### 3. Temporal Context Evaluation

Include:

- study design
- TO/RTC/ITC definition

Approximate budget:

- Related Work: 450–600 words
- start of Methodology: 250–350 words

---

## Page 3 — Methodology

This page should contain the methodological core.

Recommended content:

- dataset/target selection
- human validation
- controlled distractor construction
- frame sampling
- evaluator models
- statistical protocol

Place the **TCE methodology diagram** here if it fits naturally.

Prefer one visual that communicates TO/RTC/ITC more efficiently than several paragraphs.

Approximate methodology total across pages 2–3:

- 900–1,100 words

Avoid implementation chronology.

Do not describe all development/debugging phases.

---

## Page 4 — Main results

This should be the most data-dense page.

Recommended:

### 4. Results

Include one compact main table containing:

- model
- TO accuracy
- RTC accuracy
- ITC accuracy
- RTC−TO
- RTC−ITC
- compact significance notation if clear

Then discuss:

- overall model performance
- RTC effect
- ITC effect
- corrected paired significance
- important model differences

Use the strongest quantitative findings first.

Possible second compact table only if necessary.

Do not duplicate every number from the table in prose.

---

## Page 5 — Discussion, limitations, conclusion

Recommended structure:

### 5. Discussion

Cover:

- what the paired results imply about temporal context
- whether context helps, distracts, or does both depending on model
- why RTC vs ITC matters methodologically
- implications for forensic/criminal-justice VLM use
- architecture/model differences if supported

### 5.1 Limitations

Very concise.

Potential limitations to consider:

- single underlying surveillance benchmark family
- fixed frame-sampling budget
- multiple-choice task rather than free-form forensic reporting
- three evaluator families only
- context length and sampling protocol
- controlled distractors may not represent every real-world ambiguity
- no claim that benchmark accuracy equals forensic reliability

### 6. Conclusion

Approximately 120–180 words.

The conclusion should directly answer the central research question.

Do not introduce new results.

---

## Page 6 — References

Reserve the final page primarily or entirely for bibliography.

The user specifically wants a strong reference base.

Target a dense but legitimate bibliography using the official AAIML citation style.

Likely target:

- roughly 30–50+ references if the template and bibliography style permit

Do not force a numerical reference target if it causes overflow.

Prefer high-value primary literature over padding.

If references begin spilling beyond page 6:

1. reduce repetitive prose
2. compress related work
3. consolidate methodological wording
4. remove low-value citations
5. reduce table whitespace within template rules

Do **not** shrink fonts or margins below the official format.

---

# 18. Figure/table strategy

A 5-page body cannot support many large visuals.

Recommended maximum:

- **1 methodology figure**
- **1 main results table**
- **1 small secondary table OR compact result figure**, only if strongly justified

Preferred Figure 1:

**TCE experimental design**

Show:

- TO
- RTC
- ITC
- exact target identity across conditions
- real vs donor context
- fixed answer set
- frame counts

Preferred Table 1:

**Main quantitative results**

Suggested columns:

| Model | TO | RTC | ITC | RTC−TO | RTC−ITC | Significant paired contrasts |

If confidence intervals fit cleanly, place them in the table. Otherwise report key intervals in prose.

Possible Table 2 only if space allows:

**Paired significance tests**

or

**Dataset / model configuration**

Do not spend an entire table listing package versions.

---

# 19. Abstract template logic

Do not write the final abstract until the results review is complete.

The final abstract should follow this structure:

1. **Problem:** VLMs increasingly interpret video, but the effect of surrounding temporal context on short evidential events is poorly understood.
2. **Method:** Introduce TCE with TO, RTC, and ITC.
3. **Scale:** 469 human-validated surveillance targets, 3 models, 4,221 frozen trials.
4. **Results:** Insert the strongest actual numerical findings.
5. **Implication:** Explain what the results mean for reliable context-aware VLM use, especially in forensic/criminal-justice settings.

Keep it around 150–180 words unless AAIML specifies otherwise.

---

# 20. Introduction narrative

The introduction should not begin with generic “AI is rapidly developing” language.

Recommended narrative:

### Paragraph 1 — Why temporal context matters

Short surveillance events are often ambiguous in isolation.

Human interpretation frequently relies on what happened immediately before or after an event.

VLMs are increasingly able to process video, but additional context is not automatically beneficial.

---

### Paragraph 2 — Reliability problem

More video frames may:

- clarify the event
- add irrelevant activity
- bias model attention
- alter the model’s interpretation despite unchanged target evidence

This is especially important when video is used in high-stakes or forensic settings.

---

### Paragraph 3 — Gap

Existing video benchmarks typically compare models on fixed clips.

They do not cleanly isolate:

> whether the same target event is interpreted differently when only surrounding temporal context changes.

---

### Paragraph 4 — TCE

Introduce TO, RTC, ITC.

Emphasize identical target evidence and matched RTC/ITC frame budgets.

---

### Paragraph 5 — experiment scale

Mention:

- 469 targets
- three evaluator models
- 4,221 trials
- paired analysis

---

### Paragraph 6 — contributions

Use 3 concise contribution bullets or a compact paragraph, depending on template style.

---

# 21. Related-work plan

The final paper should add substantially more references than are currently embedded in the project documentation.

The literature search should focus on primary papers and authoritative sources in these groups:

## Video-language / multimodal models

Include papers for:

- Qwen2.5-VL
- InternVL2.5
- LLaVA-NeXT / LLaVA-NeXT-Video
- relevant long-video or video-VLM benchmarks
- video instruction tuning

---

## Temporal video reasoning

Search for work on:

- temporal grounding
- temporal action understanding
- long-context video understanding
- event ordering
- temporal reasoning
- context windows in multimodal models

---

## Surveillance and anomaly/crime understanding

Include:

- UCF-Crime / source benchmark paper
- surveillance anomaly detection
- crime-event recognition
- weakly supervised anomaly localization if relevant
- multimodal surveillance reasoning where relevant

---

## Context effects / distraction / robustness

Search for work on:

- irrelevant visual context
- context bias
- multimodal distraction
- spurious correlations
- robustness to irrelevant information
- visual question-answering context sensitivity
- long-context degradation or “lost in the middle” analogues where genuinely relevant

---

## Forensic / criminal-justice AI

Use carefully selected sources on:

- forensic multimedia analysis
- evidential reliability
- AI decision support in criminal justice
- explainability/reliability requirements
- risk of automation bias or context-induced errors

Do not overstate legal conclusions.

---

# 22. Reference strategy for page 6

Because the user wants the last page devoted to references, build the bibliography intentionally.

Prioritize:

1. foundational dataset papers
2. exact evaluator/model papers
3. recent video-VLM work
4. temporal reasoning papers
5. context-bias / robustness papers
6. surveillance/crime-event papers
7. forensic/high-stakes AI reliability literature

Prefer primary conference/journal papers.

Avoid filling the bibliography with generic websites or secondary summaries.

When current web research is performed, verify:

- exact paper title
- authors
- venue
- year
- DOI/arXiv identifier where appropriate
- whether a later peer-reviewed version supersedes an arXiv preprint

Maintain a separate bibliography working list during drafting.

---

# 23. Results-writing rules

Use this style:

> Qwen accuracy increased from X% in TO to Y% in RTC (+Z percentage points; adjusted p = ...).

rather than:

> Qwen performed much better with context.

For nonsignificant effects:

> RTC produced a +X-point difference relative to TO, but the paired comparison was not statistically significant after Holm correction.

Never convert “not significant” into “no effect.”

For RTC vs ITC:

> Because RTC and ITC use the same 32-frame budget, their difference isolates context relevance rather than simple input length.

This is one of the strongest methodological statements in the paper.

---

# 24. Discussion-writing rules

The discussion should answer:

- Did real temporal context help?
- Did irrelevant context hurt?
- Were effects model dependent?
- Did models benefit from extra frames even when those frames were irrelevant?
- Did any model appear unusually sensitive to context?
- What do the paired transitions reveal?
- What does this imply for high-stakes video interpretation?

Possible interpretation categories:

### Context benefit

RTC improves over TO.

Possible explanation:

- temporal cues resolve ambiguous actions
- before/after behavior clarifies intent or event progression

---

### Context distraction

ITC underperforms RTC or TO.

Possible explanation:

- irrelevant events capture model attention
- the model integrates unrelated temporal evidence
- longer context does not guarantee better reasoning

---

### Context insensitivity

TO, RTC, and ITC are similar.

Possible explanation:

- model relies mainly on target frames
- extra context is underutilized
- task is sufficiently determined by the target itself

Only apply these interpretations where supported.

---

# 25. Forensic/criminal-justice framing

The paper may discuss forensic relevance, but must remain measured.

Good framing:

> In evidential video analysis, contextual footage may be informative, but irrelevant surrounding activity can also change model outputs. Controlled evaluation of context sensitivity is therefore important before relying on VLMs for high-stakes interpretation.

Avoid claims such as:

- the system is ready for courtroom use
- the models are forensic experts
- accuracy demonstrates legal reliability
- the benchmark directly measures guilt, intent, or culpability

The study evaluates **video-event interpretation under controlled temporal context**, not legal decision-making.

---

# 26. Limitations to consider

The final limitation paragraph should be short but credible.

Candidate limitations:

1. The evaluation is based on one surveillance dataset family.
2. Only three VLM configurations are tested.
3. The multiple-choice task standardizes scoring but is narrower than open-ended forensic reporting.
4. The frame budgets are fixed and may not generalize to other temporal sampling strategies.
5. ITC uses anomalous/crime donor context, which is deliberately challenging but represents only one type of irrelevant context.
6. Human-validated controlled distractors improve consistency but remain constructed alternatives.
7. Results measure benchmark interpretation, not legal or forensic admissibility.
8. Category-level analyses may have unequal or small sample sizes.

Use only the limitations that are actually applicable after inspecting the frozen metadata.

---

# 27. Reproducibility statement

Keep this compact in the paper.

Possible content:

> The experiment was scientifically frozen before the full evaluation. Target selection, trial construction, frame sampling, evaluator revisions, and statistical procedures were versioned and hashed. All 4,221 model–trial pairs were persisted, including invalid responses, and derived analyses are deterministically regenerable from the raw prediction table.

Do not list every internal development phase.

If the repository will be public, add the repository URL only after the user confirms the release location and anonymity requirements.

---

# 28. What should not appear in the final paper

Unless necessary for a very brief reproducibility note, omit:

- detailed package debugging history
- FlashAttention troubleshooting chronology
- LLaVA loader warning history
- every repository phase number
- commit-script details
- intermediate failed generator designs
- package installation commands
- environment cleanup history
- benchmark engineering logs

These are implementation records, not primary scientific content.

The abandoned insertion/omission distractor methodology must not be presented as the final experimental method.

---

# 29. Recommended manuscript section structure

Use this as the default draft structure:

```text
Title

Abstract

1. Introduction

2. Related Work

3. Temporal Context Evaluation
   3.1 Task and Experimental Conditions
   3.2 Dataset and Target Selection
   3.3 Controlled Answer Construction
   3.4 Evaluator Models and Frame Sampling
   3.5 Statistical Analysis

4. Results
   4.1 Overall and Condition-Level Performance
   4.2 Paired Temporal-Context Effects
   4.3 Model and Category Differences

5. Discussion
   5.1 Implications for Context-Aware Video Reasoning
   5.2 Limitations

6. Conclusion

References
```

Because the paper is short, subsections may be merged if the official template becomes crowded.

---

# 30. Suggested paper-building sequence

The new session should proceed in this order.

## Step 1 — Inspect the latest repository

Verify:

- freeze manifest
- run ID
- raw row count
- scored row count
- generated statistical files
- final model revisions

---

## Step 2 — Build a results memo

Do not draft the paper yet.

Produce:

- main accuracy table
- pairwise effects
- corrected significance
- confidence intervals
- category observations
- invalid-response characterization
- 2–4 representative paired examples

---

## Step 3 — Decide the central result narrative

Write 3–5 evidence-backed findings.

Example format:

1. RTC [improved/did not improve] performance relative to TO for ...
2. RTC outperformed ITC for ...
3. Context sensitivity differed substantially across ...
4. Irrelevant context caused ...
5. Category analysis suggested ...

Replace brackets only with actual findings.

---

## Step 4 — Lock title and contribution statement

Use the results to choose the strongest accurate framing.

---

## Step 5 — Draft Methods and Experimental Setup first

These sections are already scientifically frozen and can be drafted confidently.

---

## Step 6 — Draft Results

Write directly from the verified tables.

---

## Step 7 — Draft Discussion and Conclusion

Interpret only after numerical claims are stable.

---

## Step 8 — Draft Introduction and Abstract last

The introduction should foreground the actual contribution revealed by the results.

The abstract should be written only when all main numerical claims are final.

---

## Step 9 — Expand and verify references

Perform targeted literature research.

Aim to fill page 6 with high-quality relevant references without sacrificing readability or template compliance.

---

## Step 10 — Final page-budget pass

Check:

- pages 1–5 contain main body
- page 6 is references
- no reference spillover
- no table/figure overflow
- all cited works appear in bibliography
- all bibliography items are cited
- final AAIML template rules are respected

---

# 31. First instruction to give the new ChatGPT session

Use the following as the opening instruction together with this file and the latest repository snapshot:

> We are now writing the final 6-page double-column AAIML paper for the Temporal Context Evaluation (TCE) study. Read `AAIML-TCE-Paper-Init.md` completely and treat it as the project handoff. Then inspect the latest repository, especially the frozen experiment results and statistical outputs listed in the document. Do not draft the paper yet. First produce a rigorous scientific results review containing the main condition accuracies, paired RTC/TO/ITC effects, confidence intervals, Cochran Q results, exact McNemar/Holm results, invalid-response analysis, category-level findings, and the strongest defensible paper narrative. Do not invent or infer numerical results that are not supported by the repository.

After reviewing that results memo, the next request should be:

> Using the verified results, propose the final paper title, research questions, contribution statements, one main results table, the figure/table plan, and a page-by-page 6-page double-column outline with page 6 reserved for references.

Only after those are approved should the full manuscript drafting begin.

---

# 32. Final project status at handoff

Current research progression:

```text
Phases 1–8   : dataset preparation, target construction,
               distractor generation, and human validation

Phases 9–10  : trial/frame construction and pre-benchmark freeze

Phases 11–12 : evaluator integration and feasibility benchmark

Phase 13     : scientific freeze
               freeze_5947d361d832a835

Phase 14     : analysis/statistics/reporting pipeline

Phases 15–16 : complete frozen evaluator experiment and analysis
               run_5e6f780b492a
               4,221 / 4,221 raw and scored rows
               0 runtime failures
               11 invalid/empty responses

Phases 17–18 : methodology figure and reproducibility/release tooling
```

The implementation stage is therefore essentially complete.

The next major workstream is:

```text
RESULT REVIEW
    ↓
SCIENTIFIC INTERPRETATION
    ↓
AAIML PAPER STRUCTURE
    ↓
REFERENCE EXPANSION
    ↓
FULL 6-PAGE MANUSCRIPT
    ↓
FINAL TEMPLATE/PAGE-BUDGET EDITING
```

The manuscript must remain grounded in the frozen TCE experiment and its actual statistical outputs.

---

# 33. One-sentence project summary

**TCE is a controlled evaluation of whether real versus irrelevant temporal context changes vision-language-model interpretation of identical short crime-surveillance target events, tested across 469 human-validated targets, three VLMs, and 4,221 frozen model–trial pairs.**
