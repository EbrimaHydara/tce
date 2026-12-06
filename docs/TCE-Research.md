# TCE Research Record

## Human-Grounded Evaluation of Temporal Context for Criminal Justice Event Profiling with Vision-Language Models

**Framework:** Temporal Context Evaluation (**TCE**)  
**Target venue:** AAIML 2027  
**Paper type:** Full paper, target length **6 pages including references**  
**Study status:** Revised study design; implementation and evaluation pending  
**Document scope:** Scientific motivation, research questions, experimental design, frame-sampling methodology, evaluation plan, statistical analysis, ablation design, novelty boundary, limitations, ethics, and manuscript guidance. Repository engineering and interactive development workflow belong in `TCE-System.md`.

> **Research authority.** This document defines the scientific study to be implemented. The active TCE study contains only the cumulative same-video temporal-context design described here. Cross-video context controls, historical experiment outputs, and previous result claims are not part of this study.

---

# 1. Research Position

Temporal Context Evaluation (TCE) studies how much **continuous same-video temporal context** helps pretrained vision-language models (VLMs) interpret a short, human-grounded target event in anomalous/crime surveillance footage.

The revised study is intentionally centered on **temporal extent**. For each target event, the visible footage is cumulatively expanded around the same annotated event while preserving temporal continuity and all other task components.

The four paired conditions are:

1. **ITE — Isolated Target Event:** the annotated target interval only.
2. **CTX1 — 1-s bidirectional context:** the target plus the continuous 1 second immediately before and 1 second immediately after it.
3. **CTX2 — cumulative 2-s bidirectional context:** the target plus the continuous 2 seconds immediately before and 2 seconds immediately after it.
4. **CTX3 — cumulative 3-s bidirectional context:** the target plus the continuous 3 seconds immediately before and 3 seconds immediately after it.

The same target, human-grounded answer set, option order, prompt, evaluator checkpoint, decoding settings, and frame-sampling density are held fixed within the main paired experiment. The intended scientific manipulation is therefore the **amount of continuous temporal footage visible around the target**.

TCE is a controlled evaluation study. It does not introduce a new VLM architecture, train a surveillance-specific model, or function as a broad model leaderboard.

---

# 2. Criminal-Investigation Motivation

Police and other authorized investigators commonly review surveillance footage by examining the event of interest together with the seconds immediately before and after it. Nearby footage can clarify how an interaction developed, whether an object entered or left the scene, what immediately preceded an action, or what visible consequence followed it.

The operational question is therefore not merely whether a longer video can be processed, but **how much surrounding footage is useful for interpreting a fixed target event**. Too little context may omit useful evidence; additional context may help; further expansion may produce diminishing returns or introduce competing activity.

A cumulative same-video design directly reflects that review process. Rather than attaching temporally disconnected footage to a target, TCE expands the visible interval outward while keeping the target embedded in its natural sequence.

The study does not evaluate guilt, intent, identity, criminal propensity, or legal culpability. Here, **event profiling** means selecting the human-grounded description that most accurately characterizes the observable target event. It does not mean profiling people.

---

# 3. Research Questions

## RQ1 — Temporal-context benefit

> **Does adding continuous bidirectional temporal context improve VLM interpretation of a human-grounded surveillance target event compared with viewing the isolated target event?**

ITE provides the baseline. CTX1, CTX2, and CTX3 show the same target with progressively larger continuous same-video windows.

## RQ2 — Temporal-context extent

> **How does VLM performance change as the continuous bidirectional context around the target event is cumulatively expanded from 1 s to 2 s and 3 s on each side?**

RQ2 asks whether benefits grow, saturate, or decline as the visible temporal horizon expands.

## Cross-model interpretation

Both research questions are evaluated independently for the two selected VLM families. Cross-model agreement is supporting evidence for robustness; TCE is not designed as a model-ranking study.

## Frame density is not a third research question

Frame-density sensitivity is an **ablation study only**. Its purpose is to test whether the main temporal-horizon findings depend on the chosen 4 fps sampling density.

---

# 4. Scope and Non-Goals

## In scope

TCE focuses on:

- anomalous/crime UCF-Crime videos with UCA temporal annotations;
- one human-grounded target event per retained source video;
- four fully paired conditions: ITE, CTX1, CTX2, CTX3;
- cumulative, continuous, same-video temporal context;
- fixed-second context horizons that are operationally interpretable;
- an objective three-option target-description selection task;
- the original human-authored UCA description as the correct answer;
- two controlled alternative descriptions per target;
- human review of target/answer sets;
- zero-shot deterministic evaluation of two pretrained open VLMs;
- paired accuracy analysis and inferential statistics;
- an 8 fps higher-density robustness ablation on a predefined subset;
- practical interpretation for human-supervised investigative video review.

## Out of scope

The six-page paper does not primarily study:

- normal/non-crime surveillance videos;
- binary anomaly detection;
- standalone temporal localization;
- unrestricted free-form forensic reporting;
- training or fine-tuning the evaluated VLMs;
- a new VLM architecture;
- person identification;
- protected-attribute inference;
- guilt, motive, intent, or legal culpability;
- courtroom admissibility or operational forensic reliability;
- a broad model leaderboard;
- past-only versus future-only context as separate main conditions;
- isolated distant context attached directly to a target;
- a full temporal-horizon × frame-density factorial experiment.

Past-only and future-only context may have asymmetric effects, but they are deliberately left for future work to keep the primary experiment compact and fully paired.

---

# 5. Novelty Boundary and Closest Work

The defensible contribution is **not** that temporal context has never been studied, that longer video inputs are new, or that frame sampling has not been ablated elsewhere.

The contribution is the controlled evaluation of **cumulative continuous same-video temporal horizon around a fixed human-grounded surveillance target** while holding the target judgment, task, evaluator, and sampling rule constant.

A safe novelty statement is:

> **TCE evaluates how the usefulness of continuous same-video temporal context changes as the visible horizon around a fixed surveillance target is cumulatively expanded, while holding the target judgment, task, and off-the-shelf VLM fixed.**

Relevant neighboring work includes:

- **UCF-Crime** as the underlying real-world surveillance anomaly corpus;
- **UCA** for fine-grained temporal video-language annotations;
- **ConTra** for local temporal context in cross-modal video retrieval;
- work on how much long-term temporal context is needed for video/action understanding;
- **Holmes-VAU** for multi-granularity anomaly understanding and sampled-frame ablations;
- **UCVL**, **SurveillanceVQA-589K**, **VALU**, and **StreamWatch** for surveillance video-language and anomaly-understanding evaluation;
- recent temporal-ordering or temporal-span benchmarks that manipulate visible video context but answer different tasks.

The distinction is that TCE keeps a **fixed human-grounded target event** and asks how its interpretation changes as the surrounding same-video horizon is expanded in a cumulative and temporally continuous manner.

The paper should avoid absolute “first” claims unless a final literature check immediately before submission supports them.

---

# 6. Dataset and Target Selection

## 6.1 Source data

TCE uses UCA temporal annotations over UCF-Crime surveillance videos. The correct target description is the original human-authored UCA annotation associated with the selected event interval.

The prepared source inventory contains:

- **944** eligible anomalous/crime source videos;
- **8,347** annotated event rows considered during target construction.

Normal/non-crime videos are excluded from the study.

## 6.2 One target per source video

At most one target is retained from each source video. This avoids overweighting videos containing many annotations and makes the source video the natural independent unit for resampling-based uncertainty estimates.

## 6.3 Target eligibility

A target must:

- belong to an anomalous/crime source video;
- have a valid human-authored UCA description;
- have valid timestamps and decodable source video;
- last between **1.5 and 4.0 seconds**;
- have at least **3.0 seconds of usable footage immediately before** the target;
- have at least **3.0 seconds of usable footage immediately after** the target;
- visually match its annotation after human inspection;
- support the already human-reviewed three-option answer set.

Where multiple eligible annotations occur in one source, target selection is deterministic and independent of evaluator behavior.

## 6.4 Final target set

The study retains **469 human-validated targets**, one per source video, spanning the **13 anomalous/crime categories** represented in the evaluated material.

Target-duration characteristics are approximately:

- minimum: **1.5 s**;
- maximum: **4.0 s**;
- mean: **2.92 s**;
- median: **3.0 s**.

Every retained target already satisfies the 3-second pre-target and post-target footage requirement, so **all 469 targets support ITE, CTX1, CTX2, and CTX3**.

## 6.5 Why fixed seconds are used

The study uses 1-, 2-, and 3-second horizons rather than multiples of target duration. This is operationally interpretable and matches how surveillance review is commonly described: for example, “show the preceding three seconds and following three seconds.”

Fixed seconds also preserve the full 469-target paired sample across all four conditions.

---

# 7. Cumulative Temporal-Context Conditions

Let the target event occupy source-video interval `[t_s, t_e)`.

## 7.1 ITE — Isolated Target Event

```text
ITE = [t_s, t_e)
```

Only the annotated target event is visible.

## 7.2 CTX1 — 1-s bidirectional context

```text
CTX1 = [t_s - 1, t_e + 1)
```

The input contains the continuous 1 second immediately before the target, the entire target interval, and the continuous 1 second immediately after it.

## 7.3 CTX2 — cumulative 2-s bidirectional context

```text
CTX2 = [t_s - 2, t_e + 2)
```

CTX2 contains all footage visible in CTX1 plus the next 1-second band on each side.

## 7.4 CTX3 — cumulative 3-s bidirectional context

```text
CTX3 = [t_s - 3, t_e + 3)
```

CTX3 contains all footage visible in CTX2 plus the next 1-second band on each side.

## 7.5 Cumulative relationship

Conceptually:

```text
ITE
                    [ TARGET ]
                    t_s ----- t_e

CTX1
        [-1 s context][ TARGET ][+1 s context]
        t_s-1 --- t_s          t_e --- t_e+1

CTX2
 [-2->-1 s][-1->0 s][ TARGET ][0->+1 s][+1->+2 s]
 t_s-2 ------------------------------------------ t_e+2

CTX3
[-3->-2 s][-2->-1 s][-1->0 s][ TARGET ][0->+1 s][+1->+2 s][+2->+3 s]
t_s-3 -------------------------------------------------------------- t_e+3
```

Reader-facing labels should use **“1-s bidirectional context,” “cumulative 2-s bidirectional context,”** and **“cumulative 3-s bidirectional context.”** Avoid using `±` in primary labels because it can be mistaken for uncertainty notation.

## 7.6 Experimental meaning

The main comparisons answer two distinct questions:

- **Context benefit:** does adding continuous surrounding footage improve over ITE?
- **Context extent:** what happens when that same surrounding interval is expanded farther from the target?

No artificial scene cut or cross-video discontinuity is introduced by condition construction.

---

# 8. Main Frame-Sampling Methodology

## 8.1 Principle

The main experiment uses a **single time-density rule across the entire visible interval** rather than assigning separate fixed frame budgets to target and context segments.

This avoids changing the effective sampling density merely because a target is shorter or longer.

## 8.2 Main density

The main experiment uses:

```text
4 frames per second (4 fps)
```

uniformly and deterministically across ITE, CTX1, CTX2, and CTX3.

At 4 fps, consecutive sampling times are 0.25 seconds apart.

## 8.3 Global temporal grid

Frame timestamps are defined on a source-video-time grid rather than independently resampled inside each condition.

An 8 fps master grid is anchored at video time zero:

```text
g_k = k / 8 seconds, for integer k >= 0
```

For a visible interval `[a, b)`, the 8 fps frame set consists of all eligible grid timestamps satisfying:

```text
a <= g_k < b
```

The **4 fps main frame set uses only even master-grid indices**:

```text
g_0, g_2, g_4, ...
```

Therefore:

```text
F_4fps ⊂ F_8fps
```

for the same target and condition.

This nesting is essential for the frame-density ablation because the 8 fps input adds intermediate frames without replacing the 4 fps frames.

## 8.4 Mapping timestamps to native video frames

Each requested grid timestamp is mapped deterministically to the nearest decodable native video frame by presentation timestamp/index. Ties must use a fixed rule. Selected native frame identities are recorded in `frame_sampling.csv`.

Because the selected source videos are approximately 30 fps natively, both 4 fps and 8 fps are below native frame rate and should not require duplicated or interpolated frames.

If two requested timestamps ever map to the same native frame, the implementation must retain a single copy and record the mapping rather than synthesize a frame.

## 8.5 Expected main-study frame counts

Given target durations of 1.5–4.0 seconds, approximate 4 fps frame counts are:

| Condition | Visible duration | Approx. frames |
|---|---:|---:|
| ITE | 1.5–4.0 s | 6–16 |
| CTX1 | 3.5–6.0 s | 14–24 |
| CTX2 | 5.5–8.0 s | 22–32 |
| CTX3 | 7.5–10.0 s | 30–40 |

Exact counts may differ by at most small boundary/grid effects because sampling is tied to the global source-video grid.

## 8.6 Target visibility across conditions

For a given target and sampling density, every sampled target-interval frame present in ITE must also be present in CTX1, CTX2, and CTX3 because the conditions use the same source-time grid and cumulative intervals.

Thus, extending temporal context does not replace target frames with context frames.

## 8.7 Model-specific preprocessing

Frame identities are model-independent. After the canonical sampled frames are fixed, evaluator-specific resizing, normalization, visual-tokenization, and batching may differ between Qwen and InternVL as required by their official processing paths.

Model-specific preprocessing must not silently remove, replace, or reorder canonical selected frames.

---

# 9. Frame-Density Sensitivity Ablation

## 9.1 Purpose

The frame-density ablation tests whether the main temporal-context pattern is an artifact of 4 fps sampling.

It does **not** create a third research question and does not replace the main 4 fps experiment.

The ablation asks:

> **Does doubling temporal sampling density from 4 fps to 8 fps materially change the ITE → CTX1 → CTX2 → CTX3 performance pattern?**

## 9.2 Ablation density

The higher-density condition is:

```text
8 fps
```

No 16 fps or 32 fps condition is part of the planned study.

## 9.3 Ablation subset

The ablation uses a predefined **50% subset** of the 469 targets:

```text
235 targets
```

The subset must be selected **before 8 fps inference** and without reference to model predictions or correctness.

Selection is stratified by crime/event category and deterministic under project seed:

```text
seed = 42
```

Recommended exact allocation procedure:

1. Compute each category's ideal share: `n_category × 235 / 469`.
2. Assign the floor of each ideal share.
3. Distribute remaining slots by largest fractional remainder, using stable category-name ordering to break exact ties.
4. Within each category, rank target IDs deterministically using seed 42 and take the required number.

The same 235 target IDs are used for:

- both VLMs;
- ITE, CTX1, CTX2, CTX3;
- the restricted 4 fps comparison;
- the 8 fps rerun.

## 9.4 Exact nesting with the main frames

The 8 fps ablation uses every eligible point on the master grid. The 4 fps main frames are the even-index subset of that same grid.

Thus, for every target/condition:

```text
4 fps = existing main frames
8 fps = all 4 fps frames + intermediate 8 fps frames
```

This ensures that sampling-density sensitivity is not confounded by choosing a completely different set of frames.

## 9.5 Expected 8 fps frame counts

Approximate 8 fps counts are:

| Condition | Visible duration | Approx. frames |
|---|---:|---:|
| ITE | 1.5–4.0 s | 12–32 |
| CTX1 | 3.5–6.0 s | 28–48 |
| CTX2 | 5.5–8.0 s | 44–64 |
| CTX3 | 7.5–10.0 s | 60–80 |

CTX3 is therefore the required worst-case feasibility condition before the ablation is run at scale.

## 9.6 Feasibility rule

The main study must not be changed merely because the 8 fps ablation is expensive. The 4 fps main design stands independently.

Before running the 8 fps ablation, perform a targeted local feasibility test using a longest-duration CTX3 example for each evaluator. The feasibility test should verify:

- successful preprocessing;
- successful forward generation;
- no out-of-memory failure;
- all canonical frames retained;
- valid deterministic output path;
- peak VRAM recorded for engineering decisions.

If 8 fps CTX3 is not feasible for one evaluator on the target hardware without changing the evaluator's scientific preprocessing contract, report the ablation limitation rather than silently dropping frames.

## 9.7 Ablation analysis

Use the 235-target subset to compare:

- the ITE/CTX1/CTX2/CTX3 accuracy pattern at 4 fps;
- the same pattern at 8 fps;
- the main context contrasts at each density;
- condition-wise 8 fps minus 4 fps accuracy differences.

The ablation is a robustness analysis. It should not dominate the six-page paper or be interpreted as an independent search for an “optimal” frame rate.

---

# 10. Human-Grounded Multiple-Choice Task

Each target has exactly three candidate descriptions.

## 10.1 Correct answer

The correct option is the original human-authored UCA annotation for the target event.

## 10.2 Controlled alternative descriptions

Each target has two plausible but incorrect alternatives. They remain close to the original in scene, style, and level of detail while containing at least one visually incorrect or unsupported detail.

Candidate differences may involve:

- visible actors or actor attributes;
- objects;
- observable actions;
- quantities;
- direction or location;
- visible outcome or consequence.

Distractors should not depend on audio, speech, private mental states, motive, intent, causality, or information outside the visible footage.

## 10.3 Distractor generator

The existing alternatives were drafted with:

```text
mistralai/Mistral-7B-Instruct-v0.3
revision: c170c708c41dac9275d15a8fff4eca08d52bab71
quantization: bnb_4bit
precision: float16
```

Mistral is a distractor generator only. It is not an evaluated VLM and does not define benchmark truth.

## 10.4 Human validation

The retained answer sets have already been manually reviewed:

- **469** target sets total;
- **431** accepted as generated;
- **38** human edited;
- **0** pending;
- **0** rejected.

Human review ensures that:

- the UCA annotation remains the best description;
- both alternatives are grammatical and plausible;
- each alternative contains a visible error or unsupported detail;
- neither alternative becomes equally or more accurate than the original.

The revised temporal-context experiment reuses these human-approved target/answer sets unchanged.

## 10.5 Option-order control

Correct-answer positions remain balanced across the 469 targets:

```text
A = 157
B = 156
C = 156
```

For each target, the exact same three options and option order must be used for all four conditions, both evaluators, and both frame densities.

---

# 11. Evaluated VLMs

The study evaluates exactly two publicly released, pretrained, off-the-shelf VLMs.

No training, fine-tuning, adaptation, or optimization on UCA/UCF-Crime is performed by TCE.

The manuscript should not claim that UCA/UCF-Crime was absent from upstream model pretraining unless independently established.

## 11.1 Qwen3-VL-4B-Instruct

```text
Qwen/Qwen3-VL-4B-Instruct
revision: ebb281ec70b05090aa6165b016eac8ec08e71b17
```

Planned study configuration:

- BF16 weights/compute;
- no weight quantization;
- FlashAttention2;
- official Qwen3-VL processing path;
- fixed per-frame visual pixel budget of **65,536-131,072 pixels**;
- fixed model-specific visual preprocessing across conditions/densities;
- all canonical sampled frames retained.

## 11.2 InternVL3.5-8B

```text
OpenGVLab/InternVL3_5-8B
revision: 9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79
```

Planned study configuration:

- BitsAndBytes 8-bit weight loading;
- BF16 compute/image tensors;
- FlashAttention2;
- one 448×448 normalized visual patch per selected frame unless required official implementation behavior dictates otherwise;
- fixed preprocessing across conditions/densities;
- all canonical sampled frames retained.

## 11.3 Cross-family purpose

The two evaluators provide evidence from distinct modern VLM families while keeping the study focused on within-model temporal-context effects.

---

# 12. Prompt and Inference Protocol

The task prompt should remain condition-independent except for the target interval location within the visible input.

Recommended core wording:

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

Inference rules:

- zero-shot evaluation;
- deterministic decoding;
- `do_sample = false`;
- `max_new_tokens = 8`;
- no conversational history between trials;
- one target/question per inference instance;
- identical answer options and option order for a target across all conditions/densities/models;
- raw model output recorded before parsing;
- invalid/nonconforming outputs retained and scored as incorrect;
- no selective rerunning based on correctness.

For ITE, the target interval in input begins at 0.00 s. For CTX1/CTX2/CTX3, its input-relative start is 1.00/2.00/3.00 s respectively.

---

# 13. Main Experimental Size

The main 4 fps experiment contains:

```text
469 targets × 4 conditions = 1,876 model-independent trials
1,876 trials × 2 evaluator models = 3,752 model-trial observations
```

The 8 fps ablation adds:

```text
235 targets × 4 conditions × 2 models = 1,880 model-trial observations
```

The 4 fps rows for those 235 targets already exist within the main experiment and should be reused for density comparison rather than rerun unnecessarily.

---

# 14. Scoring

The primary outcome is multiple-choice accuracy.

A response is valid only when the conservative parser can unambiguously recover A, B, or C under the predefined output grammar.

A runtime-successful but nonconforming response is retained and scored as incorrect rather than discarded or selectively repaired.

Report:

- accuracy by model and condition;
- correct/incorrect counts;
- valid/invalid response counts;
- paired transitions where useful;
- percentage-point differences for planned contrasts.

---

# 15. Statistical Analysis

Because every retained target appears under every main condition for a given model, analysis is paired by target.

## 15.1 Main omnibus test

For each evaluator, run **Cochran's Q** across:

```text
ITE, CTX1, CTX2, CTX3
```

## 15.2 Planned pairwise contrasts

The primary planned contrasts are:

```text
CTX1 - ITE
CTX2 - CTX1
CTX3 - CTX2
CTX3 - ITE
```

These contrasts directly capture:

- the first addition of context;
- incremental expansion from 1 s to 2 s;
- incremental expansion from 2 s to 3 s;
- the full-horizon difference from isolated viewing.

Use exact two-sided McNemar tests for these paired binary outcomes.

Apply **Holm correction within each evaluator across the four planned pairwise tests**.

## 15.3 Bootstrap confidence intervals

For condition accuracies and paired accuracy differences, compute:

```text
10,000 deterministic bootstrap resamples
95% confidence intervals
resampling unit: source video
interval type: percentile bootstrap
project seed: 42
```

Because the final design contains one retained target per source video, source-video and target-level resampling units coincide here.

Do **not** describe these intervals as BCa. They are percentile bootstrap intervals based on direct 2.5th and 97.5th percentiles.

## 15.4 Secondary analyses

Category-level results may be reported descriptively if space permits. They should not be over-interpreted because per-category sample sizes are smaller and the study is not powered primarily for category-specific hypotheses.

## 15.5 Ablation statistics

The 8 fps analysis is secondary. At minimum report, on the same 235 targets:

- 4 fps and 8 fps accuracy for each condition;
- the four main context contrasts at each density;
- 8 fps minus 4 fps condition-wise differences;
- percentile bootstrap confidence intervals for these differences.

Exact McNemar comparisons between 4 fps and 8 fps within each condition may be generated as supporting statistics, with Holm correction across the four density comparisons, but they should remain clearly labeled as ablation results rather than main hypotheses.

---

# 16. Interpretation Rules

The study succeeds scientifically whether increasing context:

- improves accuracy;
- produces diminishing returns;
- plateaus;
- or eventually reduces accuracy.

The manuscript should distinguish these possibilities rather than assume monotonic improvement.

Appropriate statements include:

- “CTX1 improved accuracy relative to ITE by ...”
- “The incremental CTX2 gain over CTX1 was ...”
- “Performance plateaued beyond ...”
- “CTX3 did not significantly improve over CTX2 ...”
- “The temporal-context pattern remained similar at 8 fps ...”

Avoid:

- claiming that all additional video is beneficial or harmful;
- interpreting non-significance as proof of equivalence;
- claiming that 4 fps is universally optimal;
- treating the 8 fps ablation as a search for the best frame rate;
- claiming causal mechanisms inside the model beyond the controlled input manipulation;
- claiming operational forensic reliability from benchmark accuracy.

---

# 17. Why the Revised Design Is Stronger

The cumulative same-video design removes a major interpretive weakness of attaching unrelated footage to the target.

Every context condition now preserves:

- the same camera/source video;
- scene continuity;
- natural temporal progression;
- the same target event;
- a nested temporal window.

The study therefore asks a cleaner question:

> **How much continuous same-video temporal evidence around the target is useful?**

The cumulative design also has direct investigative meaning because reviewers can translate CTX1/CTX2/CTX3 into seconds of footage to inspect around an event.

---

# 18. Unidirectional Context Limitation

The primary experiment uses bidirectional context because investigative review may benefit from both preceding and subsequent footage and because this keeps the experiment compact and fully paired.

Recommended limitation wording:

> **We focus on bidirectional temporal context because investigative review commonly benefits from both preceding and subsequent footage, and this keeps the primary experiment compact and fully paired. Past-only and future-only context may have asymmetric effects and are left for future study.**

Also state:

> **The present design does not distinguish whether gains arise primarily from preceding or following context.**

---

# 19. Computational Considerations as Scientific Safeguards

The main 4 fps design intentionally keeps CTX3 around 30–40 frames, which is close to previously demonstrated practical multi-frame workloads for the selected local evaluator setup.

The 8 fps ablation raises CTX3 to approximately 60–80 frames. It is therefore a useful stress test of sampling sensitivity but must pass targeted feasibility checks before running the full 235-target subset.

Ablation infeasibility must not be “solved” by silently dropping selected frames, changing density per model, reducing only the longest examples, or using a different context definition. Such changes would undermine the paired design.

---

# 20. Ethics and Responsible Use

TCE evaluates machine interpretation of research surveillance footage. It does not identify individuals, infer protected attributes, or make legal decisions.

The manuscript should frame VLMs as potential **human-supervised investigative decision-support tools**, not autonomous investigators or evidentiary authorities.

Do not claim that:

- a model output establishes guilt;
- an event description establishes intent or motive;
- benchmark accuracy demonstrates courtroom reliability;
- the system can replace human investigators;
- the benchmark evaluates individual risk or criminal propensity.

---

# 21. Limitations

## Dataset scope

The study is restricted to anomalous/crime videos from UCF-Crime/UCA. Results may not generalize to other camera systems, locations, event distributions, or policing environments.

## Task format

The evaluation uses controlled three-option description selection rather than unrestricted investigative reporting.

## Bidirectional context

The study does not distinguish preceding-context effects from following-context effects.

## Maximum horizon

The largest tested horizon is 3 seconds before and 3 seconds after the target because all 469 retained targets satisfy that eligibility requirement. Results should not be extrapolated automatically to much longer context windows.

## Frame density

The main experiment samples at 4 fps. The 8 fps subset ablation tests robustness to denser temporal sampling but does not establish a universal optimal frame rate.

## Model coverage

Two modern open VLM families provide cross-family evidence but do not represent every current or proprietary system.

## Pretraining provenance

TCE does not train or fine-tune the evaluators on UCA/UCF-Crime, but the complete upstream pretraining corpora are not established here.

## Distractor construction

The incorrect alternatives were model-assisted and human-reviewed. This supports controlled paired comparison but does not reproduce every ambiguity encountered in real investigative work.

## Operational interpretation

Benchmark accuracy is not equivalent to forensic validity, admissibility, or safe autonomous use.

---

# 22. Main Paper Contributions

The manuscript should emphasize approximately three contributions:

1. **Cumulative temporal-context evaluation.** A controlled paired protocol that evaluates the same human-grounded surveillance target while continuously expanding same-video context from isolation to 1-, 2-, and 3-second bidirectional horizons.
2. **Human-grounded surveillance-event benchmark.** A 469-target UCA/UCF-Crime evaluation using human-authored target descriptions, human-reviewed alternatives, and identical answer sets across conditions.
3. **Cross-model evidence with sampling robustness.** Two off-the-shelf VLM families are evaluated under the same temporal-horizon intervention, with a predefined 8 fps higher-density ablation checking whether the main conclusions depend on 4 fps sampling.

Do not present distractor generation itself as the primary novelty.

---

# 23. AAIML Manuscript Guidance

## Final title

**Human-Grounded Evaluation of Temporal Context for Criminal Justice Event Profiling with Vision-Language Models**

The title remains appropriate because the revised contribution is still fundamentally an evaluation of temporal context.

## Recommended structure

1. Introduction
2. Related Work
3. Methodology
4. Experimental Setup
5. Results and Discussion
6. Limitations and Future Work
7. Conclusion
8. References

Keep the paper to approximately six double-column pages including references.

## Primary methodology figure

The main figure should show four aligned cumulative conditions:

```text
ITE:   [ target ]
CTX1:  [ 1 s before ][ target ][ 1 s after ]
CTX2:  [ 2 s before ........ ][ target ][ ........ 2 s after ]
CTX3:  [ 3 s before ................ ][ target ][ ................ 3 s after ]
```

The figure should communicate that:

- all footage comes from the same source video;
- context remains temporally continuous;
- the target is fixed;
- answer options/order are fixed;
- frame density is 4 fps throughout the main experiment;
- CTX1 is contained in CTX2, which is contained in CTX3.

## Main table

Recommended main columns:

| Model | ITE | CTX1 | CTX2 | CTX3 | CTX1−ITE | CTX2−CTX1 | CTX3−CTX2 | CTX3−ITE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

A compact significance marker can be used for Holm-adjusted planned contrasts.

## Ablation table

If space permits, report the 235-target subset compactly:

| Model | Density | ITE | CTX1 | CTX2 | CTX3 | Temporal-pattern summary |
|---|---:|---:|---:|---:|---:|---|

The purpose is robustness, not optimization.

## Writing style

Use neutral result language and clearly distinguish descriptive patterns from statistically supported differences.

Do not discuss repository-development chronology, smoke-test iterations, or engineering history as empirical findings in the paper.

---

# 24. References and Core Sources

Use formal published versions where available and verify bibliographic details immediately before submission.

Core literature categories should include:

1. UCF-Crime.
2. UCA.
3. ConTra.
4. Work on required long-term temporal context in video/action understanding.
5. UCVL.
6. Holmes-VAU.
7. SurveillanceVQA-589K.
8. VALU.
9. StreamWatch.
10. Qwen3-VL technical/model reference.
11. InternVL3.5 technical/model reference.
12. Mistral 7B if distractor-generation details are retained in the paper.

Holmes-VAU is particularly relevant to the frame-density discussion: its frame-count ablation shows that sampled-frame count can affect performance, but that task and design differ from TCE's paired cumulative temporal-horizon intervention.

---

# 25. Final Research Position

TCE should remain a **controlled human-grounded temporal-context evaluation study**.

> **For each human-grounded surveillance target, TCE holds the task and target judgment fixed while continuously expanding the same-video temporal horizon from the isolated event to 1, 2, and 3 seconds of bidirectional context. Uniform 4 fps sampling makes temporal extent the main experimental variable, while a predefined 8 fps subset ablation tests whether the resulting pattern is robust to denser frame sampling.**

The central scientific principle is:

> **Time is the scientific question; frame density is the robustness check.**
