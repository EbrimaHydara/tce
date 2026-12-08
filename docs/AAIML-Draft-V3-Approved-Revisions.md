# Human-Grounded Evaluation of Temporal Context for Surveillance Event Understanding with Vision-Language Models

## Abstract

**Abstract—**Surveillance events are temporal, and tightly bounded clips can omit adjacent evidence that affects how an event is characterized. We introduce Temporal Context Evaluation (TCE), a paired human-grounded protocol for measuring how vision-language model (VLM) judgments change as continuous same-video context is progressively revealed. TCE evaluates two VLM families on 469 UCA/UCF-Crime targets under four nested conditions: the isolated target event (ITE) and the same target with ±1, ±2, or ±3 s of adjacent context (CTX1–CTX3), while holding the event, answer set, option order, task instruction, and canonical sampling policy fixed. Across 3,752 primary observations, the first ±1 s increased paired accuracy by 3.20 percentage points for InternVL3.5 and 2.99 points for Qwen3-VL, while later increments produced little additional net change over the tested horizon. A frame-matched target-only control did not consistently reproduce the CTX1 improvement across evaluators, and visual ITE performance substantially exceeded text-only answer-choice performance. These findings establish temporal-context presentation as an important input-design variable for controlled VLM surveillance-event understanding and motivate its explicit evaluation in human-supervised surveillance-video review.

**Index Terms—**vision-language models, surveillance video, temporal context, multimodal evaluation, human-grounded evaluation, video understanding


## I. Introduction

Surveillance evidence is inherently temporal. A short event clip may show an action without the approach that produced it, an object without its prior location, or an outcome without the interaction that preceded it. UCF-Crime provides real-world surveillance video of anomalous events [1], and UCA extends it with human-authored event descriptions and temporal boundaries [2]. These resources enable a focused evaluation question: **when the target event is fixed, how do VLM judgments change as natural adjacent footage from the same source is progressively revealed?**

Prior video-language research has established the importance of temporal reasoning, neighboring context, and the amount of visual evidence [3], [5]–[10], while surveillance-focused work has advanced semantic anomaly understanding and temporal localization [4], [12], [13]. What remains less directly characterized is the effect of changing only the visible same-video context around the **same human-grounded event judgment**. This paired setting is important because aggregate benchmark comparisons cannot show whether additional context helps or harms a particular fixed target.

We address this gap with **Temporal Context Evaluation (TCE)**. For each retained target, TCE holds the event, answer set, option order, task instruction, evaluator, and canonical sampling policy fixed while expanding continuous adjacent same-video footage. The primary conditions are the isolated target event (ITE) and the same target with ±1, ±2, or ±3 s of context (CTX1–CTX3). Across 469 targets from 469 UCA/UCF-Crime videos, we ask: **RQ1:** Does continuous bidirectional same-video context improve VLM accuracy relative to ITE? **RQ2:** How does performance change as the context horizon expands cumulatively from one to three seconds on each side?

This work makes three contributions. **First**, TCE formulates temporal context as a controlled evaluation variable for human-grounded surveillance-event understanding, enabling target-level measurement of context sensitivity. **Second**, across 3,752 primary model-trial observations, both evaluated VLM families improve by about three percentage points when the first ±1 s of adjacent footage is introduced, while later increments produce little additional net change over the tested horizon. **Third**, frame-matched target-only and text-only controls sharpen interpretation: matching CTX1 frame count without adjacent footage does not consistently reproduce the CTX1 improvement across evaluators, while visual target evidence substantially outperforms answer choices alone. These findings establish temporal-context presentation as an important input-design variable for controlled VLM surveillance-event understanding and human-supervised surveillance-video review.

## II. Related Work

### A. Surveillance video-language understanding

UCA extended UCF-Crime with fine-grained natural-language descriptions and temporal boundaries for surveillance video-language research [2]. Subsequent work has moved beyond anomaly scores toward richer semantic understanding. Holmes-VAU introduced hierarchical anomaly annotations and anomaly-focused frame selection for long-term video anomaly understanding [4]. VALU evaluates anomaly localization and understanding at multiple semantic levels [12], while StreamWatch develops interpretable streaming anomaly reasoning [13]. These efforts establish the importance of temporally grounded semantic analysis in surveillance video. TCE addresses a complementary question: it treats the **amount of visible context around an already identified human-grounded event** as the controlled evaluation variable and measures how the same event judgment changes as that context expands.

### B. Temporal evidence in video-language models

Temporal information has been studied through several complementary evaluation paradigms. MVBench and TempCompass construct tasks in which temporal structure is necessary for successful reasoning [5], [6], NExT-QA targets causal and temporal action understanding [11], and TimeChat focuses on time-sensitive long-video interaction [10]. LongVideoBench and LVBench examine performance with longer or denser visual evidence [7], [9], whereas Video-MME shows that additional temporal input can also increase reasoning difficulty [8]. Together, these studies show that both temporal structure and visual-input scale affect video-language performance.

ConTra is a particularly relevant conceptual precursor: it learns context-aware video-language retrieval representations from neighboring clips and reports a substantial benefit when local context is introduced [3]. TCE studies adjacent evidence under a different experimental objective. It requires no context-specific training and holds the target event, candidate descriptions, option order, task instruction, and evaluator fixed while progressively revealing continuous same-source footage. Its paired design, supplemented by frame-matched target-only and text-only controls, therefore evaluates temporal-context sensitivity without changing the underlying event judgment.


## III. Methodology

### A. Human-grounded targets and answer sets

TCE used UCA annotations over UCF-Crime surveillance videos [1], [2]. We restricted the study to anomalous/crime videos and retained at most one target per source video. Eligible targets had a human-authored event description, lasted 1.5–4.0 s, and had at least 3 s of usable source footage before and after the annotated interval. From 944 eligible anomalous source videos and 8,347 annotated event rows, the final study retained **469 targets from 469 distinct videos** spanning all 13 represented anomalous-event categories. Target duration averaged 2.92 s (median 3.00 s; interquartile range 2.30–3.50 s). Category frequencies were not balanced: Burglary contributed 82 targets and Robbery 77, while the remaining categories ranged from 10 to 39 targets. The aggregate estimates therefore describe the average paired effect over the retained target distribution rather than a category-balanced effect.

The retained UCA description served as the correct answer. Two plausible alternatives were initially drafted with Mistral-7B-Instruct-v0.3 [14] and then reviewed against the target footage by one researcher. Of the 469 answer sets, 431 were accepted as generated and 38 were edited. Correct-option positions were balanced (157 A, 156 B, 156 C) and remained fixed across conditions and evaluators. Because one researcher performed the review, no inter-rater agreement was available. Retaining one target per source video also prevented any surveillance source from contributing repeated targets to the paired analysis.

Fig. 1 illustrates the resulting task using one retained Burglary target. The three displayed descriptions and their A/B/C order remain unchanged as the visible temporal context expands; the retained UCA description is the correct answer. The figure is illustrative of the fixed-answer construction rather than a claim that distractor quality can be established from answer text alone.

**[PLACE FIG. 1 HERE]**

**Fig. 1.** TCE primary paired protocol. For each retained target, the human-grounded target event, three-option answer set and order, evaluation instruction, evaluator checkpoint, and canonical sampling rule remain fixed while continuous same-video footage expands cumulatively from the isolated target event (ITE) to CTX1–CTX3. The primary conditions use the same global source-time-anchored 4 frames/s sampling rule, and the target interval is identified in the evaluator prompt. Red target highlighting is explanatory only and was not supplied to either evaluator. The post-hoc controls are not shown.

### B. Primary cumulative temporal-context intervention

Let the annotated target occupy source interval \([t_s,t_e)\). TCE defines four nested visible intervals:

\[
\begin{aligned}
\mathrm{ITE} &= [t_s,t_e),\\
\mathrm{CTX1} &= [t_s-1,t_e+1),\\
\mathrm{CTX2} &= [t_s-2,t_e+2),\\
\mathrm{CTX3} &= [t_s-3,t_e+3).
\end{aligned}
\]

Added context is always continuous adjacent footage from the same source video; no footage is shuffled or substituted. Thus, ITE \(\subset\) CTX1 \(\subset\) CTX2 \(\subset\) CTX3, and the annotated target remains visible in every condition. Within each evaluator-target pair, the answer set, option order, task wording, scoring rule, evaluator checkpoint, and sampling policy are fixed; the experimental change is the visible temporal horizon.

Canonical frames were selected before model-specific preprocessing using a fixed 4 frames/s grid anchored at source-video time 0. Each grid timestamp was mapped to the nearest native frame, with exact ties resolved toward the later frame. Because every primary condition uses the same source-time grid, canonical target frames present in ITE remain present when context is expanded. Across retained targets, ITE contained 6–16 canonical frames (mean 11.66), CTX1 14–24 (mean 19.66), CTX2 22–32 (mean 27.66), and CTX3 30–40 (mean 35.66). The primary intervention therefore expands temporal extent under a fixed sampling rule while also increasing frame count. A separate frame-matched control, described in Section III-E, was used to assess whether additional target-only frame density could reproduce the CTX1 effect without adding temporal context.

For every primary condition, the prompt identified the target interval relative to the supplied sequence and explicitly stated that any footage before or after that interval was context only. The instruction was:

> You are evaluating a target event in surveillance footage.  
> Choose the option that most accurately describes the TARGET event.  
> The footage before and after the target, if present, is context only.  
> Target interval: [start] s to [end] s  
> A. [option A]  
> B. [option B]  
> C. [option C]  
> Respond with only A, B, or C.

### C. Evaluators, input semantics, inference, and scoring

We evaluated **Qwen3-VL-4B-Instruct** [15] and **InternVL3.5-8B** [16] as off-the-shelf evaluators. Neither model was fine-tuned or otherwise adapted on UCA or the 469 retained targets. Both received the same ordered canonical native-frame sequence for each target-condition pair before their model-specific visual preprocessing, but their implemented temporal input semantics were not identical.

For Qwen3-VL, the canonical sequence was supplied as video with 4 frames/s metadata in the primary study, together with the textual target interval; no explicit per-frame timestamps were provided. Qwen3-VL uses two-frame temporal patches, so when a canonical sequence contained an odd number of frames, its final canonical frame was duplicated only as processor-level padding. This did not introduce an additional canonical sample or change which source frames were selected.

InternVL3.5 received the same canonical frames as ordered numbered images (`Frame1`, `Frame2`, …) followed by the common textual prompt. Its evaluator interface was not supplied with frames/s metadata or explicit per-frame timestamps. Accordingly, the two model families shared canonical frame identity and ordering but did not receive identical explicit timing metadata.

Inference was deterministic and independent across trials, and generation was constrained to a short A/B/C response. Accuracy was the primary outcome. A runtime-successful response that did not conform to the required A/B/C format was retained in the denominator and scored incorrect rather than being selectively excluded. The frozen primary experiment comprised **469 targets × 4 conditions × 2 evaluators = 3,752 model-trial observations**; observed nonconforming-response frequencies are reported with the results.

### D. Paired estimation and diagnostic analyses

Each evaluator was analyzed separately because the primary question concerned how the same evaluator's judgment on the same target changed as context expanded. We report condition accuracy and four paired differences: CTX1−ITE, CTX2−CTX1, CTX3−CTX2, and CTX3−ITE. Uncertainty was summarized with 95% bias-corrected and accelerated (BCa) bootstrap confidence intervals [17] from 10,000 target-level paired resamples using seed 42. Each resample preserved a target's complete four-condition correctness vector. Because only one target was retained per source video, target-level resampling was also source-video-level resampling. Reported BCa intervals are unadjusted for multiplicity, and interpretation emphasizes effect magnitude, direction, and uncertainty rather than binary significance labels.

Wrong→right and right→wrong transitions were also counted to characterize target-level changes that may be obscured by small net accuracy differences. Additional exploratory diagnostics examined first-versus-later context increments, CTX1−ITE effects by target duration, the relative change in visible duration across successive conditions, and the relationship between nonconforming responses and paired transitions. Exact two-sided McNemar tests for adjacent-condition comparisons were computed as post-hoc sensitivity checks; they supplement rather than replace the paired BCa effect estimates.

### E. Post-hoc frame-matched and text-only controls

Two post-hoc controls were conducted after completion of the frozen four-condition study. They were analyzed separately and did not alter the primary trials, canonical frame selections, predictions, or planned contrasts. Neither control is a fifth primary temporal condition.

**Frame-matched target-only control:** For each target, the control retained only the original ITE interval \([t_s,t_e)\) but increased target-only sampling to exactly match that target's frozen CTX1 canonical frame count. Requested samples were distributed uniformly across the target interval using equal-bin centers and mapped deterministically to native frames using the study's nearest-frame convention; where necessary, selection was adjusted within the target interval to preserve unique chronological frames. The frozen ITE answer set, option order, target interval, prompt, correct answer, and scoring rule were unchanged. This construction increased visual sample density without revealing footage outside the annotated target.

Model-specific timing semantics were preserved in this control. For Qwen3-VL, video-rate metadata was adjusted for the denser target-only sequence so that the processor input represented the original target duration rather than falsely treating the sequence as fixed-4-fps footage; when processor-level final-frame padding was required, the supplied rate accounted for that processor frame count. InternVL3.5 received the denser ordered target-only frames without adding frames/s or timestamp information absent from its primary-study interface. The principal paired control contrasts were frame-matched ITE−ITE and CTX1−frame-matched ITE.

**Text-only answer-choice control:** For each target and evaluator, a second control supplied the same fixed A/B/C answer strings and option order but no video, image tokens, target interval, source metadata, or category information. Its instruction asked the evaluator to choose the option most likely to be the correct target-event description using only the answer choices and explicitly stated that no video was provided. This control measures exploitable information in answer wording independently of visual evidence. Its principal paired contrast was ITE−text-only.

Both control experiments retained target-level pairing and were summarized with the same 10,000-resample, seed-42 BCa procedure used for the primary analysis. Valid/nonconforming responses and wrong→right/right→wrong transitions were also retained for diagnostic interpretation.


## IV. Results and Discussion

### A. Main paired temporal-context effect

For RQ1, both evaluators were more accurate when the first ±1 s of continuous same-video context was added to the isolated target. As summarized in Table I, InternVL3.5 increased from 67.38% at ITE to 70.58% at CTX1, a paired gain of **+3.20 percentage points** (95% BCa CI: **+0.21 to +6.61**). Qwen3-VL increased from 66.10% to 69.08%, a paired gain of **+2.99 points** (95% BCa CI: **+0.43 to +5.54**). Under the controlled paired design, these estimates provide evidence that adding immediate adjacent footage improved event-description accuracy for both evaluated model families.

**TABLE I**  
**Primary temporal-context results**

**(a) Condition accuracy (%) with 95% BCa confidence intervals**

| Model | ITE | CTX1 | CTX2 | CTX3 |
|---|---:|---:|---:|---:|
| InternVL3.5 | 67.38 [63.11, 71.64] | 70.58 [66.31, 74.63] | 71.22 [66.95, 75.27] | 71.86 [67.59, 75.91] |
| Qwen3-VL | 66.10 [61.62, 70.15] | 69.08 [64.61, 73.13] | 69.51 [65.03, 73.56] | 69.08 [64.61, 73.13] |

**(b) Paired accuracy differences (percentage points) with 95% BCa confidence intervals**

| Model | CTX1−ITE | CTX2−CTX1 | CTX3−CTX2 | CTX3−ITE |
|---|---:|---:|---:|---:|
| InternVL3.5 | +3.20 [+0.21, +6.61] | +0.64 [−1.92, +3.41] | +0.64 [−1.92, +3.41] | +4.48 [+0.64, +8.74] |
| Qwen3-VL | +2.99 [+0.43, +5.54] | +0.43 [−1.92, +2.77] | −0.43 [−2.35, +1.49] | +2.99 [−0.21, +6.18] |

The aggregate improvement remained heterogeneous at the target level. From ITE to CTX1, InternVL3.5 changed from wrong to right on 38 targets and from right to wrong on 23, for a net gain of 15 correct judgments. Qwen3-VL changed from wrong to right on 27 targets and from right to wrong on 13, for a net gain of 14. Immediate context therefore corrected more judgments than it regressed on average, but it did not help every target. A response change can reflect stronger evidence for the retained annotation, weaker support for an alternative, or changed competition among the three fixed choices; these transitions identify context sensitivity without identifying the internal visual mechanism responsible for it.

The condition-level accuracy trajectories and uncertainty intervals are shown in Fig. 2.

**[PLACE FIG. 2 HERE — use the current repository `experiments/results/figures/fig_accuracy.pdf`]**

**Fig. 2.** Accuracy across the four nested primary temporal-context conditions. Error bars show 95% BCa confidence intervals. Both evaluators show their largest observed one-step increase from ITE to CTX1, whereas later adjacent-condition net changes are smaller. The figure summarizes the primary four-condition study; post-hoc controls are reported in Table II.

### B. Later context increments and effect heterogeneity

For RQ2, the additional one-second-per-side increments beyond CTX1 produced much smaller net changes. InternVL3.5 changed by +0.64 points from CTX1 to CTX2 and by +0.64 from CTX2 to CTX3; Qwen3-VL changed by +0.43 and −0.43 points, respectively. Every later-step BCa interval included zero. The results therefore support an early observed gain followed by little measurable additional net change, rather than establishing that ±1 s is an intrinsically privileged or universally optimal context window.

The endpoint comparison shows the same distinction. InternVL3.5 reached 71.86% at CTX3, **+4.48 points** above ITE (95% BCa CI: **+0.64 to +8.74**). Qwen3-VL returned to 69.08% at CTX3, **+2.99 points** above ITE (95% BCa CI: **−0.21 to +6.18**). These cumulative differences describe the tested endpoints but do not remove the uncertainty surrounding the later one-step increments.

Small net increments also did not imply that individual responses had stabilized. InternVL3.5 recorded 22 wrong→right versus 19 right→wrong transitions from CTX1 to CTX2 and 23 versus 20 from CTX2 to CTX3. Qwen3-VL recorded 17 versus 15 and 10 versus 12, respectively. Later context therefore continued to change target-level judgments in both directions even when those changes largely canceled in aggregate accuracy.

The first increment was also proportionally the largest expansion of visible duration. Mean visible duration increased from 2.92 s at ITE to 4.92 s at CTX1, a **68.6%** increase. The corresponding relative increases were **40.7%** from CTX1 to CTX2 and **28.9%** from CTX2 to CTX3. This provides one plausible explanation for why the first nominal one-second-per-side increment produced the largest observed accuracy change, but the study does not identify relative temporal expansion as the causal mechanism.

An exploratory duration stratification likewise did not show that the CTX1 effect was confined to the shortest targets. For targets ≤2 s, the CTX1−ITE estimates were +3.80 points for InternVL3.5 and −1.27 for Qwen3-VL; for targets >2 s, they were +3.08 and +3.85 points, respectively. The intervals were broad, with only the Qwen3-VL >2 s estimate having a wholly positive interval (**+1.28 to +6.84**). This pattern weakens a simple explanation in which the observed CTX1 gain arises only from recovering evidence immediately outside short annotation boundaries, while remaining exploratory and noncausal.

### C. FM-ITE target-only control

The primary intervention increases both temporal extent and canonical frame count. The post-hoc control therefore asked whether matching the CTX1 frame count while showing only the original target interval could reproduce the CTX1 improvement. We denote this condition **FM-ITE (frame-matched ITE)**. The two post-hoc controls are summarized in Table II: Table II(a) reports the FM-ITE comparison, and Table II(b) reports the text-only control.

**TABLE II**  
**Post-hoc control results**

**(a) FM-ITE target-only control**

| Model | ITE | FM-ITE | CTX1 | FM-ITE − ITE | CTX1 − FM-ITE |
|---|---:|---:|---:|---:|---:|
| InternVL3.5 | 67.38 | 66.31 | 70.58 | −1.07 [−4.05, +1.92] | +4.26 [+0.85, +7.89] |
| Qwen3-VL | 66.10 | 68.02 | 69.08 | +1.92 [−0.64, +4.26] | +1.07 [−1.71, +3.84] |

*Contrasts are computed as the first named condition minus the second, following the comparison sequence ITE → FM-ITE → CTX1.*

**(b) Text-only answer-choice control**

| Model | Text-only accuracy | ITE | ITE−text-only |
|---|---:|---:|---:|
| InternVL3.5 | 47.76 [43.28, 52.24] | 67.38 | +19.62 [+14.07, +25.37] |
| Qwen3-VL | 39.23 [34.75, 43.71] | 66.10 | +26.87 [+21.32, +32.20] |

*Accuracies are percentages; paired differences are percentage points. Bracketed values are 95% BCa confidence intervals.*

The control produced different patterns across the two evaluators. For InternVL3.5, FM-ITE yielded 66.31%, slightly below its 67.38% ITE accuracy, whereas CTX1 reached 70.58%. The **FM-ITE − ITE** difference was −1.07 points (95% BCa CI: −4.05 to +1.92), whereas **CTX1 − FM-ITE** was **+4.26 points** (95% BCa CI: **+0.85 to +7.89**). Thus, for InternVL3.5, matching the CTX1 frame count within the target did not reproduce the CTX1 improvement.

For Qwen3-VL, FM-ITE reached 68.02%, numerically between ITE at 66.10% and CTX1 at 69.08%. However, both paired control intervals included zero: **FM-ITE − ITE** was **+1.92 points [−0.64,+4.26]**, and **CTX1 − FM-ITE** was **+1.07 [−1.71,+3.84]**. The Qwen result therefore does not cleanly separate additional target sampling from adjacent temporal context.

Across evaluators, the defensible conclusion is narrower than either “context alone caused the gain” or “frame count does not matter.” FM-ITE **did not consistently reproduce the CTX1 improvement across models**. The evidence for an adjacent-context contribution is clearer for InternVL3.5, whereas the decomposition remains less resolved for Qwen3-VL.

### D. Text-only answer-choice control

The text-only control tested how much performance was available from the fixed answer strings without visual evidence. As shown in Table II(b), InternVL3.5 achieved 47.76% and Qwen3-VL 39.23%, both above the nominal 33.3% level of a three-choice task. Some answer-choice-only linguistic structure was therefore exploitable.

Visual ITE performance was nevertheless substantially higher. InternVL3.5 improved by **+19.62 points** from text-only to ITE (95% BCa CI: **+14.07 to +25.37**), and Qwen3-VL improved by **+26.87 points** (95% BCa CI: **+21.32 to +32.20**). The controlled task therefore contains detectable linguistic cues but is not explained by answer wording alone.

This distinction is important for interpreting the primary temporal comparison. The answer strings and their order were held fixed for a target across ITE and CTX1–CTX3. Answer-choice structure can influence the absolute difficulty of the task, but it does not itself vary across the paired temporal conditions. The observed within-target context effects therefore remain comparisons of changed visual input under a fixed answer set.

### E. Sensitivity and scoring diagnostics

Exact two-sided McNemar tests were used only as sensitivity diagnostics. For ITE→CTX1, the exact value was \(p=0.0385\) for Qwen3-VL and \(p=0.0722\) for InternVL3.5; all later adjacent-condition comparisons had \(p \geq 0.755\). The difference between the two first-step McNemar results, despite positive paired BCa estimates for both evaluators, reinforces the estimation-first interpretation used throughout the study: effect magnitude, direction, and uncertainty are more informative here than a binary significance label.

Scoring diagnostics also indicate that the Qwen3-VL CTX1 improvement was not solely a formatting effect. Across the 3,752 primary observations, 19 responses (0.51%) were runtime-successful but nonconforming with the required A/B/C output format; all occurred for Qwen3-VL, with 8 at ITE, 4 at CTX1, 3 at CTX2, and 4 at CTX3. All were retained and scored incorrect. Of Qwen3-VL's 27 ITE→CTX1 wrong→right transitions, only three began from a nonconforming ITE response. Descriptively, accuracy among conforming Qwen3-VL responses was 67.25% at ITE (461 responses) and 69.68% at CTX1 (465 responses), so the direction of the observed change was not produced solely by fewer nonconforming outputs at CTX1.

In the post-hoc controls, Qwen3-VL produced seven nonconforming FM-ITE responses, while InternVL3.5 produced none; both models produced fully conforming outputs in the text-only control. These outputs were handled under the same scoring rule as the main experiment.

### F. Implications for human-supervised video review

Taken together, the results identify temporal-context presentation as a consequential input-design variable for controlled surveillance-event judgments. Supplying the first ±1 s of continuous same-video footage improved average accuracy for both evaluated model families, while subsequent expansions produced comparatively little additional net change over the tested horizon. The FM-ITE control further shows that matching CTX1's frame count with target-only footage does not consistently reproduce that improvement across evaluators, and the text-only control shows that visual evidence adds substantial information beyond exploitable answer-choice cues.

For human-supervised video review, this supports evaluating workflows that preserve an identified target while also presenting nearby source footage for tasks such as triage, retrieval, or candidate-description ranking. The evidence does not imply that one context duration is universally optimal, that every adjacent segment is beneficial, or that the observed benchmark gains establish reliability for identity, intent, guilt, evidentiary assessment, or autonomous investigative decisions. Those broader limitations and deployment considerations are addressed in the following section.


## V. Limitations, Ethics, and Future Work

The primary experiment couples temporal extent with frame count under fixed 4 fps sampling. The FM-ITE control directly probes this coupling: matching CTX1's frame count with target-only footage did not consistently reproduce the CTX1 improvement across evaluators, strengthening the interpretation that frame count alone is insufficient to explain the observed gain while leaving the exact contribution of temporal extent, sampling density, and model-specific temporal processing unresolved. Context was also added symmetrically and only to ±3 s, so preceding and following evidence and longer horizons remain open questions. Annotation boundaries, target duration, and the distribution of useful cues within UCA/UCF-Crime may also shape the observed pattern.

The three-option task provides a controlled measure of event-description discrimination rather than open-ended reporting. The text-only control shows that answer wording contains some exploitable linguistic structure, but visual ITE performance is substantially higher for both evaluators and the answer set remains fixed across paired temporal conditions. One researcher reviewed the answer sets, so inter-rater reliability is unavailable, and the uneven category distribution means the aggregate estimates represent the empirical mix of the 469 retained targets. Generalization beyond the two evaluated VLM families and UCA/UCF-Crime should therefore be established through additional models, datasets, camera settings, and event distributions.

UCF-Crime contains sensitive surveillance footage, so the practical interpretation of these results is appropriately human-supervised. TCE provides evidence that temporal-context presentation can matter for controlled event-description judgments and motivates its explicit evaluation in video-review systems. Future work should separate past-only from future-only context, vary temporal span and sampling density more independently, test longer or adaptive horizons, expand model and dataset coverage, use multi-reviewer answer validation and open-ended descriptions, and evaluate whether model-level gains translate into better calibrated and more reliable human review.


## VI. Conclusion

We introduced TCE to measure how progressively revealing continuous same-video context changes VLM judgments about fixed, human-grounded surveillance events. Across 469 targets and 3,752 primary observations, the first ±1 s of adjacent footage improved paired accuracy by about three percentage points for both evaluated model families. Additional one-second-per-side expansions produced little measurable net change over the tested horizon, indicating that the main observed benefit was concentrated near the target event rather than increasing steadily with more context. The FM-ITE control further showed that matching CTX1's frame count with target-only footage did not consistently reproduce the CTX1 gain, while the text-only control confirmed that visual evidence contributed substantially beyond exploitable answer-choice structure. Together, these results establish temporal-context presentation as an important input-design variable for controlled VLM surveillance-event understanding and motivate its explicit evaluation in human-supervised surveillance-video review.


## References

[1] W. Sultani, C. Chen, and M. Shah, “Real-World Anomaly Detection in Surveillance Videos,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 6479–6488, doi: 10.1109/CVPR.2018.00678.

[2] T. Yuan et al., “Towards Surveillance Video-and-Language Understanding: New Dataset, Baselines, and Challenges,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2024, pp. 22052–22061, doi: 10.1109/CVPR52733.2024.02082.

[3] A. Fragomeni, M. Wray, and D. Damen, “ConTra: (Con)text (Tra)nsformer for Cross-Modal Video Retrieval,” in *Computer Vision – ACCV 2022*. Springer, 2023, pp. 451–468, doi: 10.1007/978-3-031-26316-3_27.

[4] H. Zhang et al., “Holmes-VAU: Towards Long-Term Video Anomaly Understanding at Any Granularity,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2025, pp. 13843–13853, doi: 10.1109/CVPR52734.2025.01292.

[5] K. Li et al., “MVBench: A Comprehensive Multi-Modal Video Understanding Benchmark,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2024, pp. 22195–22206, doi: 10.1109/CVPR52733.2024.02095.

[6] Y. Liu et al., “TempCompass: Do Video LLMs Really Understand Videos?” in *Findings of the Association for Computational Linguistics: ACL 2024*, 2024, pp. 8731–8772, doi: 10.18653/v1/2024.findings-acl.517.

[7] H. Wu, D. Li, B. Chen, and J. Li, “LongVideoBench: A Benchmark for Long-Context Interleaved Video-Language Understanding,” in *Advances in Neural Information Processing Systems*, vol. 37, 2024, pp. 28828–28857, doi: 10.52202/079017-0907.

[8] C. Fu et al., “Video-MME: The First-Ever Comprehensive Evaluation Benchmark of Multi-Modal LLMs in Video Analysis,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2025, pp. 24108–24118, doi: 10.1109/CVPR52734.2025.02245.

[9] W. Wang et al., “LVBench: An Extreme Long Video Understanding Benchmark,” in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2025, pp. 22958–22967, doi: 10.1109/ICCV51701.2025.02131.

[10] S. Ren, L. Yao, S. Li, X. Sun, and L. Hou, “TimeChat: A Time-Sensitive Multimodal Large Language Model for Long Video Understanding,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2024, pp. 14313–14323, doi: 10.1109/CVPR52733.2024.01357.

[11] J. Xiao, X. Shang, A. Yao, and T.-S. Chua, “NExT-QA: Next Phase of Question-Answering to Explaining Temporal Actions,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2021, pp. 9777–9786, doi: 10.1109/CVPR46437.2021.00965.

[12] Y. He et al., “VALU: A Benchmark for Video Anomaly Temporal Localization and Understanding at Multiple Semantic Levels,” in *Proc. 64th Annu. Meeting Assoc. Comput. Linguistics (ACL), Vol. 1: Long Papers*, 2026, pp. 1252–1296, doi: 10.18653/v1/2026.acl-long.56.

[13] Z. Wang, H. Wu, J. Tong, and X. Shen, “StreamWatch: Decoupled Streaming Video Understanding for Interpretable Surveillance Anomaly Detection,” *Knowledge-Based Systems*, vol. 353, Art. no. 117173, 2026, doi: 10.1016/j.knosys.2026.117173.

[14] Mistral AI, “Mistral-7B-Instruct-v0.3,” Hugging Face model card, 2024, accessed Dec. 9, 2026. [Online]. Available: https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3

[15] S. Bai et al., “Qwen3-VL Technical Report,” arXiv preprint arXiv:2511.21631, 2025, doi: 10.48550/arXiv.2511.21631.

[16] W. Wang et al., “InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency,” arXiv preprint arXiv:2508.18265, 2025, doi: 10.48550/arXiv.2508.18265.

[17] T. J. DiCiccio and B. Efron, “Bootstrap Confidence Intervals,” *Statistical Science*, vol. 11, no. 3, pp. 189–228, 1996, doi: 10.1214/ss/1032280214.