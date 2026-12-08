# AAIML Paper Upgrades — Group B Manuscript Integration Guide

**Purpose:** Authoritative handoff for the final AAIML manuscript revision after all Group A repository controls and diagnostics have been executed.

**Paper:** *Human-Grounded Evaluation of Temporal Context for Criminal Justice Event Profiling with Vision-Language Models*

**Deadline context:** AAIML submission deadline is 10 December 2026 (time unspecified; conference is in Japan).

## 1. What to upload in the Group B manuscript session

Upload together:

1. this `AAIML-Paper-Upgrades.md` guide;
2. the **latest executed upgraded `tce.zip`**, including completed Group A control results and diagnostics;
3. the latest AAIML **LaTeX package** (V2 source);
4. the latest AAIML **Word `.docx`** manuscript;
5. the latest AAIML **PDF** manuscript;
6. the latest AAIML **Markdown `.md`** manuscript.

The executed upgraded repository is authoritative for all numerical results, diagnostic values, prompts/model behavior, and figure assets. The four paper representations must be synchronized to the same scholarly content.

Direct user instructions in the new session override this guide if a conflict arises.

## 2. Required outcome of the Group B session

Implement **all Group B manuscript revisions in one coherent revision pass** after first verifying the Group A outputs.

Return synchronized:

- anonymous six-page IEEE PDF;
- LaTeX package;
- single-column Word manuscript;
- Markdown manuscript/package;
- QA report;
- publication-ready bundle.

Also run a private camera-ready footprint check with the author block restored and verify that it remains within the conference page limit.

Do not run new model inference in Group B unless the user explicitly requests it. Group B should consume the completed Group A evidence.

## 3. Frozen main-study facts that must remain correct

The main four-condition experiment remains:

- 469 human-grounded targets from 469 distinct UCA/UCF-Crime source videos;
- 13 anomalous/crime categories;
- ITE, CTX1 (±1 s), CTX2 (±2 s), CTX3 (±3 s);
- fixed source-time 4 fps main-study sampling;
- two evaluators: Qwen3-VL-4B-Instruct and InternVL3.5-8B;
- 469 × 4 × 2 = 3,752 main model-trial observations;
- nonconforming main responses retained and scored incorrect;
- main paired analysis uses target-level BCa intervals with 10,000 resamples and seed 42.

The new frame-matched and text-only experiments are **separate post-hoc controls** and must not be presented as if they were part of the original four-condition primary design.

## 4. First action in Group B: verify Group A evidence

Before changing prose, inspect the executed upgraded repo and verify:

- frame-matched control is complete for both models;
- text-only control is complete for both models;
- `tce experiments diagnostics` outputs exist and are internally consistent;
- the main frozen predictions/scores still match the original study;
- there are no unresolved control runtime failures;
- all manuscript-facing numbers are taken from repository outputs, not copied from chat memory.

Extract a compact authoritative result sheet before editing.

## 5. Supervisor priority 1 — state the finding positively

The current/previous abstract and conclusion language ending with a caveat such as:

> “...should be interpreted as a dataset-and-model-specific empirical pattern rather than a universal context rule.”

must not remain as the main concluding finding.

The supervisor's point is that calibration is not withdrawal. State what the study found first; move broader scope/generalizability caveats to Limitations.

Before including the frame-matched result, a model sentence was:

> Adding ±1 s of adjacent footage raised accuracy by about 3 points for both models, whereas extending the context to ±3 s produced no measurable further gain (later one-second increments between −0.43 and +0.64 points, with intervals spanning zero).

In the final paper, update this statement with the actual Group A frame-matched result and text-only evidence where appropriate.

The Abstract's final empirical sentence must include the frame-matched-control outcome because that control directly addresses whether the CTX1 gain can be explained by frame count alone.

The Conclusion must mirror the evidence but not repeat the Abstract verbatim.

## 6. Supervisor priority 2 — integrate the frame-matched ITE control

This is now a required result.

Add a clearly labeled **frame-count control** outside the main four-condition design.

At minimum report, for both models:

- frame-matched ITE accuracy;
- `frame-matched ITE - ITE` paired difference and 95% BCa interval;
- `CTX1 - frame-matched ITE` paired difference and 95% BCa interval;
- enough methodological detail to make clear that the control uses only `[ts, te)` but matches the target's CTX1 frame count;
- any nonconforming-response counts relevant to the control.

Interpret according to the actual outcome:

- **If frame-matched ITE stays near ITE:** the CTX1 gain is not explained merely by additional frame count.
- **If frame-matched ITE approaches CTX1:** denser target sampling explains much of the observed gain.
- **If frame-matched ITE lies between them:** both denser within-target sampling and adjacent context appear to contribute.

Do not force a preferred story; report what the control actually shows.

The control outcome must update:

- Abstract;
- Results/Discussion (preferably Sec. IV-C or a compact dedicated frame-count-control subsection);
- Limitations;
- Conclusion;
- Contributions if it materially strengthens the experimental contribution.

## 7. Supervisor priority 3 — relative temporal expansion explanation

Add one concise sentence in the RQ2 discussion explaining that the first ±1 s increment is also the largest **relative** expansion of visible duration.

Use values recomputed by Group A diagnostics. The current study is expected to be approximately:

- mean ITE: 2.92 s;
- CTX1: 4.92 s, about +68% relative to ITE;
- CTX2 adds about +41% relative to CTX1;
- CTX3 adds about +29% relative to CTX2.

State this as an explanation compatible with the observed pattern, not as a proven mechanism.

## 8. Integrate the text-only baseline

The text-only control is required Group A evidence and should no longer appear merely as an untested limitation.

Report for each model:

- text-only accuracy;
- uncertainty interval;
- paired comparison with ITE if produced by Group A;
- any material nonconforming-response behavior.

Interpret what it says about answer-choice-only cues.

If text-only accuracy is materially above chance, acknowledge that some answer sets contain exploitable linguistic structure. If it is near chance, state that the three-option task is not readily solved from option wording alone. If model behavior differs, describe the difference cautiously.

Do not imply the text-only baseline validates open-ended video understanding; it only probes answer-choice-only information in this controlled MCQ task.

## 9. Integrate diagnostic transition results

Update the target-level transition/error analysis using Group A diagnostics.

At minimum include or discuss:

- ITE→CTX1 wrong→right / right→wrong;
- CTX1→CTX2 wrong→right / right→wrong;
- CTX2→CTX3 wrong→right / right→wrong;
- total changed responses at each step where useful;
- Qwen count of ITE→CTX1 wrong→right transitions that began from a nonconforming ITE response.

The purpose is to distinguish a near-zero **net** later increment from the possibility that many individual answers still change in both directions.

Retain the existing interpretation that context is heterogeneous at the target level.

## 10. McNemar sensitivity check

Use the exact McNemar values generated by Group A diagnostics.

The paper remains estimation-first: paired accuracy differences and BCa intervals are the primary analysis. McNemar is a sensitivity/diagnostic check, not a replacement analysis.

If the exact McNemar result for InternVL3.5 remains around the previously noted threshold while the BCa interval barely excludes zero, report this transparently and avoid binary “significant/not significant” rhetoric.

Prefer wording such as:

- “accuracy was higher at CTX1”; or
- “adding CTX1 was associated with higher accuracy”

rather than implying stronger inferential certainty than the full evidence supports.

At the same time, follow the supervisor's priority: do not erase the observed approximately three-point gain by ending the paper with only a universality caveat.

## 11. Verify and update the duration analysis

Use Group A diagnostics to:

1. verify the existing ≤2 s / >2 s Table V values and BCa intervals, including the Qwen >2 s upper endpoint previously reported as `+6.84`;
2. add or discuss the exploratory **median-duration split**;
3. justify why the 2 s split was examined (for example, because CTX1 approximately doubles the visual-frame count for the shortest targets, if supported by the authoritative outputs);
4. avoid saying the duration stratification itself “shows” heterogeneity if the stratum-difference evidence does not support that claim.

If the existing `+6.84` value is reproduced by the BCa implementation, keep it; do not “correct” it merely because it is not an integer target-count fraction.

A useful secondary observation, if still supported, is that greater ITE frame count alone does not monotonically imply greater ITE accuracy. Keep this cautious because event type and other target properties are confounded.

## 12. Timing/target-interval semantics

Use `timing_input_notes.md` or equivalent Group A diagnostic output to clarify what each evaluator actually receives.

The manuscript must accurately distinguish:

- target interval stated in seconds in the prompt;
- Qwen video FPS metadata;
- InternVL ordered frame presentation and whether it receives FPS/timestamps;
- the special effective-FPS handling in the frame-matched Qwen control.

If InternVL cannot directly map the prompt's seconds to frame indices because no FPS/timestamps are exposed to it, acknowledge that limitation rather than implying exact temporal-boundary awareness.

## 13. Answer-set construction and examples

Retain publication-level provenance:

> Two plausible alternatives were initially drafted with Mistral-7B-Instruct-v0.3 and then reviewed by one researcher against the target footage. Of 469 answer sets, 431 were accepted as generated and 38 were edited. The retained UCA annotation remained the correct answer in every case.

Do not restore implementation-stage distractor-generation provenance such as revision hashes, prompt-version identifiers, hardware/runtime information, generation-attempt counts, or other low-level settings.

### Replace the weak second example

Do not use the previous “Two men had a quarrel” versus “Two men had a heated debate” example if it cannot be distinguished visually from silent surveillance footage.

Select a replacement from the authoritative repository. Before describing it as visually discriminable, inspect the actual target footage/frames. The example should demonstrate plausible but observably incorrect alternatives without requiring audio, intent, or hidden context.

## 14. Model citations

Add appropriate scholarly/model references for:

- Qwen3-VL-4B-Instruct;
- InternVL3.5-8B;
- Mistral-7B-Instruct-v0.3.

Verify bibliographic details from authoritative current sources before insertion.

The user previously ruled out code-level provenance clutter. Do not add revision hashes, prompt IDs, hardware/runtime details, or similar implementation identifiers merely for provenance.

Keep inference description publication-level and scientifically necessary. If low-level settings conflict with the user's explicit exclusions, do not reintroduce them unless the user explicitly changes that instruction.

## 15. Remove internal/workflow language

Remove manuscript phrases such as:

- “V1 targets” → use “the 469 targets” or simply “targets”;
- “the evidence package identified...” → use normal scientific prose such as “We also identified...”.

No internal version/work-document terminology should appear in the submission manuscript.

## 16. Reduce repetition and recover space

The current six-page draft is full. Create room by removing duplicated explanation rather than shrinking fonts or margins.

Specifically inspect repetition of:

- nonconforming counts across Methods, Results, and Table VI;
- seconds/frame-count coupling across too many sections;
- Mistral and sole-reviewer details repeated in Limitations;
- repeated bootstrap/resampling explanation;
- overly long practical-implications prose.

Keep the necessary information once in the most appropriate location and refer back only when interpretation requires it.

The practical subsection should preferably be one compact paragraph under:

**Implications for Context-Aware Investigative Video Review**

It may discuss human-supervised triage, retrieval, candidate-description support, preservation of original footage, auditability, and qualified human oversight, but must not claim deployment safety, forensic reliability, guilt/intent inference, courtroom reliability, or autonomous enforcement.

## 17. Contributions framing

Do not return to the weak “protocol / dataset / result” contribution list.

Preserve the stronger conceptual structure:

1. **Experimental formulation:** temporal context is treated as a controlled variable while target judgment, answers, option order, instruction, and main sampling policy are held fixed.
2. **Human-grounded paired evidence:** 469 distinct real surveillance targets across 13 anomalous-event categories evaluated repeatedly under controlled conditions.
3. **Empirical characterization:** characterize where context changes model judgments, now strengthened by the frame-count and text-only controls and target-level diagnostics.

Update contribution 3 according to the actual Group A findings. Do not claim the control proves more than it does.

## 18. Narrative tense

Maintain the agreed tense system throughout the final rewrite:

- **Introduction:** present for the current problem; past/present-perfect for prior studies as appropriate.
- **Contributions:** present.
- **Related Work:** past for what individual studies did; present for enduring implications.
- **Methodology:** past for completed experimental actions; present for mathematical/design definitions and figure/table descriptions.
- **Results/Discussion:** present for reported results and interpretation; past for actions such as “we stratified” or “we ran the control.”
- **Limitations:** present.
- **Conclusion:** past for what the study did/observed; present for what the evidence supports.

## 19. Figures/tables and IEEE placement

Audit every figure/table in the compiled PDF.

Required rule:

- first in-text citations occur in numerical order;
- each figure/table is explicitly cited;
- first textual callout should precede the rendered float where feasible;
- floats should be as close as possible to their first mention;
- figure captions below figures;
- table titles/captions above tables.

Keep the existing **Table VI caption exactly**:

> **Nonconforming A/B/C responses retained as incorrect.**

For Fig. 1, top-of-page placement is allowed and desirable if it can be moved closer to its first callout without harming the six-page layout. Do not place Fig. 1 before its first citation.

Use the actual latest figure assets from the executed `tce.zip`, not reconstructed images.

## 20. Abstract and Conclusion requirements

### Abstract

The final Abstract should contain, compactly:

- temporal-context motivation;
- 469-target paired main design;
- four main conditions;
- two evaluated VLMs;
- observed CTX1 gain;
- small/uncertain later increments;
- frame-matched-control result;
- text-only result only if it materially aids the central interpretation and space permits.

End on the substantive empirical result, not on a sentence whose main function is to disclaim universality.

### Conclusion

The Conclusion should:

- state what was done and observed;
- incorporate what the frame-count control establishes or fails to establish;
- retain the later-increment finding;
- keep operational implications bounded;
- move generalization caveats primarily to Limitations.

## 21. Limitations to retain/update

The final Limitations should cover, as applicable after Group A:

- only two VLMs and one dataset;
- controlled three-option discrimination rather than open-ended reporting;
- symmetric context does not separate preceding/following evidence;
- horizon stops at ±3 s;
- target-level annotation-boundary uncertainty;
- possible model/dataset cue-distribution effects;
- relative size of temporal increments;
- what the frame-count control did and did not isolate;
- remaining answer-choice linguistic cues after the text-only baseline;
- one human reviewer/no inter-rater agreement;
- unknown foundation-model training overlap;
- whether UCA descriptions may reflect information seen outside the annotated target interval, unless target-only validation directly rules this out;
- model-specific ability to interpret target-time information from the supplied visual representation.

Avoid repeating the same limitation in multiple sections.

## 22. Minor editorial fixes to apply during the final pass

Where still present:

- “two off-the-shelf VLM families” → “two off-the-shelf VLMs”;
- “all 13 represented anomalous-event categories” → “all 13 anomalous-event categories”;
- merge standalone one-sentence Results callouts where doing so improves flow;
- remove unnecessary bolding from ordinary statistical prose;
- use proper mathematical minus signs in rendered tables;
- avoid a standalone bold “3,752 observations” sentence;
- keep table/figure callouts natural rather than as isolated filler sentences.

Do not redesign Fig. 2 unless necessary for correctness or explicitly requested; priority is integrating the new controls within the deadline.

## 23. Six-page and double-blind constraints

The anonymous submission must remain within six pages.

Do not obtain space by:

- reducing fonts below the template;
- shrinking margins;
- exploiting removed author information to consume the camera-ready author-block reserve;
- deleting necessary evidence merely to preserve decorative spacing.

Instead recover space through de-duplication and concise tabulation.

Double-blind submission must contain no author names, affiliations, email, or identifying PDF metadata.

### Private camera-ready footprint check

Compile a private version restoring:

- Ebrima Hydara, Masato Kikuchi, and Tadachika Ozono;
- Nagoya Institute of Technology;
- correspondence email from the existing camera-ready author block.

Verify that restoring the author block still does **not** create page 7 after all Group B additions.

Do not distribute the private author-restored version as the anonymous submission.

## 24. Cross-format synchronization

The LaTeX source/package is the submission-layout source and the PDF must be compiled from it.

The Markdown and Word manuscripts must contain the same scholarly content:

- title;
- abstract/index terms;
- section/subsection text;
- equations/statistical statements;
- figure/table callouts and captions;
- table values;
- citations/reference numbering;
- limitations/conclusion.

Word remains single-column.

If Paperpal is used after this revision, treat its corrected Word file as the temporary textual source of truth, review changes manually, and propagate accepted changes back to LaTeX/Markdown/PDF before final submission.

## 25. Required final QA

Before returning the final bundle, verify:

### Science/numbers

- all main numbers match frozen main results;
- all new control numbers match executed Group A outputs;
- frame-matched and text-only controls are clearly separated from the main design;
- McNemar and BCa statements are internally consistent;
- Table V endpoint is verified rather than guessed;
- nonconforming counts and transitions are correct;
- relative-expansion percentages are recomputed from authoritative data.

### Writing

- no “V1”, “evidence package”, or internal workflow language;
- claims remain substantive but calibrated;
- narrative tense is consistent;
- repeated material is removed;
- practical implications remain human-supervised and bounded.

### IEEE/layout

- exactly six pages anonymous;
- every figure/table cited;
- first citations in numerical order;
- callout precedes float where feasible;
- Table VI caption unchanged;
- figures use repository assets;
- no clipping/overlap/illegible tables;
- page 6 visually inspected;
- private author-restored footprint still six pages.

### Double blind

- no author names/affiliation/email in anonymous paper;
- PDF metadata author/contact fields blank where required.

### Parity

- LaTeX/PDF/Word/Markdown scholarly content synchronized.

## 26. Required deliverables from Group B

Return clearly linked files for:

1. final anonymous six-page PDF;
2. final LaTeX package;
3. final single-column Word manuscript;
4. final Markdown manuscript/package;
5. final QA report;
6. publication-ready bundle.

Also give a concise change summary identifying how the new frame-matched control, text-only baseline, diagnostics, and supervisor-priority claim revisions changed the paper.

## 27. Initial prompt for the Group B manuscript session

Use the prompt supplied with this guide when opening the new session. This guide defines the required manuscript work; the executed upgraded repository is the numerical/evidence authority and the uploaded V2 manuscript files are the layout/content starting point.
