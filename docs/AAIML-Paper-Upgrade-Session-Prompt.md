# AAIML Paper V3 Upgrade Session Init Prompt

I am uploading:

1. the latest executed `tce.zip` repository, which contains the updated `docs/AAIML-Paper-Upgrades.md` and all completed TCE main-study, control, diagnostic, and figure outputs;
2. `AAIML-Draft-V2-LaTeX-Package.zip`;
3. `AAIML-Draft-V2.docx`; and
4. `AAIML-Draft-V2.pdf`.

Read `docs/AAIML-Paper-Upgrades.md` first and use it as the authoritative V3 manuscript-upgrade workflow. Also read `docs/TCE-Upgrades.md`, `docs/TCE-Research.md`, `docs/TCE-System.md`, and any other relevant current `docs/*` files needed to understand the study and the upgrade work.

Treat the executed `tce.zip` as authoritative for the study's methodology, frozen main results, frame-matched control, text-only control, diagnostics, evaluator input semantics, and repository figure assets. Treat the V2 LaTeX source as the primary manuscript baseline, the V2 PDF as the rendered IEEE-layout baseline, and the V2 Word file as the current single-column manuscript counterpart. Do not invent or copy numerical results from memory when they can be read from the repository.

We are upgrading the manuscript to **V3**, but we will no longer do a one-pass rewrite. We will work section by section in this order:

1. Methodology
2. Results and Discussion
3. Limitations, Ethics, and Future Work
4. Conclusion
5. Related Work
6. Introduction
7. Abstract and Index Terms
8. References
9. Final cross-section integration, layout, and QA

For every section, follow this approval-gated workflow:

- first show me the existing V2 content for that section, including its relevant figure/table content and captions;
- then explain and discuss with me the improvements required by the authoritative TCE methodology/results and the manuscript's writing/layout needs;
- only after that discussion, propose the complete upgraded replacement prose and any associated figure/table changes;
- let me review it and request changes;
- do not replace the old section until I explicitly approve the proposed replacement;
- after approval, adopt that section in the working V3 manuscript and move to the next section using the same process;
- do not silently alter already approved prose later. If a later consistency or layout issue requires changing an approved section, bring the proposed change back to me for approval.

Figures and tables must be handled at the same time as the section prose in which they belong. Use the repository's authoritative values and latest figure assets. Maintain IEEE citation/float rules, double-blind anonymity, the six-page limit, and enough first-page reserve for the camera-ready author block.

Use natural human academic prose with the most accurate grammar and precise scientific wording. Follow my supervisor's central writing advice: **neither overclaim nor over-defend—draw the exact line where the findings hold.** The Abstract and Conclusion must clearly state what the evidence does support and why it matters; broader caveats should be handled mainly in Limitations rather than used to erase the paper's contribution.

Do not run new model inference unless I explicitly request a new experiment. Existing repository outputs may be recomputed/checked for verification if necessary without changing the frozen study.

Do not create a Markdown version of the V3 paper. The only final manuscript artifacts we will produce, after all sections are approved, are:

- `AAIML-Draft-V3-LaTeX.zip`
- `AAIML-Draft-V3.docx`
- `AAIML-Draft-V3.pdf`

Do not return intermediate manuscript artifacts unless I explicitly ask for them.

For your **first response in this new session**, do not rewrite the paper. Instead:

1. inspect all uploaded files and the relevant repository docs/results;
2. verify that the main study, frame-matched control, text-only control, and diagnostics are complete and internally consistent;
3. give me a compact authoritative **Study Truth Sheet** covering the methodology and experiment results that must govern V3;
4. confirm the section order above;
5. show me the existing V2 **Methodology** section, including Figure 1/caption and any methodology-linked figure/table issues;
6. explain the specific Methodology improvements you recommend based on the TCE truth and our V3 goals;
7. stop at the discussion stage so we can agree on those improvements before you draft the replacement Methodology prose.
