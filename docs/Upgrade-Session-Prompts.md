# TCE & AAIML Paper Upgrade Session Init Prompts

## TCE Upgrade Session Init Prompt:

I am uploading:

1. `TCE-Upgrades.md`
2. the latest `tce.zip` repository

Use `TCE-Upgrades.md` as the authoritative implementation guide and the uploaded repository as the authoritative current code/data state.

Implement the entire Group A upgrade in one coherent pass. This includes the frame-matched ITE control, text-only control, cross-study diagnostics, all required statistics/verification outputs, tests, and the agreed CLI commands.

The completed main ITE/CTX1/CTX2/CTX3 experiment is frozen. Do not modify or overwrite its metadata, predictions, scores, statistics, or scientific definition. Keep all new controls and diagnostics isolated as specified in the guide.

Inspect the actual uploaded repository before editing and adapt the implementation to its current structure rather than assuming an earlier copy.

Run all non-GPU/unit/static checks that are possible in your environment. Do not attempt the full VLM experiments if CUDA is unavailable.

When implementation is complete:

- give me the upgraded `tce.zip` to download;
- report the files added or modified;
- confirm that frozen main-study files/results were not changed;
- report the tests you ran;
- give me the exact CUDA smoke-test commands to run locally in my existing `tce_env` conda environment;
- after the smoke tests, give me the exact full commands for the frame-matched control, text-only control, analyses, and `tce experiments diagnostics`;
- tell me where every resulting output will be written.

Do not implement only part of Group A and defer the rest. Complete the full code change set in this session before packaging the upgraded repository.


## AAIML Paper Upgrade Session Init Prompt:

I am uploading:

1. `AAIML-Paper-Upgrades.md`
2. the latest executed upgraded `tce.zip`, containing all completed Group A control and diagnostic results
3. the latest AAIML V2 LaTeX package
4. the latest AAIML V2 Word manuscript
5. the latest AAIML V2 PDF
6. the latest AAIML V2 Markdown manuscript

Use `AAIML-Paper-Upgrades.md` as the authoritative manuscript-revision guide.

Treat the executed `tce.zip` as authoritative for all experimental results, control results, diagnostics, prompts/model behavior, and figure assets. Treat the uploaded V2 manuscript files as the current paper starting point.

First verify that the Group A frame-matched control, text-only baseline, and diagnostics are complete and internally consistent, and extract the authoritative manuscript-facing values from the repository.

Then implement the entire Group B revision in one coherent pass. Integrate all Group A evidence and all required supervisor/Claude corrections described in the guide. Do not invent or copy numerical results from memory when they can be read from the repository.

Maintain:

- the frozen four-condition main-study results;
- the agreed stronger contribution framing;
- the agreed narrative-tense system;
- the current Table VI caption exactly;
- IEEE figure/table citation and placement rules;
- double-blind anonymity;
- the six-page submission limit;
- sufficient first-page author-block reserve for camera-ready;
- identical scholarly content across LaTeX/PDF/Word/Markdown.

Use the actual latest repository figure assets.

After revising, compile and visually inspect the PDF, audit every figure/table callout and float position, run a private author-restored camera-ready footprint check, verify that it still remains within six pages, synchronize all four manuscript formats, and perform final QA.

Return the final anonymous PDF, LaTeX package, Word manuscript, Markdown manuscript/package, QA report, and publication-ready bundle, with a concise summary of the substantive changes.