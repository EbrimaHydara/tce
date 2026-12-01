# TCE Phase 8 Approved Review Package

This package reflects the completed Phase 8 review decision.

- 469/469 targets: researcher visual review passed.
- 469/469 distractor sets: text + visual review passed.
- 38 rows: conservative text corrections applied and stored as `human_status=edited`.
- 431 rows: accepted as generated and stored as `human_status=approved`.
- The 53 previously flagged rows are intentionally accepted unchanged as difficulty/ease variance.
- Raw generated distractors remain unchanged for provenance.
- Final approved answer text is stored in `final_distractor_1` / `final_distractor_2`.

Install from the repository root:

```bash
cd ~/tce
unzip -o ~/Downloads/tce-phase8-approved.zip -d .
python scripts/apply_phase8_approvals.py
```

The script also marks all selected targets approved and appends human validation events without deleting existing validation history.
