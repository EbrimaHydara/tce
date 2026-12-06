"""Research-facing report generation using only the revised TCE terminology."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Mapping
from data.processes.common import configured_path, read_csv_rows
from experiments.statistics import CONDITION_FIELDS, PAIRWISE_FIELDS, ABLATION_FIELDS


def generate_report(config: Mapping[str, Any]) -> Path:
    root=configured_path(config,'results_root','experiments/results')
    cond=read_csv_rows(root/'condition_summary.csv',CONDITION_FIELDS); pair=read_csv_rows(root/'pairwise_summary.csv',PAIRWISE_FIELDS)
    stats=json.loads((root/'statistics.json').read_text(encoding='utf-8'))
    lines=['# Temporal Context Evaluation Results','', 'TCE evaluates the same human-grounded target event as continuous same-video bidirectional context expands from ITE to CTX1, CTX2, and CTX3. The main experiment uses the canonical 4 fps global-grid samples.','', '## Main 4 fps results','']
    for model in sorted({r['model'] for r in cond}):
        lines.append(f"### {model}"); lines.append('')
        q=stats['models'][model]['cochran_q']; p=stats['models'][model]['p_value']
        lines.append(f"Cochran's Q across ITE/CTX1/CTX2/CTX3: Q={q:.6g}, p={p:.6g}."); lines.append('')
        lines.append('| Condition | Accuracy | 95% percentile bootstrap CI | Valid / n |'); lines.append('|---|---:|---:|---:|')
        for r in [x for x in cond if x['model']==model]:
            lines.append(f"| {r['condition']} | {r['accuracy']} | [{r['ci_lower']}, {r['ci_upper']}] | {r['valid']} / {r['n']} |")
        lines.append(''); lines.append('| Planned contrast | Delta | 95% CI | Exact McNemar p | Holm p |'); lines.append('|---|---:|---:|---:|---:|')
        for r in [x for x in pair if x['model']==model]:
            lines.append(f"| {r['comparison']} | {r['delta_accuracy']} | [{r['ci_lower']}, {r['ci_upper']}] | {r['p_value']} | {r['holm_p_value']} |")
        lines.append('')
    abl_path=root/'ablation_summary.csv'
    if abl_path.is_file():
        abl=read_csv_rows(abl_path,ABLATION_FIELDS)
        if abl:
            lines += ['## Frame-density sensitivity ablation','', 'The 8 fps analysis uses the predefined 235-target stratified subset and is a robustness analysis, not a third research question or an optimization search.','']
            for model in sorted({r['model'] for r in abl}):
                lines.append(f"### {model}"); lines.append(''); lines.append('| Analysis | Label | Density | Estimate | 95% CI |'); lines.append('|---|---|---:|---:|---:|')
                for r in [x for x in abl if x['model']==model]: lines.append(f"| {r['analysis']} | {r['label']} | {r['sampling_fps']} | {r['estimate']} | [{r['ci_lower']}, {r['ci_upper']}] |")
                lines.append('')
    lines += ['## Interpretation boundary','', 'These benchmark results concern controlled selection of visible event descriptions. They do not establish identity, intent, guilt, legal culpability, courtroom reliability, or autonomous investigative capability.','']
    out=root/'report.md'; out.write_text('\n'.join(lines),encoding='utf-8'); print(f"report -> {out}"); return out
