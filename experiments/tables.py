"""Compact Markdown tables generated from TCE statistical summaries."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping
from data.processes.common import configured_path, read_csv_rows
from experiments.statistics import CONDITION_FIELDS, PAIRWISE_FIELDS, ABLATION_FIELDS


def generate_tables(config: Mapping[str, Any]) -> dict[str, Path]:
    root=configured_path(config,'results_root','experiments/results')
    cond=read_csv_rows(root/'condition_summary.csv',CONDITION_FIELDS); pair=read_csv_rows(root/'pairwise_summary.csv',PAIRWISE_FIELDS)
    lines=['# TCE Main Results','', '| Model | ITE | CTX1 | CTX2 | CTX3 |','|---|---:|---:|---:|---:|']
    for model in sorted({r['model'] for r in cond if r['scope']=='main'}):
        m={r['condition']:r for r in cond if r['model']==model and r['scope']=='main'}
        lines.append(f"| {model} | {m['ITE']['accuracy']} | {m['CTX1']['accuracy']} | {m['CTX2']['accuracy']} | {m['CTX3']['accuracy']} |")
    lines += ['', '| Model | Contrast | Delta | 95% CI | Holm p |','|---|---|---:|---:|---:|']
    for r in pair:
        lines.append(f"| {r['model']} | {r['comparison']} | {r['delta_accuracy']} | [{r['ci_lower']}, {r['ci_upper']}] | {r['holm_p_value']} |")
    main=root/'main_results.md'; main.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    abl_path=root/'ablation_summary.csv'; abl=root/'ablation_results.md';
    if abl_path.is_file():
        ar=read_csv_rows(abl_path,ABLATION_FIELDS); out=['# TCE Frame-Density Sensitivity Ablation','']
        if ar:
            out += ['| Model | Analysis | Label | Density | Estimate | 95% CI |','|---|---|---|---:|---:|---:|']
            for r in ar: out.append(f"| {r['model']} | {r['analysis']} | {r['label']} | {r['sampling_fps']} | {r['estimate']} | [{r['ci_lower']}, {r['ci_upper']}] |")
        else: out.append('No complete 8 fps ablation results are available yet.')
        abl.write_text('\n'.join(out)+'\n',encoding='utf-8')
    return {'main':main,'ablation':abl}
