"""Paired statistical analysis for the four-condition TCE design."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence
import numpy as np

from data.processes.common import CONDITIONS, TCEError, configured_path, format_float, project_seed, read_csv_rows, write_csv_atomic
from data.processes.targets import load_ablation_targets, load_targets
from experiments.scoring import SCORE_FIELDS, score_results

COMPARISONS = (
    ("CTX1_vs_ITE", "CTX1", "ITE"),
    ("CTX2_vs_CTX1", "CTX2", "CTX1"),
    ("CTX3_vs_CTX2", "CTX3", "CTX2"),
    ("CTX3_vs_ITE", "CTX3", "ITE"),
)
CONDITION_FIELDS = ("model", "sampling_fps", "scope", "condition", "n", "correct", "valid", "invalid", "accuracy", "ci_lower", "ci_upper")
PAIRWISE_FIELDS = ("model", "sampling_fps", "scope", "comparison", "first", "second", "n", "delta_accuracy", "ci_lower", "ci_upper", "gain", "loss", "mcnemar_statistic", "p_value", "holm_p_value", "significant")
ABLATION_FIELDS = ("model", "analysis", "label", "sampling_fps", "n", "estimate", "ci_lower", "ci_upper", "p_value", "holm_p_value")


def cochran_q(binary: np.ndarray) -> tuple[float, float]:
    if binary.ndim != 2 or binary.shape[1] != 4:
        raise TCEError("Cochran's Q requires an n×4 paired binary matrix for ITE/CTX1/CTX2/CTX3")
    k = 4; col = binary.sum(axis=0, dtype=np.float64); row = binary.sum(axis=1, dtype=np.float64)
    total = float(col.sum()); denominator = float(k * total - np.square(row).sum())
    if denominator <= 0: return 0.0, 1.0
    numerator = float((k - 1) * (k * np.square(col).sum() - total * total))
    q = max(0.0, numerator / denominator)
    # chi-square survival for df=3 = Q(3/2, q/2)
    z = q / 2.0
    p = math.erfc(math.sqrt(z)) + (2.0 / math.sqrt(math.pi)) * math.sqrt(z) * math.exp(-z)
    return q, min(1.0, max(0.0, p))


def _binomial_cdf(k: int, n: int) -> float:
    if k < 0: return 0.0
    if k >= n: return 1.0
    numerator = sum(math.comb(n, i) for i in range(k + 1))
    return float(numerator / (2 ** n))


def mcnemar_exact(first: np.ndarray, second: np.ndarray) -> tuple[float, float, int, int]:
    if first.shape != second.shape: raise TCEError("McNemar inputs must have identical shape")
    loss = int(np.sum((first == 0) & (second == 1)))
    gain = int(np.sum((first == 1) & (second == 0)))
    discordant = gain + loss
    if discordant == 0: return 0.0, 1.0, gain, loss
    statistic = float((gain - loss) ** 2 / discordant)
    p = min(1.0, 2.0 * _binomial_cdf(min(gain, loss), discordant))
    return statistic, p, gain, loss


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    m = len(p_values); order = sorted(range(m), key=lambda i: (float(p_values[i]), i)); adjusted = [1.0] * m; running = 0.0
    for rank, idx in enumerate(order):
        candidate = min(1.0, (m - rank) * float(p_values[idx])); running = max(running, candidate); adjusted[idx] = running
    return adjusted


def _matrix(rows: Sequence[Mapping[str, str]], target_ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    mapping = {(row["target_id"], row["condition"]): row for row in rows}
    scores = np.zeros((len(target_ids), 4), dtype=np.int8); valid = np.zeros_like(scores)
    for i, tid in enumerate(target_ids):
        for j, cond in enumerate(CONDITIONS):
            row = mapping.get((tid, cond))
            if row is None: raise TCEError(f"Missing paired score row for {tid}/{cond}")
            if row["runtime_success"].lower() != "true" or row["correct"] == "":
                raise TCEError(f"Runtime failure prevents paired statistics for {tid}/{cond}")
            scores[i, j] = int(row["correct"]); valid[i, j] = 1 if row["valid_parse"].lower() == "true" else 0
    return scores, valid


def _bootstrap(scores: np.ndarray, *, resamples: int, confidence: float, seed: int) -> tuple[np.ndarray, float, float]:
    rng = np.random.default_rng(seed); n = scores.shape[0]
    idx = rng.integers(0, n, size=(resamples, n), endpoint=False)
    acc = scores[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return acc, alpha, 1.0 - alpha


def _fmt(v: float) -> str: return format_float(float(v))


def analyze_results(config: Mapping[str, Any]) -> dict[str, Path]:
    results_root = configured_path(config, "results_root", "experiments/results"); results_root.mkdir(parents=True, exist_ok=True)
    score_path = results_root / "scores.csv"
    if not score_path.is_file(): score_results(config)
    rows = read_csv_rows(score_path, SCORE_FIELDS)
    main_targets = [row["target_id"] for row in load_targets(config)]
    models = sorted({row["model"] for row in rows if row["sampling_fps"] == "4"})
    if not models: raise TCEError("No 4 fps scored model rows are available")
    bcfg = config.get("statistics", {}).get("bootstrap", {}); resamples = int(bcfg.get("resamples", 10000)); conf = float(bcfg.get("confidence_level", 0.95)); seed = int(bcfg.get("seed", project_seed(config)))
    condition_rows: list[dict[str, str]] = []; pair_rows: list[dict[str, str]] = []; stats_json: dict[str, Any] = {"bootstrap": {"resamples": resamples, "confidence_level": conf, "method": "percentile", "seed": seed}, "models": {}}

    for model in models:
        group = [row for row in rows if row["model"] == model and row["sampling_fps"] == "4" and row["target_id"] in set(main_targets)]
        scores, valid = _matrix(group, main_targets)
        boot, loq, hiq = _bootstrap(scores, resamples=resamples, confidence=conf, seed=seed)
        q, qp = cochran_q(scores); stats_json["models"][model] = {"cochran_q": q, "p_value": qp, "n": len(main_targets)}
        means = scores.mean(axis=0)
        for j, cond in enumerate(CONDITIONS):
            ci = np.quantile(boot[:, j], [loq, hiq])
            condition_rows.append({"model":model,"sampling_fps":"4","scope":"main","condition":cond,"n":str(len(main_targets)),"correct":str(int(scores[:,j].sum())),"valid":str(int(valid[:,j].sum())),"invalid":str(int(len(main_targets)-valid[:,j].sum())),"accuracy":_fmt(means[j]),"ci_lower":_fmt(ci[0]),"ci_upper":_fmt(ci[1])})
        temp=[]; pvals=[]
        for name, first, second in COMPARISONS:
            a=CONDITIONS.index(first); b=CONDITIONS.index(second); stat,p,gain,loss=mcnemar_exact(scores[:,a],scores[:,b]); diff=means[a]-means[b]; bootdiff=boot[:,a]-boot[:,b]; ci=np.quantile(bootdiff,[loq,hiq])
            temp.append((name,first,second,stat,p,gain,loss,diff,ci)); pvals.append(p)
        adj=holm_adjust(pvals)
        for item, ap in zip(temp,adj):
            name,first,second,stat,p,gain,loss,diff,ci=item
            pair_rows.append({"model":model,"sampling_fps":"4","scope":"main","comparison":name,"first":first,"second":second,"n":str(len(main_targets)),"delta_accuracy":_fmt(diff),"ci_lower":_fmt(ci[0]),"ci_upper":_fmt(ci[1]),"gain":str(gain),"loss":str(loss),"mcnemar_statistic":_fmt(stat),"p_value":_fmt(p),"holm_p_value":_fmt(ap),"significant":str(ap<0.05).lower()})

    condition_path=results_root/'condition_summary.csv'; pair_path=results_root/'pairwise_summary.csv'; stats_path=results_root/'statistics.json'
    write_csv_atomic(condition_path,CONDITION_FIELDS,condition_rows); write_csv_atomic(pair_path,PAIRWISE_FIELDS,pair_rows); stats_path.write_text(json.dumps(stats_json,indent=2)+"\n",encoding='utf-8')

    # Secondary 8 fps ablation, generated only when complete rows exist.
    ablation_rows: list[dict[str,str]]=[]; abl_ids=[r['target_id'] for r in load_ablation_targets(config)]; abl_set=set(abl_ids)
    for model in sorted({row['model'] for row in rows if row['sampling_fps']=='8'}):
        g8=[r for r in rows if r['model']==model and r['sampling_fps']=='8' and r['target_id'] in abl_set]
        g4=[r for r in rows if r['model']==model and r['sampling_fps']=='4' and r['target_id'] in abl_set]
        if len(g8) != len(abl_ids)*4 or len(g4) != len(abl_ids)*4: continue
        s4,_=_matrix(g4,abl_ids); s8,_=_matrix(g8,abl_ids)
        boot4,loq,hiq=_bootstrap(s4,resamples=resamples,confidence=conf,seed=seed); boot8,_,_=_bootstrap(s8,resamples=resamples,confidence=conf,seed=seed)
        # Same seed => identical resample indices, preserving density pairing.
        for fps,s,b in ((4,s4,boot4),(8,s8,boot8)):
            means=s.mean(axis=0)
            for j,cond in enumerate(CONDITIONS):
                ci=np.quantile(b[:,j],[loq,hiq]); ablation_rows.append({"model":model,"analysis":"condition_accuracy","label":cond,"sampling_fps":str(fps),"n":str(len(abl_ids)),"estimate":_fmt(means[j]),"ci_lower":_fmt(ci[0]),"ci_upper":_fmt(ci[1]),"p_value":"","holm_p_value":""})
            for name,first,second in COMPARISONS:
                a=CONDITIONS.index(first); bb=CONDITIONS.index(second); diff=means[a]-means[bb]; bd=b[:,a]-b[:,bb]; ci=np.quantile(bd,[loq,hiq]); ablation_rows.append({"model":model,"analysis":"context_contrast","label":name,"sampling_fps":str(fps),"n":str(len(abl_ids)),"estimate":_fmt(diff),"ci_lower":_fmt(ci[0]),"ci_upper":_fmt(ci[1]),"p_value":"","holm_p_value":""})
        pvals=[]; density_items=[]
        for j,cond in enumerate(CONDITIONS):
            stat,p,gain,loss=mcnemar_exact(s8[:,j],s4[:,j]); diff=float(s8[:,j].mean()-s4[:,j].mean()); bd=boot8[:,j]-boot4[:,j]; ci=np.quantile(bd,[loq,hiq]); density_items.append((cond,p,diff,ci)); pvals.append(p)
        adj=holm_adjust(pvals)
        for (cond,p,diff,ci),ap in zip(density_items,adj):
            ablation_rows.append({"model":model,"analysis":"density_difference_8_minus_4","label":cond,"sampling_fps":"8-4","n":str(len(abl_ids)),"estimate":_fmt(diff),"ci_lower":_fmt(ci[0]),"ci_upper":_fmt(ci[1]),"p_value":_fmt(p),"holm_p_value":_fmt(ap)})
    ablation_path=results_root/'ablation_summary.csv'; write_csv_atomic(ablation_path,ABLATION_FIELDS,ablation_rows)
    print(f"statistics: {len(condition_rows)} condition rows, {len(pair_rows)} planned contrasts, {len(ablation_rows)} ablation rows")
    return {"statistics":stats_path,"condition_summary":condition_path,"pairwise_summary":pair_path,"ablation_summary":ablation_path}
