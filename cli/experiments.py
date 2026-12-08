"""Inference, scoring, statistics, and reporting CLI."""
from __future__ import annotations

from data.processes.common import CONDITIONS, load_config
from experiments.evidence import generate_evidence
from experiments.reporting import generate_report
from experiments.runner import feasibility_target, representative_target, run_trials, select_trials
from experiments.scoring import score_results
from experiments.statistics import analyze_results
from experiments.tables import generate_tables
from models.registry import evaluator_names
from . import experiment_controls


def _models(name):
    return evaluator_names() if name == "all" else (name,)


def _run(args):
    cfg = load_config(args.config)
    conditions = [args.condition] if args.condition else None
    trials = select_trials(cfg, target_id=args.target_id, conditions=conditions, limit=args.limit)
    for model in _models(args.model):
        result = run_trials(cfg, model_name=model, trials=trials, force=args.force)
        print(f"{model}: {result}")
    return 0


def _smoke(args):
    cfg = load_config(args.config)
    tid = args.target_id or representative_target(cfg)
    trials = select_trials(cfg, target_id=tid, conditions=["ITE", "CTX3"])
    print(f"smoke target={tid} conditions=ITE,CTX3 fps=4")
    for model in _models(args.model):
        print(f"{model}: {run_trials(cfg, model_name=model, trials=trials, force=args.force)}")
    return 0


def _feasibility(args):
    cfg = load_config(args.config)
    tid, count = feasibility_target(cfg, condition=args.condition)
    trials = select_trials(cfg, target_id=tid, conditions=[args.condition])
    print(f"feasibility target={tid} condition={args.condition} fps=4 canonical_frames={count}")
    for model in _models(args.model):
        print(f"{model}: {run_trials(cfg, model_name=model, trials=trials, force=args.force)}")
    return 0


def _score(args):
    score_results(load_config(args.config))
    return 0


def _statistics(args):
    analyze_results(load_config(args.config))
    return 0


def _report(args):
    cfg = load_config(args.config)
    generate_tables(cfg)
    generate_report(cfg)
    return 0


def _evidence(args):
    generate_evidence(load_config(args.config))
    return 0


def register_parser(subparsers):
    p = subparsers.add_parser("experiments", help="Run deterministic VLM evaluation and paired analysis.")
    sp = p.add_subparsers(dest="experiments_command")
    common_model = ["all", *evaluator_names()]

    r = sp.add_parser("run")
    r.add_argument("--model", choices=common_model, default="all")
    r.add_argument("--target-id")
    r.add_argument("--condition", choices=CONDITIONS)
    r.add_argument("--limit", type=int, help="Limit to the first N target IDs after other filters.")
    r.add_argument("--force", action="store_true")
    r.add_argument("--config", default="configs/tce.yaml")
    r.set_defaults(_handler=_run)

    s = sp.add_parser("smoke")
    s.add_argument("--model", choices=common_model, required=True)
    s.add_argument("--target-id")
    s.add_argument("--force", action="store_true")
    s.add_argument("--config", default="configs/tce.yaml")
    s.set_defaults(_handler=_smoke)

    f = sp.add_parser("feasibility")
    f.add_argument("--model", choices=common_model, required=True)
    f.add_argument("--condition", choices=CONDITIONS, default="CTX3")
    f.add_argument("--force", action="store_true")
    f.add_argument("--config", default="configs/tce.yaml")
    f.set_defaults(_handler=_feasibility)

    for name, handler in (("score", _score), ("statistics", _statistics), ("report", _report), ("evidence", _evidence)):
        q = sp.add_parser(name)
        q.add_argument("--config", default="configs/tce.yaml")
        q.set_defaults(_handler=handler)
    experiment_controls.register_experiment_control_parsers(sp)
    return p
