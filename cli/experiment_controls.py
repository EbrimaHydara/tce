"""CLI registration for isolated Group A controls and diagnostics."""
from __future__ import annotations

from data.processes.common import load_config
from experiments.controls.diagnostics import generate_diagnostics
from experiments.controls.frame_matched import (
    analyze_frame_matched,
    prepare_frame_matched,
    run_frame_matched,
    run_ite_replay_check,
    score_frame_matched,
    validate_frame_matched,
)
from experiments.controls.text_only import (
    analyze_text_only,
    run_text_only,
    score_text_only,
    validate_text_only,
)
from models.registry import evaluator_names


def _models(name: str) -> tuple[str, ...]:
    return evaluator_names() if name == "all" else (name,)


def _frame_prepare(args):
    prepare_frame_matched(load_config(args.config))
    return 0


def _frame_validate(args):
    validate_frame_matched(load_config(args.config))
    return 0


def _frame_run(args):
    cfg = load_config(args.config)
    for model in _models(args.model):
        result = run_frame_matched(
            cfg, model_name=model, target_id=args.target_id, limit=args.limit, force=args.force,
        )
        print(f"{model}: {result}")
    score_frame_matched(cfg)
    analyze_frame_matched(cfg, require_all=False)
    return 0


def _frame_replay_ite(args):
    cfg = load_config(args.config)
    for model in _models(args.model):
        result = run_ite_replay_check(
            cfg, model_name=model, target_id=args.target_id, limit=args.limit, force=args.force,
        )
        print(f"{model}: {result}")
    return 0


def _text_validate(args):
    validate_text_only(load_config(args.config))
    return 0


def _text_run(args):
    cfg = load_config(args.config)
    for model in _models(args.model):
        result = run_text_only(
            cfg, model_name=model, target_id=args.target_id, limit=args.limit, force=args.force,
        )
        print(f"{model}: {result}")
    score_text_only(cfg)
    return 0


def _text_analyze(args):
    analyze_text_only(load_config(args.config), require_all=True)
    return 0


def _diagnostics(args):
    generate_diagnostics(load_config(args.config))
    return 0


def _add_run_options(parser) -> None:
    parser.add_argument("--model", choices=["all", *evaluator_names()], default="all")
    parser.add_argument("--target-id")
    parser.add_argument("--limit", type=int, help="Limit to the first N target IDs after other filters.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--config", default="configs/tce.yaml")


def register_experiment_control_parsers(sp) -> None:
    frame = sp.add_parser("frame-matched-controls", help="Run the isolated frame-count-matched target-only control.")
    frame_sp = frame.add_subparsers(dest="frame_matched_command")
    p = frame_sp.add_parser("prepare", help="Prepare deterministic target-only frame-matched sampling metadata.")
    p.add_argument("--config", default="configs/tce.yaml")
    p.set_defaults(_handler=_frame_prepare)
    v = frame_sp.add_parser("validate", help="Validate frame-matched sampling invariants.")
    v.add_argument("--config", default="configs/tce.yaml")
    v.set_defaults(_handler=_frame_validate)
    replay = frame_sp.add_parser(
        "replay-ite",
        help="GPU preflight: replay frozen ITE inputs through the control path and require exact frozen answers.",
    )
    _add_run_options(replay)
    replay.set_defaults(_handler=_frame_replay_ite)
    r = frame_sp.add_parser("run", help="Run frame-matched inference; defaults to both evaluators sequentially.")
    _add_run_options(r)
    r.set_defaults(_handler=_frame_run)

    text = sp.add_parser("text-only-controls", help="Run the isolated answer-choice-only control.")
    text_sp = text.add_subparsers(dest="text_only_command")
    v = text_sp.add_parser("validate", help="Validate answer-choice-only trial construction.")
    v.add_argument("--config", default="configs/tce.yaml")
    v.set_defaults(_handler=_text_validate)
    r = text_sp.add_parser("run", help="Run text-only inference; defaults to both evaluators sequentially.")
    _add_run_options(r)
    r.set_defaults(_handler=_text_run)
    a = text_sp.add_parser("analyze", help="Analyze completed text-only predictions with paired BCa statistics.")
    a.add_argument("--config", default="configs/tce.yaml")
    a.set_defaults(_handler=_text_analyze)

    d = sp.add_parser("diagnostics", help="Generate read-only cross-study diagnostics from main study and controls.")
    d.add_argument("--config", default="configs/tce.yaml")
    d.set_defaults(_handler=_diagnostics)
