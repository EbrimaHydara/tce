"""CLI orchestration for TCE benchmarking, inference, and reporting."""

from __future__ import annotations

import argparse
from pathlib import Path


def register_parser(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    exp_parser = subparsers.add_parser(
        "experiments",
        help="Benchmark evaluators, run frozen inference, or regenerate reports.",
    )
    exp_subparsers = exp_parser.add_subparsers(dest="experiments_command")

    benchmark_parser = exp_subparsers.add_parser("benchmark", help="Benchmark evaluator runtime/VRAM.")
    benchmark_parser.add_argument("--samples", type=int, default=None, help="Number of target samples.")
    benchmark_parser.add_argument("--model", default=None, help="Evaluator name; omit for all evaluators.")
    benchmark_parser.add_argument("--force", action="store_true")
    benchmark_parser.add_argument("--dry-run", action="store_true")
    benchmark_parser.add_argument("--config", type=Path, default=Path("configs/tce.yaml"))
    benchmark_parser.add_argument("--verbose", action="store_true")
    benchmark_parser.set_defaults(_handler=_benchmark)

    run_parser = exp_subparsers.add_parser("run", help="Run/resume frozen evaluator inference.")
    run_parser.add_argument("--model", default=None, help="Evaluator name; omit for all evaluators.")
    run_parser.add_argument("--force", action="store_true")
    run_parser.add_argument("--dry-run", action="store_true")
    run_parser.add_argument("--config", type=Path, default=Path("configs/tce.yaml"))
    run_parser.add_argument("--verbose", action="store_true")
    run_parser.set_defaults(_handler=_run)

    report_parser = exp_subparsers.add_parser(
        "report",
        help="Regenerate scoring/statistics/tables/reports from persisted raw predictions only.",
    )
    report_parser.add_argument("--run-id", default=None, help="Experiment run identifier.")
    report_parser.add_argument("--config", type=Path, default=Path("configs/tce.yaml"))
    report_parser.add_argument("--verbose", action="store_true")
    report_parser.set_defaults(_handler=_report)

    exp_parser.set_defaults(_handler=lambda _args: _print_help(exp_parser))
    return exp_parser


def _print_help(parser: argparse.ArgumentParser) -> int:
    parser.print_help()
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    from experiments.benchmark import run_benchmark

    result = run_benchmark(
        samples=args.samples,
        model=args.model,
        force=args.force,
        dry_run=args.dry_run,
        config_path=args.config,
        verbose=args.verbose,
    )
    if result.dry_run:
        print(
            f"[dry-run] benchmark {result.benchmark_id}: "
            f"{result.target_sample_count} targets × {len(result.models)} model(s)"
        )
        return 0
    print(
        f"[done] benchmark {result.benchmark_id}: "
        f"{result.attempted_rows} rows; {result.success_rows} success; "
        f"{result.failure_rows} failure"
    )
    print(f"  raw     : {result.raw_path}")
    print(f"  summary : {result.summary_path}")
    return 0


def _run(args: argparse.Namespace) -> int:
    from experiments.runner import run_experiment

    result = run_experiment(
        model=args.model,
        force=args.force,
        dry_run=args.dry_run,
        config_path=args.config,
        verbose=args.verbose,
    )
    if result.dry_run:
        print(
            f"[dry-run] experiment {result.run_id}: "
            f"{result.planned_rows} planned / {result.expected_rows} selected rows; "
            f"{result.existing_rows} already recorded"
        )
        print(f"  models       : {', '.join(result.models)}")
        print(f"  raw          : {result.raw_path}")
        print(f"  full complete: {str(result.full_complete).lower()}")
        return 0

    print(
        f"[done] experiment {result.run_id}: "
        f"{result.raw_rows_for_run} raw rows in run; "
        f"{result.newly_recorded_rows} newly recorded"
    )
    print(
        f"  selected gate: {'PASS' if result.selected_complete else 'FAIL'} "
        f"({result.success_rows} runtime success / {result.failure_rows} runtime failure; "
        f"{result.invalid_rows} invalid/empty)"
    )
    print(f"  full gate    : {'PASS' if result.full_complete else 'INCOMPLETE'}")
    print(f"  analysis     : {'generated' if result.analysis_generated else 'deferred'}")
    print(f"  raw          : {result.raw_path}")
    return 0


def _report(args: argparse.Namespace) -> int:
    from experiments.reporting import generate_reports

    result = generate_reports(
        run_id=args.run_id,
        config_path=args.config,
        verbose=args.verbose,
    )
    print(
        f"[done] report {result.run_id}: "
        f"{result.scored_rows} scored rows; {result.invalid_rows} invalid; "
        f"{result.model_count} model(s) × {result.target_count} paired target(s)"
    )
    print(f"  experiment : {result.experiment_summary_path}")
    print(f"  errors     : {result.error_summary_path}")
    print(f"  benchmark  : {result.benchmark_report_path}")
    return 0
