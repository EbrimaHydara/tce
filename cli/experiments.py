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
    benchmark_parser.set_defaults(_handler=_benchmark_not_implemented)

    run_parser = exp_subparsers.add_parser("run", help="Run/resume frozen evaluator inference.")
    run_parser.add_argument("--model", default=None, help="Evaluator name; omit for all evaluators.")
    run_parser.add_argument("--force", action="store_true")
    run_parser.add_argument("--dry-run", action="store_true")
    run_parser.add_argument("--config", type=Path, default=Path("configs/tce.yaml"))
    run_parser.add_argument("--verbose", action="store_true")
    run_parser.set_defaults(_handler=_run_not_implemented)

    report_parser = exp_subparsers.add_parser("report", help="Regenerate scoring/statistics/tables/reports only.")
    report_parser.add_argument("--run-id", default=None, help="Experiment run identifier.")
    report_parser.add_argument("--config", type=Path, default=Path("configs/tce.yaml"))
    report_parser.add_argument("--verbose", action="store_true")
    report_parser.set_defaults(_handler=_report_not_implemented)

    exp_parser.set_defaults(_handler=lambda _args: _print_help(exp_parser))
    return exp_parser


def _print_help(parser: argparse.ArgumentParser) -> int:
    parser.print_help()
    return 0


def _benchmark_not_implemented(_args: argparse.Namespace) -> int:
    raise NotImplementedError("Benchmark execution is implemented in Phase 12; the Phase 2 CLI shell is active.")


def _run_not_implemented(_args: argparse.Namespace) -> int:
    raise NotImplementedError("Full experiment execution is implemented in Phase 15; the Phase 2 CLI shell is active.")


def _report_not_implemented(_args: argparse.Namespace) -> int:
    raise NotImplementedError("Reporting execution is implemented in Phase 14; the Phase 2 CLI shell is active.")
