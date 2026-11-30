"""CLI orchestration for TCE data processing."""

from __future__ import annotations

import argparse
from pathlib import Path

from data.processes.process import STAGES, process_data


def register_parser(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    data_parser = subparsers.add_parser(
        "data",
        help="Build, validate, and freeze the TCE dataset/exam.",
    )
    data_subparsers = data_parser.add_subparsers(dest="data_command")

    process_parser = data_subparsers.add_parser(
        "process",
        help="Run/resume the dependency-aware data workflow.",
    )
    process_parser.add_argument("--force", action="store_true", help="Explicitly invalidate and rebuild.")
    process_parser.add_argument("--dry-run", action="store_true", help="Preview work without changing artifacts.")
    process_parser.add_argument("--from-stage", choices=STAGES, default=None, help="Start at this stage.")
    process_parser.add_argument("--until-stage", choices=STAGES, default=None, help="Stop after this stage.")
    process_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/tce.yaml"),
        help="Configuration path (default: configs/tce.yaml).",
    )
    process_parser.add_argument("--verbose", action="store_true", help="Enable verbose orchestration output.")
    process_parser.set_defaults(_handler=_handle_process)

    data_parser.set_defaults(_handler=lambda _args: _print_help(data_parser))
    return data_parser


def _print_help(parser: argparse.ArgumentParser) -> int:
    parser.print_help()
    return 0


def _handle_process(args: argparse.Namespace) -> int:
    process_data(
        force=args.force,
        dry_run=args.dry_run,
        from_stage=args.from_stage,
        until_stage=args.until_stage,
        config_path=str(args.config),
        verbose=args.verbose,
    )
    return 0
