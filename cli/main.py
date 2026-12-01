"""Top-level TCE command-line application."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from . import data as data_cli
from . import experiments as experiments_cli

__version__ = "0.1.0"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tce",
        description="Temporal Context Evaluation (TCE) research workflow.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command")
    data_cli.register_parser(subparsers)
    experiments_cli.register_parser(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    handler = getattr(args, "_handler", None)
    if handler is None:
        parser.print_help()
        return 0

    try:
        result = handler(args)
    except NotImplementedError as exc:
        parser.error(str(exc))
        return 2
    except RuntimeError as exc:
        parser.error(str(exc))
        return 2

    return int(result or 0)


if __name__ == "__main__":
    raise SystemExit(main())
