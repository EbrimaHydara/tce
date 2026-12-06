"""Top-level TCE command-line interface."""
from __future__ import annotations
import argparse
from collections.abc import Sequence

from data.processes.common import TCEError
from . import data as data_cli
from . import designer as designer_cli
from . import experiments as experiments_cli
from . import models as models_cli

__version__ = "0.3.0"


def build_parser():
    p = argparse.ArgumentParser(
        prog="tce",
        description="Temporal Context Evaluation (TCE) research workflow.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sp = p.add_subparsers(dest="command")
    data_cli.register_parser(sp)
    experiments_cli.register_parser(sp)
    designer_cli.register_parser(sp)
    models_cli.register_parser(sp)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "_handler", None)
    if handler is None:
        parser.print_help()
        return 0
    try:
        return int(handler(args) or 0)
    except (TCEError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
