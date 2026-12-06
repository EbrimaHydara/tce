"""Research-figure CLI for TCE."""
from __future__ import annotations

from designer.designer import build_tce_method_diagram


def _build(args) -> int:
    output = build_tce_method_diagram(config_path=args.config, output_path=args.output)
    print(f"designer: {output}")
    return 0


def register_parser(subparsers):
    p = subparsers.add_parser("designer", help="Generate deterministic TCE research figures.")
    sp = p.add_subparsers(dest="designer_command")
    b = sp.add_parser("build", help="Generate the current ITE/CTX1/CTX2/CTX3 methodology PDF.")
    b.add_argument("--config", default="configs/tce.yaml")
    b.add_argument("--output", default=None)
    b.set_defaults(_handler=_build)
    return p
