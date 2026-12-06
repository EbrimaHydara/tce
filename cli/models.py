"""Model checkpoint setup commands."""
from __future__ import annotations

from models.downloads import download_evaluators, download_generator


def _download_generator(args) -> int:
    paths = download_generator(config_path=args.config)
    print("generator download: PASS")
    for path in paths:
        print(path)
    return 0


def _download_evaluators(args) -> int:
    paths = download_evaluators(config_path=args.config)
    print("evaluator downloads: PASS")
    for path in paths:
        print(path)
    return 0


def register_parser(subparsers):
    p = subparsers.add_parser(
        "models",
        help="Download and set up the pinned generator/evaluator checkpoints.",
    )
    sp = p.add_subparsers(dest="models_command")
    for name, help_text, handler in (
        (
            "download-generator",
            "Download/setup the pinned Mistral distractor generator from config.",
            _download_generator,
        ),
        (
            "download-evaluators",
            "Download/setup the pinned Qwen3 and InternVL3.5 evaluators from config.",
            _download_evaluators,
        ),
    ):
        q = sp.add_parser(name, help=help_text)
        q.add_argument("--config", default="configs/tce.yaml")
        q.set_defaults(_handler=handler)
    return p
