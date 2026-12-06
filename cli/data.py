"""Data generation, preparation, validation, and summary commands."""
from __future__ import annotations
from collections import Counter

from data.processes.common import load_config
from data.processes.frames import load_frame_sampling
from data.processes.process import prepare_data
from data.processes.sources import load_sources
from data.processes.targets import load_ablation_targets, load_targets
from data.processes.trials import load_main_trials
from data.processes.validate import validate_all


def _generate(args) -> int:
    from data.processes.generate import generate_distractors
    result = generate_distractors(
        config_path=args.config,
        limit=args.limit,
        force=args.force,
    )
    print("generation: PASS")
    print(" ".join(f"{k}={v}" for k, v in result.items()))
    print("authoritative metadata unchanged: data/metadata/distractors.csv")
    return 0


def _prepare(args) -> int:
    cfg = load_config(args.config)
    result = prepare_data(cfg)
    print("preparation: PASS")
    print(" ".join(f"{k}={v}" for k, v in result.items()))
    return 0


def _validate(args) -> int:
    cfg = load_config(args.config)
    result = validate_all(cfg)
    print("validation: PASS")
    print(" ".join(f"{k}={v}" for k, v in result.items()))
    return 0


def _summary(args) -> int:
    cfg = load_config(args.config)
    sources = load_sources(cfg)
    targets = load_targets(cfg)
    trials = load_main_trials(cfg)
    abl = load_ablation_targets(cfg)
    frames = load_frame_sampling(cfg)
    cats = Counter(r["crime_category"] for r in targets)
    fps_rows = Counter(r["sampling_fps"] for r in frames)
    fps_targets = {
        fps: len({r["target_id"] for r in frames if r["sampling_fps"] == fps})
        for fps in ("4", "8")
    }
    print(
        f"sources={len(sources)} targets={len(targets)} categories={len(cats)} "
        f"main_trials={len(trials)} ablation_targets={len(abl)}"
    )
    print(
        "correct positions: "
        + ", ".join(
            f"{x}={sum(r['correct_option'] == x for r in trials[::4])}"
            for x in ("A", "B", "C")
        )
    )
    print(
        f"frame rows: 4fps={fps_rows.get('4', 0)} 8fps={fps_rows.get('8', 0)}; "
        f"targets: 4fps={fps_targets['4']} 8fps={fps_targets['8']}"
    )
    return 0


def register_parser(subparsers):
    p = subparsers.add_parser(
        "data",
        help="Generate optional distractor drafts or prepare/validate active TCE data.",
    )
    sp = p.add_subparsers(dest="data_command")

    q = sp.add_parser(
        "generate",
        help="Optionally regenerate Mistral distractor drafts into data/generated; never changes approved study metadata.",
    )
    q.add_argument("--config", default="configs/tce.yaml")
    q.add_argument("--limit", type=int, default=None, help="Generate at most N missing targets in this invocation.")
    q.add_argument("--force", action="store_true", help="Start a fresh generated distractor file.")
    q.set_defaults(_handler=_generate)

    for name, help_text, handler in (
        (
            "prepare",
            "Rebuild contexts, trials, the 235-target ablation selection, and all required 4/8 fps canonical frames.",
            _prepare,
        ),
        (
            "validate",
            "Validate metadata, complete 4 fps main sampling, complete 8 fps ablation sampling, and nesting invariants.",
            _validate,
        ),
        ("summary", "Print concise prepared-data and frame-sampling counts.", _summary),
    ):
        q = sp.add_parser(name, help=help_text)
        q.add_argument("--config", default="configs/tce.yaml")
        q.set_defaults(_handler=handler)
    return p
