"""Reproducible publication figures derived from finalized TCE summaries."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data.processes.common import CONDITIONS, TCEError, configured_path, read_csv_rows
from experiments.statistics import CONDITION_FIELDS

FIGURE2_WIDTH_IN = 3.45
FIGURE2_HEIGHT_IN = 2.30
FIGURE_DPI = 300

_MODEL_STYLE = {
    "internvl35": {"label": "InternVL3.5", "fmt": "o-"},
    "qwen3": {"label": "Qwen3-VL", "fmt": "s--"},
}


def generate_accuracy_figure(config: Mapping[str, Any]) -> dict[str, Path]:
    """Generate manuscript Figure 2 from condition_summary.csv.

    The canvas is intentionally capped below the 3.5-inch IEEE single-column
    width requested for the manuscript. PDF is the vector publication artifact;
    PNG is a 300-dpi convenience rendering for document workflows.
    """
    root = configured_path(config, "results_root", "experiments/results")
    rows = read_csv_rows(root / "condition_summary.csv", CONDITION_FIELDS)
    rows = [row for row in rows if row["scope"] == "main"]
    models = sorted({row["model"] for row in rows})
    if not models:
        raise TCEError("No main-scope condition summaries available for Figure 2")
    unknown = [model for model in models if model not in _MODEL_STYLE]
    if unknown:
        raise TCEError(f"Figure 2 has no publication style for evaluator(s): {unknown}")

    by_key = {(row["model"], row["condition"]): row for row in rows}
    for model in models:
        missing = [condition for condition in CONDITIONS if (model, condition) not in by_key]
        if missing:
            raise TCEError(f"Figure 2 is missing condition summaries for {model}: {missing}")

    figure_root = root / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    pdf_path = figure_root / "fig_accuracy.pdf"
    png_path = figure_root / "fig_accuracy.png"

    fig, ax = plt.subplots(
        figsize=(FIGURE2_WIDTH_IN, FIGURE2_HEIGHT_IN),
        layout="constrained",
    )
    x = np.arange(len(CONDITIONS), dtype=float)

    for model in ("internvl35", "qwen3"):
        if model not in models:
            continue
        model_rows = [by_key[(model, condition)] for condition in CONDITIONS]
        y = np.array([100.0 * float(row["accuracy"]) for row in model_rows])
        low = np.array([100.0 * float(row["ci_lower"]) for row in model_rows])
        high = np.array([100.0 * float(row["ci_upper"]) for row in model_rows])
        yerr = np.vstack((y - low, high - y))
        style = _MODEL_STYLE[model]
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            fmt=style["fmt"],
            linewidth=1.35,
            markersize=4.3,
            capsize=2.2,
            capthick=1.1,
            elinewidth=1.1,
            label=style["label"],
        )

    ax.set_xticks(x, CONDITIONS)
    ax.set_ylabel("Accuracy (%)", fontsize=8.5)
    ax.set_ylim(59.0, 78.0)
    ax.set_yticks(np.arange(60.0, 78.0, 2.5))
    ax.tick_params(axis="both", labelsize=7.5, width=0.8, length=3.0)
    ax.grid(axis="y", linewidth=0.45, alpha=0.32)
    ax.legend(loc="lower right", frameon=False, fontsize=7.2, handlelength=2.1)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    # Do not use bbox_inches='tight': that can alter the physical page size.
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=FIGURE_DPI)
    plt.close(fig)

    print(
        f"figure 2 -> {pdf_path} and {png_path} "
        f"({FIGURE2_WIDTH_IN:.2f} in wide; IEEE single-column safe)"
    )
    return {"pdf": pdf_path, "png": png_path}
