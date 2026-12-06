"""Deterministic methodology diagram for the active cumulative TCE study."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from data.processes.common import CONDITIONS, TCEError, configured_path, load_config, resolve_repo_path

PAGE_WIDTH = 792.0
PAGE_HEIGHT = 612.0


def _method_contract(config: Mapping[str, Any]) -> dict[str, Any]:
    experiment = config.get("experiment", {})
    frames = config.get("frames", {})
    data = config.get("data", {})
    if not isinstance(experiment, Mapping) or not isinstance(frames, Mapping) or not isinstance(data, Mapping):
        raise TCEError("TCE configuration is missing experiment/frames/data mappings")
    conditions = tuple(experiment.get("conditions", ()))
    if conditions != CONDITIONS:
        raise TCEError(f"Method diagram requires {CONDITIONS}, got {conditions}")
    context_seconds = experiment.get("context_seconds", {})
    expected_context = {"ITE": 0, "CTX1": 1, "CTX2": 2, "CTX3": 3}
    if not isinstance(context_seconds, Mapping) or {k: int(context_seconds.get(k, -1)) for k in CONDITIONS} != expected_context:
        raise TCEError("Method diagram requires ITE/CTX1/CTX2/CTX3 context horizons 0/1/2/3 seconds")
    if int(frames.get("main_fps", 0)) != 4 or int(frames.get("ablation_fps", 0)) != 8:
        raise TCEError("Method diagram requires 4 fps main sampling and 8 fps ablation sampling")
    return {
        "target_count": int(data.get("expected_target_count", 469)),
        "main_fps": 4,
        "ablation_fps": 8,
        "ablation_count": int(config.get("ablation", {}).get("target_count", 235)),
    }


def _draw_segment(c, x: float, y: float, w: float, h: float, *, label: str, fill, stroke) -> None:
    c.setFillColor(fill)
    c.setStrokeColor(stroke)
    c.setLineWidth(1.2)
    c.roundRect(x, y, w, h, 5, fill=1, stroke=1)
    c.setFillColor(stroke)
    c.setFont("Helvetica-Bold", 9.2)
    c.drawCentredString(x + w / 2, y + h / 2 - 3, label)


def build_tce_method_diagram(
    *, config_path: str | Path = "configs/tce.yaml", output_path: str | Path | None = None
) -> Path:
    try:
        from reportlab.lib.colors import Color
        from reportlab.pdfgen import canvas as pdf_canvas
    except ImportError as exc:  # pragma: no cover
        raise TCEError("designer requires reportlab; install the repository requirements") from exc

    config = load_config(config_path)
    method = _method_contract(config)
    if output_path is None:
        output = configured_path(config, "diagrams_root", "designer/diagrams") / "tce-method.pdf"
    else:
        output = resolve_repo_path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    c = pdf_canvas.Canvas(str(output), pagesize=(PAGE_WIDTH, PAGE_HEIGHT), invariant=1, pageCompression=1)
    c.setTitle("Temporal Context Evaluation (TCE) methodology")
    c.setAuthor("TCE")
    c.setSubject("Cumulative same-video temporal-context methodology")

    dark = Color(0.10, 0.14, 0.20)
    target_fill = Color(0.87, 0.93, 0.99)
    target_stroke = Color(0.20, 0.43, 0.68)
    context_fill = Color(0.91, 0.95, 0.91)
    context_stroke = Color(0.30, 0.52, 0.32)
    muted = Color(0.40, 0.42, 0.45)

    c.setFillColor(dark)
    c.setFont("Helvetica-Bold", 21)
    c.drawString(48, 560, "Temporal Context Evaluation (TCE)")
    c.setFont("Helvetica", 10.5)
    c.setFillColor(muted)
    c.drawString(48, 541, "The target event is fixed; only continuous same-video temporal horizon expands.")

    label_x = 48
    timeline_x = 155
    unit = 58.0
    target_w = 128.0
    h = 48.0
    rows = (("ITE", 425, 0), ("CTX1", 335, 1), ("CTX2", 245, 2), ("CTX3", 155, 3))
    target_x = timeline_x + 3 * unit

    for condition, y, seconds in rows:
        c.setFillColor(dark)
        c.setFont("Helvetica-Bold", 15)
        c.drawString(label_x, y + 17, condition)
        c.setFont("Helvetica", 8.5)
        c.setFillColor(muted)
        description = "isolated target" if seconds == 0 else f"{seconds}-s bidirectional context"
        c.drawString(label_x, y + 2, description)

        if seconds:
            before_x = target_x - seconds * unit
            _draw_segment(c, before_x, y, seconds * unit, h, label=f"{seconds}s before", fill=context_fill, stroke=context_stroke)
        _draw_segment(c, target_x, y, target_w, h, label="TARGET", fill=target_fill, stroke=target_stroke)
        if seconds:
            _draw_segment(c, target_x + target_w, y, seconds * unit, h, label=f"{seconds}s after", fill=context_fill, stroke=context_stroke)

    c.setStrokeColor(Color(0.82, 0.82, 0.84))
    c.line(48, 122, 744, 122)
    c.setFillColor(dark)
    c.setFont("Helvetica-Bold", 10.5)
    c.drawString(48, 101, "Held fixed within each paired target:")
    c.setFont("Helvetica", 9.2)
    c.setFillColor(muted)
    c.drawString(48, 84, "source video • target event • A/B/C options and order • prompt • evaluator checkpoint • sampling rule")
    c.drawString(48, 66, f"Main: {method['target_count']} targets at {method['main_fps']} fps.  Robustness ablation: {method['ablation_count']} targets at {method['ablation_fps']} fps.")
    c.drawString(48, 48, "4 fps frames are the even-index subset of the source-time-anchored 8 fps master grid.")

    c.showPage()
    c.save()
    if not output.is_file() or output.stat().st_size < 1000 or output.read_bytes()[:5] != b"%PDF-":
        raise TCEError(f"Method diagram was not created correctly: {output}")
    return output
