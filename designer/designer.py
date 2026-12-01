"""Reproducible paper/system diagrams for TCE.

Phase 17 intentionally implements only the paper methodology diagram required by
``docs/TCE-System.md``.  The figure is generated directly from the frozen TCE
configuration so the frame budgets and condition semantics cannot drift from the
experiment.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping

from data.processes.dataset import DatasetError, configured_path, load_config


PAGE_WIDTH = 792.0  # US Letter landscape, points
PAGE_HEIGHT = 612.0


def _require_frozen_method(config: Mapping[str, Any]) -> dict[str, Any]:
    experiment = config.get("experiment", {})
    frames = config.get("frames", {})
    freeze = config.get("freeze", {})
    if not isinstance(experiment, Mapping) or not isinstance(frames, Mapping) or not isinstance(freeze, Mapping):
        raise DatasetError("TCE configuration is missing experiment/frames/freeze mappings")

    conditions = tuple(experiment.get("conditions", ()))
    if conditions != ("TO", "RTC", "ITC"):
        raise DatasetError(f"Method diagram requires frozen TO/RTC/ITC conditions, got {conditions}")

    target_frames = int(frames.get("target_frames", 0))
    before_frames = int(frames.get("before_frames", 0))
    after_frames = int(frames.get("after_frames", 0))
    if (target_frames, before_frames, after_frames) != (16, 8, 8):
        raise DatasetError(
            "Method diagram expects frozen v1 frame budgets 16 target / 8 before / 8 after; "
            f"got {target_frames}/{before_frames}/{after_frames}"
        )

    target_count = int(freeze.get("final_target_count", 0))
    if target_count <= 0:
        raise DatasetError("freeze.final_target_count must be positive")

    return {
        "conditions": conditions,
        "target_frames": target_frames,
        "before_frames": before_frames,
        "after_frames": after_frames,
        "target_count": target_count,
        "benchmark_version": str(config.get("project", {}).get("benchmark_version", "")),
    }


def _draw_block(canvas, x: float, y: float, w: float, h: float, *, title: str, subtitle: str, fill, stroke, title_fill) -> None:
    from reportlab.pdfbase.pdfmetrics import stringWidth

    canvas.setFillColor(fill)
    canvas.setStrokeColor(stroke)
    canvas.setLineWidth(1.4)
    canvas.roundRect(x, y, w, h, 8, fill=1, stroke=1)

    canvas.setFillColor(title_fill)
    title_size = 12.0
    if stringWidth(title, "Helvetica-Bold", title_size) > w - 12:
        title_size = 10.0
    canvas.setFont("Helvetica-Bold", title_size)
    canvas.drawCentredString(x + w / 2, y + h - 24, title)

    canvas.setFillColorRGB(0.18, 0.18, 0.18)
    canvas.setFont("Helvetica", 9.2)
    # Subtitle strings are deliberately short; center them as one line.
    if stringWidth(subtitle, "Helvetica", 9.2) > w - 12:
        canvas.setFont("Helvetica", 8.2)
    canvas.drawCentredString(x + w / 2, y + 15, subtitle)


def _draw_arrow(canvas, x1: float, x2: float, y: float) -> None:
    canvas.setStrokeColorRGB(0.45, 0.45, 0.45)
    canvas.setFillColorRGB(0.45, 0.45, 0.45)
    canvas.setLineWidth(1.2)
    canvas.line(x1, y, x2, y)
    canvas.line(x2, y, x2 - 6, y + 4)
    canvas.line(x2, y, x2 - 6, y - 4)


def build_tce_method_diagram(
    *,
    config_path: str | Path = "configs/tce.yaml",
    output_path: str | Path | None = None,
) -> Path:
    """Generate the frozen TO/RTC/ITC methodology diagram as a deterministic PDF."""

    try:
        from reportlab.pdfgen import canvas as pdf_canvas
        from reportlab.lib.colors import Color
    except ImportError as exc:  # pragma: no cover - exercised on machines missing the dependency
        raise DatasetError(
            "Phase-17 diagram generation requires reportlab. Install the project dependencies "
            "with `python -m pip install -e .`."
        ) from exc

    config = load_config(config_path)
    method = _require_frozen_method(config)

    if output_path is None:
        diagrams_root = configured_path(config, "diagrams_root", "designer/diagrams")
        output = diagrams_root / "tce-method.pdf"
    else:
        output = Path(output_path)
        if not output.is_absolute():
            output = Path(__file__).resolve().parents[1] / output
    output.parent.mkdir(parents=True, exist_ok=True)

    # invariant=1 removes run-time timestamps/IDs so repeated generation is byte-stable.
    c = pdf_canvas.Canvas(
        str(output),
        pagesize=(PAGE_WIDTH, PAGE_HEIGHT),
        pageCompression=1,
        invariant=1,
    )
    c.setTitle("Temporal Context Evaluation (TCE) methodology")
    c.setAuthor("TCE")
    c.setSubject("Frozen TO / RTC / ITC methodology diagram")

    dark = Color(0.10, 0.14, 0.20)
    target_fill = Color(0.87, 0.93, 0.99)
    target_stroke = Color(0.20, 0.43, 0.68)
    rtc_fill = Color(0.89, 0.96, 0.90)
    rtc_stroke = Color(0.27, 0.55, 0.31)
    itc_fill = Color(0.98, 0.93, 0.87)
    itc_stroke = Color(0.70, 0.45, 0.20)
    fixed_fill = Color(0.95, 0.95, 0.96)
    fixed_stroke = Color(0.42, 0.42, 0.46)

    c.setFillColor(dark)
    c.setFont("Helvetica-Bold", 21)
    c.drawString(48, 565, "Temporal Context Evaluation (TCE)")
    c.setFont("Helvetica", 11)
    c.setFillColorRGB(0.28, 0.30, 0.34)
    c.drawString(48, 545, "Only surrounding temporal context changes; the target event and answer set remain fixed.")

    row_y = {"TO": 416, "RTC": 302, "ITC": 188}
    label_x = 48
    block_x = 158
    before_w = 112
    target_w = 136
    after_w = 112
    block_h = 70
    gap = 12

    for condition in ("TO", "RTC", "ITC"):
        y = row_y[condition]
        c.setFillColor(dark)
        c.setFont("Helvetica-Bold", 16)
        c.drawString(label_x, y + 26, condition)
        c.setFont("Helvetica", 8.8)
        c.setFillColorRGB(0.40, 0.40, 0.42)
        desc = {
            "TO": "target only",
            "RTC": "real context",
            "ITC": "irrelevant context",
        }[condition]
        c.drawString(label_x, y + 10, desc)

        if condition == "TO":
            target_x = block_x + before_w + gap
            _draw_block(
                c,
                target_x,
                y,
                target_w,
                block_h,
                title="TARGET  t1_i",
                subtitle=f"{method['target_frames']} target frames",
                fill=target_fill,
                stroke=target_stroke,
                title_fill=target_stroke,
            )
        else:
            if condition == "RTC":
                fill, stroke = rtc_fill, rtc_stroke
                before_title, after_title = "REAL BEFORE  t0_i", "REAL AFTER  t2_i"
                before_sub = f"same source i - {method['before_frames']} frames"
                after_sub = f"same source i - {method['after_frames']} frames"
            else:
                fill, stroke = itc_fill, itc_stroke
                before_title, after_title = "DONOR BEFORE  t0_j", "DONOR AFTER  t2_j"
                before_sub = f"other source j - {method['before_frames']} frames"
                after_sub = f"other source j - {method['after_frames']} frames"

            x0 = block_x
            x1 = x0 + before_w + gap
            x2 = x1 + target_w + gap
            _draw_block(c, x0, y, before_w, block_h, title=before_title, subtitle=before_sub, fill=fill, stroke=stroke, title_fill=stroke)
            _draw_arrow(c, x0 + before_w + 2, x1 - 4, y + block_h / 2)
            _draw_block(
                c,
                x1,
                y,
                target_w,
                block_h,
                title="TARGET  t1_i",
                subtitle=f"identical {method['target_frames']} target frames",
                fill=target_fill,
                stroke=target_stroke,
                title_fill=target_stroke,
            )
            _draw_arrow(c, x1 + target_w + 2, x2 - 4, y + block_h / 2)
            _draw_block(c, x2, y, after_w, block_h, title=after_title, subtitle=after_sub, fill=fill, stroke=stroke, title_fill=stroke)

    # Fixed-answer panel.
    panel_x, panel_y, panel_w, panel_h = 560, 188, 184, 298
    c.setFillColor(fixed_fill)
    c.setStrokeColor(fixed_stroke)
    c.setLineWidth(1.2)
    c.roundRect(panel_x, panel_y, panel_w, panel_h, 10, fill=1, stroke=1)
    c.setFillColor(dark)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(panel_x + 14, panel_y + panel_h - 28, "FIXED FOR ALL CONDITIONS")
    c.setFont("Helvetica", 9.2)
    text = c.beginText(panel_x + 14, panel_y + panel_h - 50)
    text.setLeading(14)
    for line in (
        "Same target event t1_i",
        "Same answer options and order",
        "Same task wording / prompt",
        "Same evaluator checkpoint",
        "",
        "A/B/C answer set:",
        "- original UCA description",
        "- controlled alternative 1",
        "- controlled alternative 2",
        "",
        "Across conditions, only the",
        "surrounding temporal evidence",
        "changes.",
    ):
        text.textLine(line)
    c.drawText(text)

    c.setStrokeColorRGB(0.82, 0.82, 0.84)
    c.line(48, 148, 744, 148)
    c.setFillColor(dark)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(48, 126, "Primary controlled contrast: RTC vs ITC")
    c.setFont("Helvetica", 9.5)
    c.setFillColorRGB(0.32, 0.32, 0.34)
    c.drawString(
        48,
        109,
        "Both contain 32 frames (8 before + 16 target + 8 after), but only RTC uses the target's genuine temporal neighborhood.",
    )
    c.drawString(
        48,
        92,
        f"Frozen benchmark {method['benchmark_version']}: {method['target_count']} targets; target frames are identical across TO, RTC, and ITC for each target.",
    )
    c.setFont("Helvetica-Oblique", 8.5)
    c.setFillColorRGB(0.42, 0.42, 0.44)
    c.drawString(48, 54, "j != i for ITC donor context. Context frames never replace target t1_i frames.")

    c.showPage()
    c.save()

    if not output.is_file() or output.stat().st_size < 1000:
        raise DatasetError(f"Method diagram was not created correctly: {output}")
    if output.read_bytes()[:5] != b"%PDF-":
        raise DatasetError(f"Method diagram is not a PDF: {output}")
    return output


def build_system_workflow_diagram(*args, **kwargs):  # pragma: no cover - intentionally unimplemented
    raise NotImplementedError("Phase 17 implements only the paper methodology diagram required by the frozen study")


def build_dataset_flow_diagram(*args, **kwargs):  # pragma: no cover - intentionally unimplemented
    raise NotImplementedError("Phase 17 implements only the paper methodology diagram required by the frozen study")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate reproducible TCE paper diagrams.")
    parser.add_argument("--config", type=Path, default=Path("configs/tce.yaml"))
    parser.add_argument("--output", type=Path, default=None, help="Override tce-method.pdf output path.")
    args = parser.parse_args(argv)

    output = build_tce_method_diagram(config_path=args.config, output_path=args.output)
    print(f"[done] TCE methodology diagram: {output}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
