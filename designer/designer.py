"""Deterministic publication methodology diagram for the active cumulative TCE study.

The generated PDF is sized for a double-column IEEE/AAIML figure.  It uses one
pinned, human-grounded TCE target only as a *visual example*: all frame choices
come from the canonical CTX3 sampling metadata already produced by the study.
No evaluator inference or result-based example selection occurs here.

The figure intentionally contains no manuscript caption.  The caption belongs
in LaTeX below the figure.
"""
from __future__ import annotations

import os
import textwrap
from io import BytesIO
from pathlib import Path
from typing import Any, Mapping, Sequence

from data.processes.common import (
    CONDITIONS,
    TCEError,
    configured_path,
    load_config,
    metadata_root,
    read_csv_rows,
    resolve_repo_path,
)

# IEEE two-column text width is roughly 7.1--7.16 in.  Keep the native artwork
# slightly inside that width so LaTeX can safely place it at width=\textwidth.
FIGURE_WIDTH_IN = 7.10
FIGURE_HEIGHT_IN = 3.62

# A non-graphic, previously used canonical TCE example.  This target is pinned
# for reproducibility and is not selected according to model correctness/gain.
DEFAULT_EXAMPLE_TARGET_ID = "tgt_e0c8d9a1a467"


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
    if int(frames.get("sampling_fps", 0)) != 4:
        raise TCEError("Method diagram requires fixed 4 fps sampling")
    return {
        "target_count": int(data.get("expected_target_count", 469)),
        "sampling_fps": 4,
    }


def _row_by(rows: Sequence[dict[str, str]], key: str, value: str, *, label: str) -> dict[str, str]:
    matches = [row for row in rows if row.get(key) == value]
    if len(matches) != 1:
        raise TCEError(f"Expected exactly one {label} for {key}={value!r}; found {len(matches)}")
    return matches[0]


def _example_target_id(config: Mapping[str, Any]) -> str:
    # Optional overrides make later visual iteration possible without changing
    # the scientific pipeline.  The default remains pinned and deterministic.
    env_target = os.getenv("TCE_FIG1_TARGET_ID", "").strip()
    if env_target:
        return env_target
    designer = config.get("designer", {})
    if isinstance(designer, Mapping):
        configured = str(designer.get("example_target_id", "")).strip()
        if configured:
            return configured
    return DEFAULT_EXAMPLE_TARGET_ID


def _load_example(config: Mapping[str, Any]) -> dict[str, Any]:
    root = metadata_root(config)
    targets = read_csv_rows(root / "targets.csv")
    sources = read_csv_rows(root / "sources.csv")
    trials = read_csv_rows(root / "trials.csv")
    sampling = read_csv_rows(root / "frame_sampling.csv")

    target_id = _example_target_id(config)
    target = _row_by(targets, "target_id", target_id, label="target row")
    source = _row_by(sources, "source_id", target["source_id"], label="source row")
    ctx3_trials = [r for r in trials if r.get("target_id") == target_id and r.get("condition") == "CTX3"]
    if len(ctx3_trials) != 1:
        raise TCEError(f"Expected one CTX3 trial for {target_id}; found {len(ctx3_trials)}")
    trial = ctx3_trials[0]
    sample_rows = [r for r in sampling if r.get("target_id") == target_id and r.get("condition") == "CTX3"]
    if not sample_rows:
        raise TCEError(f"No canonical CTX3 frame-sampling metadata for {target_id}")
    sample_rows.sort(key=lambda r: int(r["sequence_index"]))

    video_path = resolve_repo_path(source["video_path"])
    if not video_path.is_file():
        raise TCEError(
            "Figure 1 requires the source surveillance video for the pinned example. "
            f"Missing: {video_path}. On the study machine, ensure the UCF-Crime Videos path/symlink is available."
        )

    return {
        "target_id": target_id,
        "target": target,
        "source": source,
        "trial": trial,
        "sampling": sample_rows,
        "video_path": video_path,
    }


def _nearest_sample(rows: Sequence[dict[str, str]], timestamp_sec: float, *, target_only: bool | None = None) -> dict[str, str]:
    candidates = list(rows)
    if target_only is not None:
        desired = "true" if target_only else "false"
        candidates = [r for r in candidates if str(r.get("is_target_interval", "")).strip().lower() == desired]
    if not candidates:
        raise TCEError("No canonical sampling rows available for requested representative frame")
    return min(
        candidates,
        key=lambda r: (abs(float(r["grid_timestamp_sec"]) - timestamp_sec), int(r["sequence_index"])),
    )


def _representative_sampling_rows(example: Mapping[str, Any]) -> list[dict[str, str]]:
    """Select seven display frames from the canonical CTX3 grid.

    Context frames represent the midpoint of each one-second band around the
    target boundaries.  The target thumbnail is the canonical target frame
    closest to the temporal midpoint of the target event.
    """

    target = example["target"]
    rows = example["sampling"]
    start = float(target["start_sec"])
    end = float(target["end_sec"])
    desired = [
        (start - 2.5, False),
        (start - 1.5, False),
        (start - 0.5, False),
        ((start + end) / 2.0, True),
        (end + 0.5, False),
        (end + 1.5, False),
        (end + 2.5, False),
    ]
    selected = [_nearest_sample(rows, ts, target_only=is_target) for ts, is_target in desired]
    if len({int(r["native_frame_index"]) for r in selected}) != 7:
        raise TCEError("Representative Figure 1 frames are not seven distinct canonical native frames")
    return selected


def _decode_frames(video_path: Path, rows: Sequence[dict[str, str]]) -> list[Any]:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise TCEError("designer requires opencv-contrib-python; install the repository requirements") from exc

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise TCEError(f"Could not open Figure 1 source video: {video_path}")
    decoded: list[Any] = []
    try:
        for row in rows:
            index = int(row["native_frame_index"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise TCEError(f"Could not decode native frame {index} from {video_path}")
            decoded.append(frame)
    finally:
        cap.release()
    return decoded


def _jpeg_for_box(frame: Any, width: float, height: float) -> BytesIO:
    """Center-crop a BGR OpenCV frame to the requested box aspect and JPEG-encode it."""
    import cv2

    h, w = frame.shape[:2]
    box_aspect = float(width) / float(height)
    image_aspect = float(w) / float(h)
    if image_aspect > box_aspect:
        crop_w = max(1, int(round(h * box_aspect)))
        x0 = max(0, (w - crop_w) // 2)
        cropped = frame[:, x0 : x0 + crop_w]
    else:
        crop_h = max(1, int(round(w / box_aspect)))
        y0 = max(0, (h - crop_h) // 2)
        cropped = frame[y0 : y0 + crop_h, :]
    ok, encoded = cv2.imencode(".jpg", cropped, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise TCEError("Could not encode Figure 1 representative frame")
    return BytesIO(encoded.tobytes())


def _fit_text(c, text: str, *, font: str, max_size: float, min_size: float, max_width: float) -> float:
    size = max_size
    while size > min_size and c.stringWidth(text, font, size) > max_width:
        size -= 0.2
    return max(size, min_size)


def _draw_panel_header(c, x: float, y: float, w: float, h: float, title: str, navy, white) -> None:
    c.setFillColor(navy)
    c.setStrokeColor(navy)
    c.roundRect(x, y, w, h, 4, fill=1, stroke=0)
    c.setFillColor(white)
    size = _fit_text(c, title, font="Helvetica-Bold", max_size=7.9, min_size=6.4, max_width=w - 10)
    c.setFont("Helvetica-Bold", size)
    c.drawString(x + 6, y + h / 2 - size * 0.34, title)


def _draw_frame(c, frame: Any, x: float, y: float, w: float, h: float, *, border, border_width: float = 0.8) -> None:
    from reportlab.lib.utils import ImageReader

    image = ImageReader(_jpeg_for_box(frame, w, h))
    c.drawImage(image, x, y, width=w, height=h, preserveAspectRatio=False, mask="auto")
    c.setStrokeColor(border)
    c.setLineWidth(border_width)
    c.rect(x, y, w, h, fill=0, stroke=1)


def _draw_sprockets(c, x: float, y: float, w: float, *, count: int, colors: Mapping[str, Any]) -> None:
    """Draw subtle film-strip perforations without implying extra sampled frames."""
    hole_w = 4.0
    hole_h = 3.0
    gap = (w - count * hole_w) / max(1, count - 1)
    c.setFillColor(colors["white"])
    for i in range(count):
        hx = x + i * (hole_w + gap)
        c.roundRect(hx, y, hole_w, hole_h, 0.8, fill=1, stroke=0)


def _draw_top_filmstrip(
    c,
    frames: Sequence[Any],
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    colors: Mapping[str, Any],
) -> None:
    """Draw the seven-frame real-video overview used by the publication figure."""
    labels = ("-3 s", "-2 s", "-1 s", "Target Event", "+1 s", "+2 s", "+3 s")
    outer_pad = 5.0
    sprocket_h = 6.0
    label_h = 14.0
    gap = 2.4

    c.setFillColor(colors["film"])
    c.setStrokeColor(colors["film"])
    c.roundRect(x, y, w, h, 4, fill=1, stroke=0)

    _draw_sprockets(c, x + outer_pad, y + h - 5.0, w - 2 * outer_pad, count=28, colors=colors)
    _draw_sprockets(c, x + outer_pad, y + 2.0, w - 2 * outer_pad, count=28, colors=colors)

    image_y = y + sprocket_h
    image_h = h - 2 * sprocket_h - label_h
    tile_w = (w - 2 * outer_pad - gap * 6) / 7.0
    label_y = image_y + image_h

    for i, (frame, label) in enumerate(zip(frames, labels)):
        tx = x + outer_pad + i * (tile_w + gap)
        target = i == 3
        _draw_frame(
            c,
            frame,
            tx,
            image_y,
            tile_w,
            image_h,
            border=colors["target"] if target else colors["film_line"],
            border_width=2.2 if target else 0.5,
        )
        c.setFillColor(colors["target_pale"] if target else colors["white"])
        c.setStrokeColor(colors["target"] if target else colors["film_line"])
        c.setLineWidth(0.65)
        c.roundRect(tx, label_y + 1.0, tile_w, label_h - 1.5, 2.5, fill=1, stroke=1)
        c.setFillColor(colors["ink"])
        c.setFont("Helvetica-Bold", 6.3 if target else 6.1)
        c.drawCentredString(tx + tile_w / 2, label_y + 5.0, label)


def _draw_mini_sequence(
    c,
    frames: Sequence[Any],
    indices: Sequence[int],
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    colors: Mapping[str, Any],
) -> None:
    n = len(indices)
    gap = 1.5
    thumb_w = min(20.0, (w - gap * max(0, n - 1)) / max(1, n))
    total = n * thumb_w + max(0, n - 1) * gap
    sx = x + max(0.0, (w - total) / 2.0)
    for j, idx in enumerate(indices):
        target = idx == 3
        _draw_frame(
            c,
            frames[idx],
            sx + j * (thumb_w + gap),
            y,
            thumb_w,
            h,
            border=colors["target"] if target else colors["line"],
            border_width=1.8 if target else 0.45,
        )


def _draw_conditions(
    c,
    frames: Sequence[Any],
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    colors: Mapping[str, Any],
) -> None:
    header_h = 17.0
    _draw_panel_header(
        c,
        x,
        y + h - header_h,
        w,
        header_h,
        "Experimental Conditions (Temporal Context Expansion)",
        colors["navy"],
        colors["white"],
    )
    body_h = h - header_h - 3.0
    rows = [
        ("ITE", "Isolated Target", [3], colors["ite"]),
        ("CTX1", "±1 s", [2, 3, 4], colors["ctx1"]),
        ("CTX2", "±2 s", [1, 2, 3, 4, 5], colors["ctx2"]),
        ("CTX3", "±3 s", [0, 1, 2, 3, 4, 5, 6], colors["ctx3"]),
    ]
    gap = 2.8
    row_h = (body_h - gap * 3) / 4.0
    for i, (condition, subtitle, indices, fill) in enumerate(rows):
        ry = y + (3 - i) * (row_h + gap)
        c.setFillColor(fill)
        c.setStrokeColor(colors["line"])
        c.setLineWidth(0.45)
        c.roundRect(x + 1, ry, w - 2, row_h, 4, fill=1, stroke=1)

        label_w = 58.0
        c.setFillColor(colors["condition_label"])
        c.roundRect(x + 7, ry + 4, label_w, row_h - 8, 4, fill=1, stroke=0)
        c.setFillColor(colors["ink"])
        c.setFont("Helvetica-Bold", 8.2)
        c.drawCentredString(x + 7 + label_w / 2, ry + row_h / 2 + 2.5, condition)
        c.setFont("Helvetica", 5.8)
        c.drawCentredString(x + 7 + label_w / 2, ry + row_h / 2 - 6.1, subtitle)

        _draw_mini_sequence(
            c,
            frames,
            indices,
            x=x + 72,
            y=ry + 4.0,
            w=w - 79,
            h=row_h - 8.0,
            colors=colors,
        )


def _wrap_to_width(c, text: str, *, font: str, size: float, max_width: float) -> list[str]:
    """Wrap text by rendered width while preserving the exact underlying words."""
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if c.stringWidth(candidate, font, size) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _option_lines(
    c,
    text: str,
    *,
    max_width: float,
    max_lines: int = 2,
    max_size: float = 5.7,
    min_size: float = 4.6,
) -> tuple[float, list[str]]:
    """Find a font size that displays the exact option text without truncation."""
    size = max_size
    while size >= min_size:
        lines = _wrap_to_width(c, text, font="Helvetica", size=size, max_width=max_width)
        if len(lines) <= max_lines:
            return size, lines
        size -= 0.1
    lines = _wrap_to_width(c, text, font="Helvetica", size=min_size, max_width=max_width)
    if len(lines) > max_lines:
        raise TCEError(f"Figure 1 option text cannot fit without truncation: {text!r}")
    return min_size, lines


def _draw_connector(c, x1: float, y1: float, x2: float, y2: float, *, color, width: float = 1.0) -> None:
    c.setStrokeColor(color)
    c.setLineWidth(width)
    c.line(x1, y1, x2, y2)


def _draw_task_and_vlms(
    c,
    trial: Mapping[str, str],
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    colors: Mapping[str, Any],
) -> None:
    """Combined task/options/model panel from the redesigned Figure 1."""
    header_h = 17.0
    _draw_panel_header(c, x, y + h - header_h, w, header_h, "Task and VLM Evaluation", colors["navy"], colors["white"])

    body_h = h - header_h - 2.0
    c.setFillColor(colors["panel"])
    c.setStrokeColor(colors["line"])
    c.setLineWidth(0.55)
    c.roundRect(x, y, w, body_h, 4, fill=1, stroke=1)

    inner_x = x + 7.0
    inner_w = w - 14.0
    top = y + body_h - 6.0

    # Question callout.
    question_h = 22.0
    qy = top - question_h
    c.setFillColor(colors["question"])
    c.setStrokeColor(colors["question_line"])
    c.roundRect(inner_x, qy, inner_w, question_h, 4, fill=1, stroke=1)
    c.setFillColor(colors["navy"])
    c.setFont("Helvetica-Bold", 6.8)
    question = "Which option most accurately describes the TARGET event?"
    q_lines = _wrap_to_width(c, question, font="Helvetica-Bold", size=6.8, max_width=inner_w - 12)
    q_base = qy + question_h / 2 + (3.0 if len(q_lines) == 2 else -1.8)
    for i, line in enumerate(q_lines):
        c.drawCentredString(x + w / 2, q_base - i * 7.8, line)

    # Exact repo options; no artificial rewriting, shortening, or ellipses.
    option_h = 17.2
    option_gap = 2.2
    options_top = qy - 4.0
    option_values = (("A", trial["option_a"]), ("B", trial["option_b"]), ("C", trial["option_c"]))
    option_bottom = options_top
    for i, (label, text) in enumerate(option_values):
        oy = options_top - option_h - i * (option_h + option_gap)
        option_bottom = oy
        c.setFillColor(colors["white"])
        c.setStrokeColor(colors["option_line"])
        c.setLineWidth(0.55)
        c.roundRect(inner_x, oy, inner_w, option_h, 4, fill=1, stroke=1)

        badge_x = inner_x + 11.5
        c.setFillColor(colors["option_badge"])
        c.setStrokeColor(colors["question_line"])
        c.circle(badge_x, oy + option_h / 2, 5.5, fill=1, stroke=1)
        c.setFillColor(colors["navy"])
        c.setFont("Helvetica-Bold", 6.5)
        c.drawCentredString(badge_x, oy + option_h / 2 - 2.1, label)

        text_x = inner_x + 21.0
        text_w = inner_w - 27.0
        size, lines = _option_lines(c, text, max_width=text_w, max_lines=2, max_size=5.25, min_size=4.4)
        c.setFillColor(colors["ink"])
        c.setFont("Helvetica", size)
        line_gap = size + 1.3
        first_y = oy + option_h / 2 + (line_gap / 2 if len(lines) == 2 else -size * 0.34)
        for j, line in enumerate(lines):
            c.drawString(text_x, first_y - j * line_gap, line)

    # Plain connector tree (no arrowheads): task -> two pretrained VLMs -> judgment.
    tree_top = option_bottom
    model_h = 18.0
    model_gap = 10.0
    model_w = (inner_w - model_gap) / 2.0
    model_y = y + 18.5
    left_model_x = inner_x
    right_model_x = left_model_x + model_w + model_gap

    stem_x = x + w / 2
    split_y = model_y + model_h + 5.0
    _draw_connector(c, stem_x, tree_top, stem_x, split_y, color=colors["connector"], width=0.9)
    _draw_connector(c, left_model_x + model_w / 2, split_y, right_model_x + model_w / 2, split_y, color=colors["connector"], width=0.9)
    _draw_connector(c, left_model_x + model_w / 2, split_y, left_model_x + model_w / 2, model_y + model_h, color=colors["connector"], width=0.9)
    _draw_connector(c, right_model_x + model_w / 2, split_y, right_model_x + model_w / 2, model_y + model_h, color=colors["connector"], width=0.9)

    for mx, name in ((left_model_x, "InternVL3.5-8B"), (right_model_x, "Qwen3-VL-4B")):
        c.setFillColor(colors["model"])
        c.setStrokeColor(colors["navy"])
        c.setLineWidth(0.65)
        c.roundRect(mx, model_y, model_w, model_h, 4, fill=1, stroke=1)
        size = _fit_text(c, name, font="Helvetica-Bold", max_size=6.5, min_size=5.4, max_width=model_w - 8)
        c.setFillColor(colors["ink"])
        c.setFont("Helvetica-Bold", size)
        c.drawCentredString(mx + model_w / 2, model_y + 6.1, name)

    result_x = inner_x + 12.0
    result_y = y + 1.5
    result_w = inner_w - 24.0
    result_h = 14.0
    join_y = result_y + result_h + 3.0
    _draw_connector(c, left_model_x + model_w / 2, model_y, left_model_x + model_w / 2, join_y, color=colors["connector"], width=0.9)
    _draw_connector(c, right_model_x + model_w / 2, model_y, right_model_x + model_w / 2, join_y, color=colors["connector"], width=0.9)
    _draw_connector(c, left_model_x + model_w / 2, join_y, right_model_x + model_w / 2, join_y, color=colors["connector"], width=0.9)
    _draw_connector(c, stem_x, join_y, stem_x, result_y + result_h, color=colors["connector"], width=0.9)

    c.setFillColor(colors["result"])
    c.setStrokeColor(colors["result_line"])
    c.setLineWidth(0.8)
    c.roundRect(result_x, result_y, result_w, result_h, 4, fill=1, stroke=1)
    c.setFillColor(colors["navy"])
    c.setFont("Helvetica-Bold", 6.5)
    c.drawCentredString(x + w / 2, result_y + 5.6, "Event-Profile Judgment (A / B / C)")


def build_tce_method_diagram(
    *, config_path: str | Path = "configs/tce.yaml", output_path: str | Path | None = None
) -> Path:
    """Generate the double-column-wide TCE protocol figure (caption excluded)."""
    try:
        from reportlab.lib.colors import Color, HexColor, white
        from reportlab.lib.units import inch
        from reportlab.pdfgen import canvas as pdf_canvas
    except ImportError as exc:  # pragma: no cover
        raise TCEError("designer requires reportlab; install the repository requirements") from exc

    config = load_config(config_path)
    method = _method_contract(config)
    example = _load_example(config)
    if example["target_id"] == DEFAULT_EXAMPLE_TARGET_ID and example["trial"].get("correct_option") != "A":
        raise TCEError("Pinned Figure 1 Burglary example must retain repo option A as the correct human-grounded answer")
    selected_rows = _representative_sampling_rows(example)
    frames = _decode_frames(example["video_path"], selected_rows)

    if output_path is None:
        output = configured_path(config, "diagrams_root", "designer/diagrams") / "tce-method.pdf"
    else:
        output = resolve_repo_path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    page_width = FIGURE_WIDTH_IN * inch
    page_height = FIGURE_HEIGHT_IN * inch
    c = pdf_canvas.Canvas(str(output), pagesize=(page_width, page_height), invariant=1, pageCompression=1)
    c.setTitle("Temporal Context Evaluation (TCE) protocol")
    c.setAuthor("TCE")
    c.setSubject("Double-column publication methodology figure; manuscript caption excluded")

    colors = {
        "navy": HexColor("#153F68"),
        "ink": HexColor("#121820"),
        "muted": HexColor("#5B6570"),
        "line": HexColor("#AAB4BF"),
        "panel": HexColor("#F7F9FB"),
        "white": white,
        "target": HexColor("#D84444"),
        "target_pale": HexColor("#FBE8E8"),
        "ite": HexColor("#FBEDEF"),
        "ctx1": HexColor("#E6F0FB"),
        "ctx2": HexColor("#EAF4E6"),
        "ctx3": HexColor("#F0EBF8"),
        "result": HexColor("#FFF7DE"),
        "result_line": HexColor("#A88935"),
        "footer": HexColor("#EAF2FA"),
        "film": HexColor("#171717"),
        "film_line": HexColor("#D6DADF"),
        "condition_label": HexColor("#DCEAF8"),
        "question": HexColor("#E4F0FB"),
        "question_line": HexColor("#9CB9D6"),
        "option_line": HexColor("#C7CFD7"),
        "option_badge": HexColor("#EAF3FB"),
        "model": HexColor("#E4EFF9"),
        "connector": HexColor("#6E747B"),
    }

    margin = 6.0
    inner_w = page_width - 2 * margin

    # Compact title banner: this is internal figure labeling, not the manuscript caption.
    banner_h = 21.0
    banner_y = page_height - margin - banner_h
    c.setFillColor(colors["navy"])
    c.roundRect(margin, banner_y, inner_w, banner_h, 5, fill=1, stroke=0)
    title = "TCE Protocol: Progressive Video Temporal Context"
    size = _fit_text(c, title, font="Helvetica-Bold", max_size=9.3, min_size=7.8, max_width=inner_w - 16)
    c.setFillColor(colors["white"])
    c.setFont("Helvetica-Bold", size)
    c.drawCentredString(page_width / 2, banner_y + 7.0, title)

    # Representative real-video filmstrip.
    film_h = 59.5
    film_y = banner_y - 4.5 - film_h
    _draw_top_filmstrip(c, frames, x=margin, y=film_y, w=inner_w, h=film_h, colors=colors)

    # Two-panel methodology flow: temporal conditions + combined task/VLM evaluation.
    middle_y = 9.5
    middle_top = film_y - 8.0
    middle_h = middle_top - middle_y
    gap = 6.0
    left_w = 259.0
    right_w = inner_w - left_w - gap
    left_x = margin
    right_x = left_x + left_w + gap

    _draw_conditions(c, frames, x=left_x, y=middle_y, w=left_w, h=middle_h, colors=colors)
    _draw_task_and_vlms(c, example["trial"], x=right_x, y=middle_y, w=right_w, h=middle_h, colors=colors)


    c.showPage()
    c.save()

    if not output.is_file() or output.stat().st_size < 5000 or output.read_bytes()[:5] != b"%PDF-":
        raise TCEError(f"Method diagram was not created correctly: {output}")
    return output
