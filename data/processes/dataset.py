"""UCA/UCF-Crime source interface and deterministic TCE source manifest.

Phase 3 established the real repository-local UCA layout.  Phase 4 extends
that read-only source interface with deterministic ``sources.csv`` creation.
The original dataset under ``data/dataset/uca`` is never modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence


SPLIT_FILES: Mapping[str, tuple[str, str]] = {
    "train": ("UCFCrime_Train.json", "UCFCrime_Train.txt"),
    "validation": ("UCFCrime_Val.json", "UCFCrime_Val.txt"),
    "test": ("UCFCrime_Test.json", "UCFCrime_Test.txt"),
}
SPLIT_ORDER: Mapping[str, int] = {"train": 0, "validation": 1, "test": 2}
VIDEO_ROOT_PARTS = ("UCF_Crimes", "UCF_Crimes", "Videos")
NORMAL_CATEGORIES = frozenset(
    {
        "Testing_Normal_Videos_Anomaly",
        "Training_Normal_Videos_Anomaly",
        "z_Normal_Videos_event",
    }
)
VIDEO_SUFFIXES = frozenset({".mp4"})
SOURCE_FIELDS = (
    "source_id",
    "uca_video_id",
    "uca_split",
    "crime_category",
    "video_path",
    "annotation_path",
    "duration_sec",
    "fps",
    "width",
    "height",
    "annotation_count",
    "eligible",
    "exclusion_reason",
    "dataset_version",
)


class DatasetError(RuntimeError):
    """Base error for source/data-processing failures."""


class DatasetLayoutError(DatasetError):
    """The repository-local source dataset does not match the inspected layout."""


class AnnotationIntegrityError(DatasetError):
    """A source annotation violates the UCA integrity contract."""


class AmbiguousVideoError(DatasetError):
    """A UCA identifier maps ambiguously to physical videos."""


@dataclass(frozen=True, slots=True)
class PhysicalVideo:
    video_id: str
    category: str
    relative_path: str
    absolute_path: str
    is_normal: bool


@dataclass(frozen=True, slots=True)
class UCAEvent:
    split: str
    video_id: str
    category: str
    annotation_index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    annotation: str
    source_duration_sec: float
    video_path: str
    annotation_path: str


@dataclass(frozen=True, slots=True)
class VideoProperties:
    duration_sec: float
    fps: float
    width: int
    height: int
    decodable: bool
    frame_count: int | None = None
    error: str = ""


@dataclass(frozen=True, slots=True)
class DatasetInspection:
    dataset_root: str
    video_root: str
    physical_video_files: int
    physical_unique_stems: int
    physical_anomalous_files: int
    physical_normal_files: int
    duplicate_stem_count: int
    duplicate_stems: dict[str, list[str]]
    uca_video_entries: int
    uca_event_annotations: int
    annotated_anomalous_videos: int
    anomalous_uca_events: int
    annotated_normal_video_ids: int
    normal_uca_events: int
    split_video_counts: dict[str, int]
    split_event_counts: dict[str, int]
    split_anomalous_video_counts: dict[str, int]
    split_anomalous_event_counts: dict[str, int]
    split_normal_video_counts: dict[str, int]
    split_normal_event_counts: dict[str, int]
    split_overlaps: dict[str, list[str]]
    json_video_ids_without_mp4: list[str]
    anomalous_physical_videos_without_uca: list[str]
    timestamp_sentence_mismatches: list[str]
    invalid_timestamp_records: list[str]
    duration_violations: list[str]
    empty_annotation_records: list[str]
    txt_json_event_parity: dict[str, bool]
    txt_final_newline: dict[str, bool]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def integrity_ok(self) -> bool:
        return not any(
            (
                self.json_video_ids_without_mp4,
                self.timestamp_sentence_mismatches,
                self.invalid_timestamp_records,
                self.duration_violations,
                self.empty_annotation_records,
            )
        ) and all(self.txt_json_event_parity.values())


@dataclass(frozen=True, slots=True)
class SourceBuildResult:
    output_path: str
    source_count: int
    eligible_count: int
    excluded_count: int
    changed: bool
    dry_run: bool
    dataset_version: str


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_repo_path(path: str | Path) -> Path:
    value = Path(path).expanduser()
    if not value.is_absolute():
        value = repository_root() / value
    return value.resolve()


def repo_relative(path: str | Path) -> str:
    value = Path(path).expanduser().resolve()
    try:
        return value.relative_to(repository_root().resolve()).as_posix()
    except ValueError:
        return str(value)


def load_config(config_path: str | Path = "configs/tce.yaml") -> dict[str, Any]:
    path = resolve_repo_path(config_path)
    if not path.is_file():
        raise DatasetError(f"TCE config does not exist: {path}")
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment error
        raise DatasetError("PyYAML is required to read configs/tce.yaml") from exc
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise DatasetError(f"Expected YAML mapping in {path}")
    return payload


def configured_path(config: Mapping[str, Any], key: str, fallback: str) -> Path:
    paths = config.get("paths", {})
    value = paths.get(key, fallback) if isinstance(paths, Mapping) else fallback
    return resolve_repo_path(str(value))


def dataset_version(config: Mapping[str, Any]) -> str:
    project = config.get("project", {})
    if isinstance(project, Mapping):
        for key in ("benchmark_version", "version"):
            value = project.get(key)
            if value is not None and str(value).strip():
                return str(value).strip()
    raise DatasetError("project.benchmark_version or project.version is required")


def project_seed(config: Mapping[str, Any]) -> int:
    project = config.get("project", {})
    try:
        return int(project.get("seed", 42)) if isinstance(project, Mapping) else 42
    except (TypeError, ValueError) as exc:
        raise DatasetError("project.seed must be an integer") from exc


def stable_id(prefix: str, *parts: object, length: int = 12) -> str:
    material = "\x1f".join(str(part) for part in parts)
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}_{digest}"


def derive_seed(base_seed: int, *parts: object) -> int:
    material = "\x1f".join([str(base_seed), *(str(p) for p in parts)])
    return int(hashlib.sha256(material.encode("utf-8")).hexdigest()[:8], 16)


def format_float(value: float) -> str:
    text = f"{float(value):.6f}".rstrip("0").rstrip(".")
    return text or "0"


def serialize_bool(value: bool) -> str:
    return "true" if bool(value) else "false"


def parse_bool(value: str | bool | None) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() == "true"


def read_csv_rows(path: str | Path, expected_fields: Sequence[str] | None = None) -> list[dict[str, str]]:
    csv_path = resolve_repo_path(path)
    if not csv_path.is_file():
        return []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if expected_fields is not None and tuple(reader.fieldnames or ()) != tuple(expected_fields):
            raise DatasetError(
                f"CSV header mismatch in {csv_path}: expected {tuple(expected_fields)}, "
                f"got {tuple(reader.fieldnames or ())}"
            )
        return [dict(row) for row in reader]


def render_csv(fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(fields), lineterminator="\n", extrasaction="raise")
    writer.writeheader()
    for row in rows:
        writer.writerow({field: "" if row.get(field) is None else str(row.get(field, "")) for field in fields})
    return buffer.getvalue().encode("utf-8")


def atomic_write_csv(
    path: str | Path,
    fields: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    *,
    dry_run: bool = False,
    force: bool = False,
) -> bool:
    output = resolve_repo_path(path)
    payload = render_csv(fields, rows)
    existing = output.read_bytes() if output.is_file() else None
    changed = force or existing != payload
    if dry_run or not changed:
        return changed
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=output.parent, prefix=f".{output.name}.", suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    return True


def default_dataset_root() -> Path:
    return repository_root() / "data" / "dataset" / "uca"


def resolve_dataset_root(dataset_root: str | Path | None = None) -> Path:
    root = default_dataset_root() if dataset_root is None else resolve_repo_path(dataset_root)
    if not root.is_dir():
        raise DatasetLayoutError(f"UCA dataset root does not exist: {root}")
    return root


def video_root(dataset_root: str | Path | None = None) -> Path:
    root = resolve_dataset_root(dataset_root)
    path = root.joinpath(*VIDEO_ROOT_PARTS)
    if not path.is_dir():
        raise DatasetLayoutError(f"Expected UCF-Crime video root is missing: {path}")
    return path


def validate_source_layout(dataset_root: str | Path | None = None) -> Path:
    root = resolve_dataset_root(dataset_root)
    missing: list[Path] = []
    for json_name, txt_name in SPLIT_FILES.values():
        for name in (json_name, txt_name):
            if not (root / name).is_file():
                missing.append(root / name)
    vr = root.joinpath(*VIDEO_ROOT_PARTS)
    if not vr.is_dir():
        missing.append(vr)
    if missing:
        raise DatasetLayoutError("Missing required UCA paths:\n" + "\n".join(f"  - {p}" for p in missing))
    return root


def iter_physical_videos(dataset_root: str | Path | None = None) -> Iterator[PhysicalVideo]:
    root = validate_source_layout(dataset_root)
    vr = root.joinpath(*VIDEO_ROOT_PARTS)
    for path in sorted(vr.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
            continue
        rel_vr = path.relative_to(vr)
        if len(rel_vr.parts) < 2:
            raise DatasetLayoutError(f"Video is not below a category directory: {path}")
        category = rel_vr.parts[0]
        yield PhysicalVideo(
            video_id=path.stem,
            category=category,
            relative_path=path.relative_to(root).as_posix(),
            absolute_path=str(path.resolve()),
            is_normal=category in NORMAL_CATEGORIES,
        )


def index_physical_videos(dataset_root: str | Path | None = None) -> dict[str, tuple[PhysicalVideo, ...]]:
    by_stem: defaultdict[str, list[PhysicalVideo]] = defaultdict(list)
    for video in iter_physical_videos(dataset_root):
        by_stem[video.video_id].append(video)
    return {stem: tuple(items) for stem, items in sorted(by_stem.items())}


def _load_split_json(path: Path) -> dict[str, dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AnnotationIntegrityError(f"Unable to read {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise AnnotationIntegrityError(f"Expected top-level object in {path}")
    return payload


def load_annotation_documents(dataset_root: str | Path | None = None) -> dict[str, dict[str, dict[str, Any]]]:
    root = validate_source_layout(dataset_root)
    return {split: _load_split_json(root / names[0]) for split, names in SPLIT_FILES.items()}


def _classify_candidates(video_id: str, candidates: Sequence[PhysicalVideo]) -> tuple[str, bool]:
    if not candidates:
        raise AnnotationIntegrityError(f"UCA annotation has no matching MP4: {video_id}")
    if len(candidates) == 1:
        item = candidates[0]
        return item.category, item.is_normal
    if all(item.is_normal for item in candidates):
        return "<ambiguous-normal>", True
    raise AmbiguousVideoError(
        f"Anomalous/crime ID maps to multiple videos: {video_id}: "
        + ", ".join(item.relative_path for item in candidates)
    )


def _unique_anomalous_video(video_id: str, candidates: Sequence[PhysicalVideo]) -> PhysicalVideo:
    anomalous = [item for item in candidates if not item.is_normal]
    if len(anomalous) != 1:
        raise AmbiguousVideoError(
            f"Expected one anomalous video for {video_id}; found {len(anomalous)}"
        )
    return anomalous[0]


def _validate_annotation_record(
    split: str, video_id: str, record: Mapping[str, Any]
) -> tuple[float, list[list[float]], list[str]]:
    duration = record.get("duration")
    timestamps = record.get("timestamps")
    sentences = record.get("sentences")
    if not isinstance(duration, (int, float)) or float(duration) <= 0:
        raise AnnotationIntegrityError(f"{split}/{video_id}: invalid duration")
    if not isinstance(timestamps, list) or not isinstance(sentences, list):
        raise AnnotationIntegrityError(f"{split}/{video_id}: timestamps/sentences must be lists")
    if len(timestamps) != len(sentences):
        raise AnnotationIntegrityError(f"{split}/{video_id}: timestamp/sentence count mismatch")
    out_ts: list[list[float]] = []
    out_sentences: list[str] = []
    for index, (timestamp, sentence) in enumerate(zip(timestamps, sentences, strict=True)):
        if (
            not isinstance(timestamp, list)
            or len(timestamp) != 2
            or not all(isinstance(v, (int, float)) for v in timestamp)
        ):
            raise AnnotationIntegrityError(f"{split}/{video_id}[{index}]: invalid timestamp")
        start, end = map(float, timestamp)
        if start < 0 or end <= start or end > float(duration) + 1e-6:
            raise AnnotationIntegrityError(f"{split}/{video_id}[{index}]: invalid interval [{start}, {end}]")
        if not isinstance(sentence, str) or not sentence.strip():
            raise AnnotationIntegrityError(f"{split}/{video_id}[{index}]: empty annotation")
        out_ts.append([start, end])
        out_sentences.append(sentence)
    return float(duration), out_ts, out_sentences


def load_annotations(
    dataset_root: str | Path | None = None,
    *,
    anomalous_only: bool = True,
    strict: bool = True,
) -> list[UCAEvent]:
    root = validate_source_layout(dataset_root)
    index = index_physical_videos(root)
    documents = load_annotation_documents(root)
    events: list[UCAEvent] = []
    for split in SPLIT_FILES:
        json_name, _ = SPLIT_FILES[split]
        for video_id, raw in documents[split].items():
            candidates = index.get(video_id, ())
            try:
                category, is_normal = _classify_candidates(video_id, candidates)
                if anomalous_only and is_normal:
                    continue
                if is_normal and len(candidates) != 1:
                    if strict:
                        raise AmbiguousVideoError(
                            f"Cannot flatten ambiguous normal ID {video_id}; use inspect_dataset()"
                        )
                    continue
                physical = candidates[0] if is_normal else _unique_anomalous_video(video_id, candidates)
                duration, timestamps, sentences = _validate_annotation_record(split, video_id, raw)
            except DatasetError:
                if strict:
                    raise
                continue
            for annotation_index, (timestamp, sentence) in enumerate(zip(timestamps, sentences, strict=True)):
                start, end = timestamp
                events.append(
                    UCAEvent(
                        split=split,
                        video_id=video_id,
                        category=category,
                        annotation_index=annotation_index,
                        start_sec=start,
                        end_sec=end,
                        duration_sec=end - start,
                        annotation=sentence,
                        source_duration_sec=duration,
                        video_path=physical.relative_path,
                        annotation_path=json_name,
                    )
                )
    return events


def _count_nonempty_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _has_final_newline(path: Path) -> bool:
    raw = path.read_bytes()
    return bool(raw) and raw.endswith(b"\n")


def inspect_dataset(dataset_root: str | Path | None = None) -> DatasetInspection:
    root = validate_source_layout(dataset_root)
    physical = list(iter_physical_videos(root))
    index = index_physical_videos(root)
    documents = load_annotation_documents(root)
    duplicate_stems = {
        stem: [item.relative_path for item in items] for stem, items in index.items() if len(items) > 1
    }
    anomalous_physical = [item for item in physical if not item.is_normal]
    normal_physical = [item for item in physical if item.is_normal]

    split_video_counts: Counter[str] = Counter()
    split_event_counts: Counter[str] = Counter()
    split_anom_videos: Counter[str] = Counter()
    split_anom_events: Counter[str] = Counter()
    split_norm_videos: Counter[str] = Counter()
    split_norm_events: Counter[str] = Counter()
    all_ids: set[str] = set()
    annotated_anom: set[str] = set()
    annotated_norm: set[str] = set()
    missing: list[str] = []
    mismatches: list[str] = []
    invalid_ts: list[str] = []
    duration_violations: list[str] = []
    empty_annotations: list[str] = []
    total_events = anom_events = norm_events = 0
    txt_parity: dict[str, bool] = {}
    txt_newline: dict[str, bool] = {}

    for split, (json_name, txt_name) in SPLIT_FILES.items():
        data = documents[split]
        split_video_counts[split] = len(data)
        json_events = 0
        for video_id, record in data.items():
            all_ids.add(video_id)
            timestamps = record.get("timestamps", [])
            sentences = record.get("sentences", [])
            duration = record.get("duration")
            if not isinstance(timestamps, list):
                timestamps = []
                invalid_ts.append(f"{split}/{video_id}: timestamps-not-list")
            if not isinstance(sentences, list):
                sentences = []
                empty_annotations.append(f"{split}/{video_id}: sentences-not-list")
            json_events += len(timestamps)
            total_events += len(timestamps)
            if len(timestamps) != len(sentences):
                mismatches.append(f"{split}/{video_id}")
            candidates = index.get(video_id, ())
            if not candidates:
                missing.append(f"{split}/{video_id}")
                is_normal: bool | None = None
            else:
                try:
                    _, is_normal = _classify_candidates(video_id, candidates)
                except DatasetError as exc:
                    invalid_ts.append(str(exc))
                    is_normal = None
            if is_normal is True:
                annotated_norm.add(video_id)
                norm_events += len(timestamps)
                split_norm_videos[split] += 1
                split_norm_events[split] += len(timestamps)
            elif is_normal is False:
                annotated_anom.add(video_id)
                anom_events += len(timestamps)
                split_anom_videos[split] += 1
                split_anom_events[split] += len(timestamps)
            for i, timestamp in enumerate(timestamps):
                if (
                    not isinstance(timestamp, list)
                    or len(timestamp) != 2
                    or not all(isinstance(v, (int, float)) for v in timestamp)
                ):
                    invalid_ts.append(f"{split}/{video_id}[{i}]")
                    continue
                start, end = map(float, timestamp)
                if start < 0 or end <= start:
                    invalid_ts.append(f"{split}/{video_id}[{i}]")
                if isinstance(duration, (int, float)) and end > float(duration) + 1e-6:
                    duration_violations.append(f"{split}/{video_id}[{i}]")
            for i, sentence in enumerate(sentences):
                if not isinstance(sentence, str) or not sentence.strip():
                    empty_annotations.append(f"{split}/{video_id}[{i}]")
        split_event_counts[split] = json_events
        txt_path = root / txt_name
        txt_parity[split] = _count_nonempty_lines(txt_path) == json_events
        txt_newline[split] = _has_final_newline(txt_path)

    split_overlaps: dict[str, list[str]] = {}
    names = list(SPLIT_FILES)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            split_overlaps[f"{left}_vs_{right}"] = sorted(set(documents[left]) & set(documents[right]))

    anomalous_without_uca = sorted(
        item.relative_path for item in anomalous_physical if item.video_id not in all_ids
    )
    return DatasetInspection(
        dataset_root=str(root),
        video_root=str(root.joinpath(*VIDEO_ROOT_PARTS)),
        physical_video_files=len(physical),
        physical_unique_stems=len(index),
        physical_anomalous_files=len(anomalous_physical),
        physical_normal_files=len(normal_physical),
        duplicate_stem_count=len(duplicate_stems),
        duplicate_stems=duplicate_stems,
        uca_video_entries=sum(split_video_counts.values()),
        uca_event_annotations=total_events,
        annotated_anomalous_videos=len(annotated_anom),
        anomalous_uca_events=anom_events,
        annotated_normal_video_ids=len(annotated_norm),
        normal_uca_events=norm_events,
        split_video_counts=dict(split_video_counts),
        split_event_counts=dict(split_event_counts),
        split_anomalous_video_counts=dict(split_anom_videos),
        split_anomalous_event_counts=dict(split_anom_events),
        split_normal_video_counts=dict(split_norm_videos),
        split_normal_event_counts=dict(split_norm_events),
        split_overlaps=split_overlaps,
        json_video_ids_without_mp4=sorted(missing),
        anomalous_physical_videos_without_uca=anomalous_without_uca,
        timestamp_sentence_mismatches=mismatches,
        invalid_timestamp_records=invalid_ts,
        duration_violations=duration_violations,
        empty_annotation_records=empty_annotations,
        txt_json_event_parity=txt_parity,
        txt_final_newline=txt_newline,
    )


def _parse_rate(value: str | None) -> float:
    if not value or value in {"0/0", "N/A"}:
        return 0.0
    if "/" in value:
        numerator, denominator = value.split("/", 1)
        try:
            den = float(denominator)
            return float(numerator) / den if den else 0.0
        except ValueError:
            return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def _require_binary(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise DatasetError(f"Required executable '{name}' was not found on PATH")
    return path


def probe_video(path: str | Path, *, decode_check: bool = True, count_frames: bool = False) -> VideoProperties:
    video = Path(path).expanduser().resolve()
    if not video.is_file():
        return VideoProperties(0.0, 0.0, 0, 0, False, None, "missing_file")
    try:
        ffprobe = _require_binary("ffprobe")
        entries = "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration"
        if count_frames:
            entries = "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,nb_read_frames,duration"
        command = [
            ffprobe,
            "-v", "error",
            "-select_streams", "v:0",
        ]
        if count_frames:
            command.append("-count_frames")
        command += ["-show_entries", f"{entries}:format=duration", "-of", "json", str(video)]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=90, check=False)
        if completed.returncode != 0:
            return VideoProperties(0.0, 0.0, 0, 0, False, None, f"ffprobe_error:{completed.stderr.strip()[:300]}")
        payload = json.loads(completed.stdout or "{}")
        streams = payload.get("streams", [])
        if not streams:
            return VideoProperties(0.0, 0.0, 0, 0, False, None, "no_video_stream")
        stream = streams[0]
        width = int(stream.get("width") or 0)
        height = int(stream.get("height") or 0)
        fps = _parse_rate(stream.get("avg_frame_rate")) or _parse_rate(stream.get("r_frame_rate"))
        duration_raw = stream.get("duration") or payload.get("format", {}).get("duration") or 0
        try:
            duration = float(duration_raw)
        except (TypeError, ValueError):
            duration = 0.0
        frame_raw = stream.get("nb_read_frames") or stream.get("nb_frames")
        try:
            frame_count = int(frame_raw) if frame_raw not in (None, "N/A") else None
        except (TypeError, ValueError):
            frame_count = None
        decodable = True
        errors: list[str] = []
        if decode_check:
            ffmpeg = _require_binary("ffmpeg")
            decoded = subprocess.run(
                [ffmpeg, "-v", "error", "-i", str(video), "-map", "0:v:0", "-frames:v", "1", "-f", "null", "-"],
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            decodable = decoded.returncode == 0
            if not decodable:
                errors.append(f"decode_error:{decoded.stderr.strip()[:240]}")
        if duration <= 0:
            errors.append("nonpositive_duration")
        if fps <= 0:
            errors.append("nonpositive_fps")
        if width <= 0 or height <= 0:
            errors.append("invalid_dimensions")
        return VideoProperties(
            max(duration, 0.0), max(fps, 0.0), max(width, 0), max(height, 0), decodable, frame_count, ";".join(errors)
        )
    except Exception as exc:  # retain an explicit excluded row instead of aborting whole manifest
        return VideoProperties(0.0, 0.0, 0, 0, False, None, f"probe_error:{type(exc).__name__}:{exc}")


def extract_clip(
    source_path: str | Path,
    start_sec: float,
    end_sec: float,
    output_path: str | Path,
    *,
    force: bool = False,
    dry_run: bool = False,
) -> tuple[str, float]:
    """Accurately re-encode one video-only clip and return repo path/duration."""

    source = resolve_repo_path(source_path)
    output = resolve_repo_path(output_path)
    requested = float(end_sec) - float(start_sec)
    if requested <= 0:
        raise DatasetError(f"Invalid clip interval [{start_sec}, {end_sec}]")
    if not source.is_file():
        raise DatasetError(f"Source video does not exist: {source}")
    if output.is_file() and not force:
        props = probe_video(output, decode_check=True)
        if props.decodable and abs(props.duration_sec - requested) <= 0.20:
            return repo_relative(output), props.duration_sec
    if dry_run:
        return repo_relative(output), requested
    ffmpeg = _require_binary("ffmpeg")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(f".{output.stem}.tmp{output.suffix}")
    temp.unlink(missing_ok=True)
    command = [
        ffmpeg,
        "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source),
        "-ss", format_float(start_sec),
        "-t", format_float(requested),
        "-map", "0:v:0",
        "-an",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(temp),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)
    if completed.returncode != 0:
        temp.unlink(missing_ok=True)
        raise DatasetError(f"ffmpeg clip extraction failed for {source}: {completed.stderr.strip()[:500]}")
    os.replace(temp, output)
    props = probe_video(output, decode_check=True)
    if not props.decodable or props.duration_sec <= 0:
        raise DatasetError(f"Extracted clip failed decode validation: {output}: {props.error}")
    return repo_relative(output), props.duration_sec


def _collect_source_candidates(dataset_root: Path) -> list[tuple[str, PhysicalVideo, int, Path]]:
    index = index_physical_videos(dataset_root)
    documents = load_annotation_documents(dataset_root)
    rows: list[tuple[str, PhysicalVideo, int, Path]] = []
    seen: set[str] = set()
    for split in SPLIT_FILES:
        json_name, _ = SPLIT_FILES[split]
        for video_id, raw in documents[split].items():
            candidates = index.get(video_id, ())
            _, is_normal = _classify_candidates(video_id, candidates)
            if is_normal:
                continue
            physical = _unique_anomalous_video(video_id, candidates)
            declared_duration, timestamps, _ = _validate_annotation_record(split, video_id, raw)
            if video_id in seen:
                raise AnnotationIntegrityError(f"Anomalous video occurs in multiple splits: {video_id}")
            seen.add(video_id)
            rows.append((split, physical, len(timestamps), dataset_root / json_name))
    rows.sort(key=lambda x: (SPLIT_ORDER[x[0]], x[1].category, x[1].video_id))
    return rows


def build_sources(
    *,
    config_path: str | Path = "configs/tce.yaml",
    dataset_root: str | Path | None = None,
    output_path: str | Path | None = None,
    workers: int = 8,
    force: bool = False,
    dry_run: bool = False,
    verbose: bool = False,
    probe_fn: Callable[..., VideoProperties] | None = None,
) -> SourceBuildResult:
    config = load_config(config_path)
    root = resolve_dataset_root(dataset_root or configured_path(config, "dataset_root", "data/dataset/uca"))
    validate_source_layout(root)
    output = resolve_repo_path(output_path or (configured_path(config, "metadata_root", "data/metadata") / "sources.csv"))
    version = dataset_version(config)
    candidates = _collect_source_candidates(root)
    probe = probe_fn or probe_video
    workers = max(1, int(workers))
    properties: list[VideoProperties | None] = [None] * len(candidates)

    def one(index: int) -> tuple[int, VideoProperties]:
        return index, probe(candidates[index][1].absolute_path, decode_check=True)

    if verbose:
        print(f"Probing {len(candidates):,} annotated anomalous/crime source videos...")
    if workers == 1:
        for i in range(len(candidates)):
            _, properties[i] = one(i)
            if verbose and ((i + 1) % 50 == 0 or i + 1 == len(candidates)):
                print(f"  probed {i + 1:,}/{len(candidates):,}")
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(one, i) for i in range(len(candidates))]
            completed_count = 0
            for future in as_completed(futures):
                i, result = future.result()
                properties[i] = result
                completed_count += 1
                if verbose and (completed_count % 50 == 0 or completed_count == len(candidates)):
                    print(f"  probed {completed_count:,}/{len(candidates):,}")

    rows: list[dict[str, str]] = []
    for candidate, props in zip(candidates, properties, strict=True):
        split, physical, annotation_count, annotation_path = candidate
        assert props is not None
        reasons: list[str] = []
        if props.error:
            reasons.append(props.error)
        eligible = not reasons and props.decodable and annotation_count > 0
        rows.append(
            {
                "source_id": stable_id("src", physical.video_id),
                "uca_video_id": physical.video_id,
                "uca_split": split,
                "crime_category": physical.category,
                "video_path": repo_relative(physical.absolute_path),
                "annotation_path": repo_relative(annotation_path),
                "duration_sec": format_float(props.duration_sec),
                "fps": format_float(props.fps),
                "width": str(props.width),
                "height": str(props.height),
                "annotation_count": str(annotation_count),
                "eligible": serialize_bool(eligible),
                "exclusion_reason": ";".join(reasons),
                "dataset_version": version,
            }
        )
    _validate_source_rows(rows)
    changed = atomic_write_csv(output, SOURCE_FIELDS, rows, dry_run=dry_run, force=force)
    eligible_count = sum(parse_bool(row["eligible"]) for row in rows)
    return SourceBuildResult(
        output_path=str(output),
        source_count=len(rows),
        eligible_count=eligible_count,
        excluded_count=len(rows) - eligible_count,
        changed=changed,
        dry_run=dry_run,
        dataset_version=version,
    )


def _validate_source_rows(rows: Sequence[Mapping[str, str]]) -> None:
    ids: set[str] = set()
    videos: set[str] = set()
    for row in rows:
        if row["source_id"] in ids or not row["source_id"]:
            raise DatasetError(f"Duplicate/empty source_id: {row['source_id']!r}")
        ids.add(row["source_id"])
        if row["uca_video_id"] in videos or not row["uca_video_id"]:
            raise DatasetError(f"Duplicate/empty UCA video ID: {row['uca_video_id']!r}")
        videos.add(row["uca_video_id"])
        if row["crime_category"] in NORMAL_CATEGORIES:
            raise DatasetError(f"Normal source leaked into manifest: {row['uca_video_id']}")
        if row["uca_split"] not in SPLIT_FILES:
            raise DatasetError(f"Invalid split: {row['uca_split']}")
        if int(row["annotation_count"]) <= 0:
            raise DatasetError(f"Source has no UCA annotations: {row['uca_video_id']}")
        eligible = parse_bool(row["eligible"])
        if eligible:
            if row["exclusion_reason"]:
                raise DatasetError(f"Eligible source has exclusion reason: {row['uca_video_id']}")
            if (
                float(row["duration_sec"]) <= 0
                or float(row["fps"]) <= 0
                or int(row["width"]) <= 0
                or int(row["height"]) <= 0
            ):
                raise DatasetError(f"Eligible source has invalid properties: {row['uca_video_id']}")
        elif not row["exclusion_reason"]:
            raise DatasetError(f"Excluded source lacks reason: {row['uca_video_id']}")


def validate_sources_csv(path: str | Path | None = None, *, config_path: str | Path = "configs/tce.yaml") -> dict[str, int]:
    config = load_config(config_path)
    source_path = resolve_repo_path(path or (configured_path(config, "metadata_root", "data/metadata") / "sources.csv"))
    rows = read_csv_rows(source_path, SOURCE_FIELDS)
    if not rows:
        raise DatasetError(f"sources.csv has no source rows: {source_path}")
    _validate_source_rows(rows)
    eligible = sum(parse_bool(row["eligible"]) for row in rows)
    return {"rows": len(rows), "eligible": eligible, "excluded": len(rows) - eligible}


def print_inspection_summary(report: DatasetInspection) -> None:
    print("=" * 72)
    print("TCE PHASE-3 UCA DATASET INSPECTION")
    print("=" * 72)
    print(f"Dataset root                    : {report.dataset_root}")
    print(f"Physical MP4 files              : {report.physical_video_files:,}")
    print(f"Unique video stems              : {report.physical_unique_stems:,}")
    print(f"Duplicate stems                 : {report.duplicate_stem_count:,}")
    print(f"Physical anomalous/crime files  : {report.physical_anomalous_files:,}")
    print(f"Physical normal files           : {report.physical_normal_files:,}")
    print()
    print(f"UCA video entries               : {report.uca_video_entries:,}")
    print(f"UCA event annotations           : {report.uca_event_annotations:,}")
    print(f"Annotated anomalous videos      : {report.annotated_anomalous_videos:,}")
    print(f"Anomalous UCA events            : {report.anomalous_uca_events:,}")
    print(f"Annotated normal video IDs      : {report.annotated_normal_video_ids:,}")
    print(f"Normal UCA events               : {report.normal_uca_events:,}")
    print()
    print("Split summary:")
    for split in SPLIT_FILES:
        print(
            f"  {split:10s} videos={report.split_video_counts.get(split, 0):5,d} "
            f"events={report.split_event_counts.get(split, 0):6,d} "
            f"anomalous_videos={report.split_anomalous_video_counts.get(split, 0):5,d} "
            f"anomalous_events={report.split_anomalous_event_counts.get(split, 0):6,d}"
        )
    print()
    print(f"Annotated IDs without MP4       : {len(report.json_video_ids_without_mp4):,}")
    print(f"Anomalous MP4s without UCA       : {len(report.anomalous_physical_videos_without_uca):,}")
    print(f"Timestamp/sentence mismatches    : {len(report.timestamp_sentence_mismatches):,}")
    print(f"Invalid timestamp records        : {len(report.invalid_timestamp_records):,}")
    print(f"Duration violations              : {len(report.duration_violations):,}")
    print(f"Empty annotations                : {len(report.empty_annotation_records):,}")
    print(f"TXT/JSON event parity            : {all(report.txt_json_event_parity.values())}")
    print(f"Integrity OK                     : {report.integrity_ok}")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect UCA and build/validate TCE sources.csv.")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--config", default="configs/tce.yaml")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--check-load", action="store_true")
    parser.add_argument("--build-sources", action="store_true")
    parser.add_argument("--validate-sources", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    report = inspect_dataset(args.dataset_root)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print_inspection_summary(report)
    if args.check_load:
        print(f"\nStrict anomalous-only flattened events : {len(load_annotations(args.dataset_root)):,}")
    if args.build_sources:
        result = build_sources(
            config_path=args.config,
            dataset_root=args.dataset_root,
            workers=args.workers,
            force=args.force,
            dry_run=args.dry_run,
            verbose=args.verbose,
        )
        print("\n" + "=" * 72)
        print("TCE PHASE-4 SOURCE MANIFEST")
        print("=" * 72)
        print(f"Output          : {result.output_path}")
        print(f"Dataset version : {result.dataset_version}")
        print(f"Source rows     : {result.source_count:,}")
        print(f"Eligible        : {result.eligible_count:,}")
        print(f"Excluded        : {result.excluded_count:,}")
        print(f"File state      : {'dry-run' if result.dry_run else ('changed' if result.changed else 'unchanged')}")
    if args.validate_sources:
        validation = validate_sources_csv(config_path=args.config)
        print(f"\nSources schema valid: {validation}")
    return 0 if report.integrity_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
