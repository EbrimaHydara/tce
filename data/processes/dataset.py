"""Read-only interface to the copied UCA/UCF-Crime source dataset.

Phase 3 implementation
----------------------
This module is intentionally limited to source-dataset discovery, inspection,
annotation loading, physical-video indexing, split/category interpretation,
and anomalous/crime-only filtering.

It MUST NOT modify files under ``data/dataset/uca``.  Construction of the
persistent TCE ``sources.csv`` manifest is completed in Phase 4.

The implementation reflects the actual local UCA layout inspected during
Phase 3:

    data/dataset/uca/
    ├── UCFCrime_Train.json
    ├── UCFCrime_Train.txt
    ├── UCFCrime_Val.json
    ├── UCFCrime_Val.txt
    ├── UCFCrime_Test.json
    ├── UCFCrime_Test.txt
    └── UCF_Crimes/UCF_Crimes/Videos/<category>/*.mp4

The UCA JSON files are the primary structured annotation source.  Their TXT
counterparts are retained as provenance/consistency records.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


# ---------------------------------------------------------------------------
# Observed dataset layout
# ---------------------------------------------------------------------------

SPLIT_FILES: Mapping[str, tuple[str, str]] = {
    "train": ("UCFCrime_Train.json", "UCFCrime_Train.txt"),
    "validation": ("UCFCrime_Val.json", "UCFCrime_Val.txt"),
    "test": ("UCFCrime_Test.json", "UCFCrime_Test.txt"),
}

VIDEO_ROOT_PARTS: tuple[str, ...] = (
    "UCF_Crimes",
    "UCF_Crimes",
    "Videos",
)

# These directories are source-dataset categories that TCE must never retain
# as targets or ITC donors.  They remain untouched in the copied source data.
NORMAL_CATEGORIES: frozenset[str] = frozenset(
    {
        "Testing_Normal_Videos_Anomaly",
        "Training_Normal_Videos_Anomaly",
        "z_Normal_Videos_event",
    }
)

VIDEO_SUFFIXES: frozenset[str] = frozenset({".mp4"})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DatasetError(RuntimeError):
    """Base error for UCA source-interface failures."""


class DatasetLayoutError(DatasetError):
    """Raised when the copied source tree does not match the inspected layout."""


class AnnotationIntegrityError(DatasetError):
    """Raised when UCA annotations fail required structural checks."""


class AmbiguousVideoError(DatasetError):
    """Raised when an annotation cannot be mapped to one physical source video."""


# ---------------------------------------------------------------------------
# Data records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PhysicalVideo:
    """One physical MP4 in the copied UCF-Crime source tree."""

    video_id: str
    category: str
    relative_path: str
    absolute_path: str
    is_normal: bool


@dataclass(frozen=True, slots=True)
class UCAEvent:
    """One flattened human-authored UCA temporal annotation."""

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
class DatasetInspection:
    """Serializable result of a read-only Phase-3 dataset audit."""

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
        """Whether the annotation/source checks required for Phase 3 pass."""

        return not any(
            (
                self.json_video_ids_without_mp4,
                self.timestamp_sentence_mismatches,
                self.invalid_timestamp_records,
                self.duration_violations,
                self.empty_annotation_records,
            )
        ) and all(self.txt_json_event_parity.values())


# ---------------------------------------------------------------------------
# Paths and source discovery
# ---------------------------------------------------------------------------


def repository_root() -> Path:
    """Return the TCE repository root based on this module's location."""

    return Path(__file__).resolve().parents[2]


def default_dataset_root() -> Path:
    """Return the repository-local copied UCA dataset root."""

    return repository_root() / "data" / "dataset" / "uca"


def resolve_dataset_root(dataset_root: str | Path | None = None) -> Path:
    """Resolve and validate the requested UCA dataset root."""

    root = (
        default_dataset_root()
        if dataset_root is None
        else Path(dataset_root).expanduser()
    )
    root = root.resolve()

    if not root.is_dir():
        raise DatasetLayoutError(f"UCA dataset root does not exist: {root}")

    return root


def video_root(dataset_root: str | Path | None = None) -> Path:
    root = resolve_dataset_root(dataset_root)
    path = root.joinpath(*VIDEO_ROOT_PARTS)

    if not path.is_dir():
        raise DatasetLayoutError(
            "Expected UCF-Crime video root is missing: "
            f"{path}"
        )

    return path


def validate_source_layout(dataset_root: str | Path | None = None) -> Path:
    """Validate required files/directories without modifying the source tree."""

    root = resolve_dataset_root(dataset_root)

    missing: list[Path] = []

    for json_name, txt_name in SPLIT_FILES.values():
        for name in (json_name, txt_name):
            path = root / name
            if not path.is_file():
                missing.append(path)

    expected_video_root = root.joinpath(*VIDEO_ROOT_PARTS)
    if not expected_video_root.is_dir():
        missing.append(expected_video_root)

    if missing:
        rendered = "\n".join(f"  - {path}" for path in missing)
        raise DatasetLayoutError(
            "The copied UCA dataset is missing required Phase-3 paths:\n"
            f"{rendered}"
        )

    return root


def iter_physical_videos(
    dataset_root: str | Path | None = None,
) -> Iterator[PhysicalVideo]:
    """Yield every physical source MP4 exactly once."""

    root = validate_source_layout(dataset_root)
    videos_root = root.joinpath(*VIDEO_ROOT_PARTS)

    for path in sorted(videos_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
            continue

        relative_to_video_root = path.relative_to(videos_root)
        if len(relative_to_video_root.parts) < 2:
            raise DatasetLayoutError(
                "Video is not stored below a category directory: "
                f"{path}"
            )

        category = relative_to_video_root.parts[0]
        yield PhysicalVideo(
            video_id=path.stem,
            category=category,
            relative_path=path.relative_to(root).as_posix(),
            absolute_path=str(path.resolve()),
            is_normal=category in NORMAL_CATEGORIES,
        )


def index_physical_videos(
    dataset_root: str | Path | None = None,
) -> dict[str, tuple[PhysicalVideo, ...]]:
    """Index physical videos by stem without collapsing duplicate stems.

    The inspected UCA copy contains duplicated normal-video stems across
    ``Testing_Normal_Videos_Anomaly`` and ``z_Normal_Videos_event``.  A
    multimap is therefore required even though anomalous/crime stems are
    unique.
    """

    by_stem: defaultdict[str, list[PhysicalVideo]] = defaultdict(list)

    for video in iter_physical_videos(dataset_root):
        by_stem[video.video_id].append(video)

    return {
        stem: tuple(items)
        for stem, items in sorted(by_stem.items())
    }


# ---------------------------------------------------------------------------
# UCA annotation loading
# ---------------------------------------------------------------------------


def _load_split_json(path: Path) -> dict[str, dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise AnnotationIntegrityError(
            f"Unable to read UCA JSON annotation file {path}: {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise AnnotationIntegrityError(
            f"Expected top-level JSON object in {path}, "
            f"got {type(payload).__name__}"
        )

    return payload


def load_annotation_documents(
    dataset_root: str | Path | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Load the three UCA JSON split documents without flattening them."""

    root = validate_source_layout(dataset_root)

    return {
        split: _load_split_json(root / json_name)
        for split, (json_name, _txt_name) in SPLIT_FILES.items()
    }


def _classify_candidates(
    video_id: str,
    candidates: Sequence[PhysicalVideo],
) -> tuple[str, bool]:
    """Return ``(category, is_normal)`` for a mapped annotation ID.

    Multiple physical matches are accepted only when every match is a known
    normal category.  TCE excludes such records anyway.  Any ambiguous
    anomalous mapping is a hard error.
    """

    if not candidates:
        raise AnnotationIntegrityError(
            f"UCA annotation has no matching physical MP4: {video_id}"
        )

    if len(candidates) == 1:
        item = candidates[0]
        return item.category, item.is_normal

    if all(item.is_normal for item in candidates):
        return "<ambiguous-normal>", True

    rendered = ", ".join(item.relative_path for item in candidates)
    raise AmbiguousVideoError(
        "An anomalous/crime annotation ID maps to multiple physical videos: "
        f"{video_id}: {rendered}"
    )


def _unique_anomalous_video(
    video_id: str,
    candidates: Sequence[PhysicalVideo],
) -> PhysicalVideo:
    anomalous = [item for item in candidates if not item.is_normal]

    if len(anomalous) != 1:
        rendered = ", ".join(item.relative_path for item in candidates)
        raise AmbiguousVideoError(
            "Expected exactly one anomalous/crime physical video for "
            f"{video_id}; found {len(anomalous)}. Candidates: {rendered}"
        )

    return anomalous[0]


def _validate_video_annotation_record(
    *,
    split: str,
    video_id: str,
    record: Mapping[str, Any],
) -> tuple[float, list[list[float]], list[str]]:
    duration = record.get("duration")
    timestamps = record.get("timestamps")
    sentences = record.get("sentences")

    if not isinstance(duration, (int, float)):
        raise AnnotationIntegrityError(
            f"{split}/{video_id}: missing or invalid numeric duration"
        )

    if not isinstance(timestamps, list):
        raise AnnotationIntegrityError(
            f"{split}/{video_id}: 'timestamps' must be a list"
        )

    if not isinstance(sentences, list):
        raise AnnotationIntegrityError(
            f"{split}/{video_id}: 'sentences' must be a list"
        )

    if len(timestamps) != len(sentences):
        raise AnnotationIntegrityError(
            f"{split}/{video_id}: timestamp/sentence count mismatch "
            f"({len(timestamps)} != {len(sentences)})"
        )

    normalized_timestamps: list[list[float]] = []
    normalized_sentences: list[str] = []

    for index, (timestamp, sentence) in enumerate(
        zip(timestamps, sentences, strict=True)
    ):
        if (
            not isinstance(timestamp, list)
            or len(timestamp) != 2
            or not all(isinstance(value, (int, float)) for value in timestamp)
        ):
            raise AnnotationIntegrityError(
                f"{split}/{video_id}[{index}]: invalid timestamp {timestamp!r}"
            )

        start_sec = float(timestamp[0])
        end_sec = float(timestamp[1])

        if start_sec < 0.0 or end_sec <= start_sec:
            raise AnnotationIntegrityError(
                f"{split}/{video_id}[{index}]: invalid interval "
                f"[{start_sec}, {end_sec}]"
            )

        if end_sec > float(duration) + 1e-6:
            raise AnnotationIntegrityError(
                f"{split}/{video_id}[{index}]: end timestamp {end_sec} "
                f"exceeds declared duration {duration}"
            )

        if not isinstance(sentence, str) or not sentence.strip():
            raise AnnotationIntegrityError(
                f"{split}/{video_id}[{index}]: annotation is empty"
            )

        normalized_timestamps.append([start_sec, end_sec])
        normalized_sentences.append(sentence)

    return float(duration), normalized_timestamps, normalized_sentences


def load_annotations(
    dataset_root: str | Path | None = None,
    *,
    anomalous_only: bool = True,
    strict: bool = True,
) -> list[UCAEvent]:
    """Load and flatten UCA event annotations.

    Parameters
    ----------
    dataset_root:
        Repository-local copied UCA root.  Defaults to
        ``data/dataset/uca`` in the TCE repository.
    anomalous_only:
        TCE's required default.  When true, normal/non-crime source records
        are excluded before event records are returned.
    strict:
        When true, malformed/missing source records raise immediately.
        TCE processing should use the default strict behavior.

    Notes
    -----
    ``anomalous_only=False`` is intended only for inspection.  The copied UCA
    source contains duplicate *normal* stems, so ambiguous normal records are
    not flattened into a fabricated single source path.
    """

    root = validate_source_layout(dataset_root)
    physical_index = index_physical_videos(root)
    documents = load_annotation_documents(root)

    flattened: list[UCAEvent] = []

    for split in SPLIT_FILES:
        json_name, _txt_name = SPLIT_FILES[split]
        annotation_path = (root / json_name).relative_to(root).as_posix()

        for video_id, raw_record in documents[split].items():
            candidates = physical_index.get(video_id, ())
            try:
                category, is_normal = _classify_candidates(
                    video_id,
                    candidates,
                )
            except DatasetError:
                if strict:
                    raise
                continue

            if anomalous_only and is_normal:
                continue

            if is_normal:
                # Inspection can classify these records, but a duplicated
                # normal stem must not be silently assigned to one physical
                # path.
                if len(candidates) != 1:
                    if strict:
                        raise AmbiguousVideoError(
                            "Cannot flatten ambiguous normal video ID "
                            f"{video_id} into one source path. "
                            "Use inspect_dataset() for all-source auditing."
                        )
                    continue
                physical = candidates[0]
            else:
                physical = _unique_anomalous_video(video_id, candidates)

            try:
                duration, timestamps, sentences = (
                    _validate_video_annotation_record(
                        split=split,
                        video_id=video_id,
                        record=raw_record,
                    )
                )
            except DatasetError:
                if strict:
                    raise
                continue

            for annotation_index, (timestamp, sentence) in enumerate(
                zip(timestamps, sentences, strict=True)
            ):
                start_sec, end_sec = timestamp
                flattened.append(
                    UCAEvent(
                        split=split,
                        video_id=video_id,
                        category=category,
                        annotation_index=annotation_index,
                        start_sec=start_sec,
                        end_sec=end_sec,
                        duration_sec=end_sec - start_sec,
                        annotation=sentence,
                        source_duration_sec=duration,
                        video_path=physical.relative_path,
                        annotation_path=annotation_path,
                    )
                )

    return flattened


# ---------------------------------------------------------------------------
# Read-only dataset inspection
# ---------------------------------------------------------------------------


def _count_nonempty_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _has_final_newline(path: Path) -> bool:
    with path.open("rb") as handle:
        handle.seek(0, 2)
        size = handle.tell()
        if size == 0:
            return False
        handle.seek(-1, 2)
        return handle.read(1) == b"\n"


def inspect_dataset(
    dataset_root: str | Path | None = None,
) -> DatasetInspection:
    """Perform the complete read-only Phase-3 UCA audit."""

    root = validate_source_layout(dataset_root)
    physical_files = list(iter_physical_videos(root))
    physical_index = index_physical_videos(root)
    documents = load_annotation_documents(root)

    duplicate_stems = {
        stem: [item.relative_path for item in candidates]
        for stem, candidates in physical_index.items()
        if len(candidates) > 1
    }

    physical_anomalous = [
        item for item in physical_files if not item.is_normal
    ]
    physical_normal = [
        item for item in physical_files if item.is_normal
    ]

    split_video_counts: Counter[str] = Counter()
    split_event_counts: Counter[str] = Counter()
    split_anomalous_video_counts: Counter[str] = Counter()
    split_anomalous_event_counts: Counter[str] = Counter()
    split_normal_video_counts: Counter[str] = Counter()
    split_normal_event_counts: Counter[str] = Counter()

    all_annotation_splits: defaultdict[str, list[str]] = defaultdict(list)
    all_annotated_ids: set[str] = set()

    json_missing_mp4: list[str] = []
    timestamp_sentence_mismatches: list[str] = []
    invalid_timestamp_records: list[str] = []
    duration_violations: list[str] = []
    empty_annotation_records: list[str] = []

    anomalous_annotated_ids: set[str] = set()
    normal_annotated_ids: set[str] = set()

    anomalous_events = 0
    normal_events = 0
    total_events = 0

    txt_json_event_parity: dict[str, bool] = {}
    txt_final_newline: dict[str, bool] = {}

    for split in SPLIT_FILES:
        json_name, txt_name = SPLIT_FILES[split]
        data = documents[split]

        split_video_counts[split] = len(data)

        json_event_count = 0

        for video_id, record in data.items():
            all_annotation_splits[video_id].append(split)
            all_annotated_ids.add(video_id)

            timestamps = record.get("timestamps", [])
            sentences = record.get("sentences", [])
            duration = record.get("duration")

            if not isinstance(timestamps, list):
                timestamps = []
                invalid_timestamp_records.append(
                    f"{split}/{video_id}: timestamps is not a list"
                )

            if not isinstance(sentences, list):
                sentences = []
                empty_annotation_records.append(
                    f"{split}/{video_id}: sentences is not a list"
                )

            json_event_count += len(timestamps)
            total_events += len(timestamps)

            if len(timestamps) != len(sentences):
                timestamp_sentence_mismatches.append(
                    f"{split}/{video_id}: "
                    f"{len(timestamps)} timestamps vs "
                    f"{len(sentences)} sentences"
                )

            candidates = physical_index.get(video_id, ())
            if not candidates:
                json_missing_mp4.append(f"{split}/{video_id}")
                is_normal: bool | None = None
            else:
                try:
                    _category, is_normal = _classify_candidates(
                        video_id,
                        candidates,
                    )
                except DatasetError as exc:
                    invalid_timestamp_records.append(str(exc))
                    is_normal = None

            if is_normal is True:
                normal_annotated_ids.add(video_id)
                normal_events += len(timestamps)
                split_normal_video_counts[split] += 1
                split_normal_event_counts[split] += len(timestamps)
            elif is_normal is False:
                anomalous_annotated_ids.add(video_id)
                anomalous_events += len(timestamps)
                split_anomalous_video_counts[split] += 1
                split_anomalous_event_counts[split] += len(timestamps)

            for index, timestamp in enumerate(timestamps):
                if (
                    not isinstance(timestamp, list)
                    or len(timestamp) != 2
                    or not all(
                        isinstance(value, (int, float))
                        for value in timestamp
                    )
                ):
                    invalid_timestamp_records.append(
                        f"{split}/{video_id}[{index}]: {timestamp!r}"
                    )
                    continue

                start_sec = float(timestamp[0])
                end_sec = float(timestamp[1])

                if start_sec < 0.0 or end_sec <= start_sec:
                    invalid_timestamp_records.append(
                        f"{split}/{video_id}[{index}]: "
                        f"[{start_sec}, {end_sec}]"
                    )

                if (
                    isinstance(duration, (int, float))
                    and end_sec > float(duration) + 1e-6
                ):
                    duration_violations.append(
                        f"{split}/{video_id}[{index}]: "
                        f"end={end_sec}, duration={duration}"
                    )

            for index, sentence in enumerate(sentences):
                if not isinstance(sentence, str) or not sentence.strip():
                    empty_annotation_records.append(
                        f"{split}/{video_id}[{index}]"
                    )

        split_event_counts[split] = json_event_count

        txt_path = root / txt_name
        txt_json_event_parity[split] = (
            _count_nonempty_lines(txt_path) == json_event_count
        )
        txt_final_newline[split] = _has_final_newline(txt_path)

    split_overlaps: dict[str, list[str]] = {}
    split_names = list(SPLIT_FILES)

    for left_index, left in enumerate(split_names):
        left_ids = set(documents[left])
        for right in split_names[left_index + 1 :]:
            overlap = sorted(left_ids & set(documents[right]))
            split_overlaps[f"{left}_vs_{right}"] = overlap

    anomalous_without_uca = sorted(
        item.relative_path
        for item in physical_anomalous
        if item.video_id not in all_annotated_ids
    )

    return DatasetInspection(
        dataset_root=str(root),
        video_root=str(root.joinpath(*VIDEO_ROOT_PARTS)),
        physical_video_files=len(physical_files),
        physical_unique_stems=len(physical_index),
        physical_anomalous_files=len(physical_anomalous),
        physical_normal_files=len(physical_normal),
        duplicate_stem_count=len(duplicate_stems),
        duplicate_stems=duplicate_stems,
        uca_video_entries=sum(split_video_counts.values()),
        uca_event_annotations=total_events,
        annotated_anomalous_videos=len(anomalous_annotated_ids),
        anomalous_uca_events=anomalous_events,
        annotated_normal_video_ids=len(normal_annotated_ids),
        normal_uca_events=normal_events,
        split_video_counts=dict(split_video_counts),
        split_event_counts=dict(split_event_counts),
        split_anomalous_video_counts=dict(split_anomalous_video_counts),
        split_anomalous_event_counts=dict(split_anomalous_event_counts),
        split_normal_video_counts=dict(split_normal_video_counts),
        split_normal_event_counts=dict(split_normal_event_counts),
        split_overlaps=split_overlaps,
        json_video_ids_without_mp4=sorted(json_missing_mp4),
        anomalous_physical_videos_without_uca=anomalous_without_uca,
        timestamp_sentence_mismatches=timestamp_sentence_mismatches,
        invalid_timestamp_records=invalid_timestamp_records,
        duration_violations=duration_violations,
        empty_annotation_records=empty_annotation_records,
        txt_json_event_parity=txt_json_event_parity,
        txt_final_newline=txt_final_newline,
    )


def print_inspection_summary(report: DatasetInspection) -> None:
    """Print a compact human-readable Phase-3 audit summary."""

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
    print(
        "Annotated anomalous videos      : "
        f"{report.annotated_anomalous_videos:,}"
    )
    print(f"Anomalous UCA events            : {report.anomalous_uca_events:,}")
    print(
        "Annotated normal video IDs      : "
        f"{report.annotated_normal_video_ids:,}"
    )
    print(f"Normal UCA events               : {report.normal_uca_events:,}")
    print()

    print("Split summary:")
    for split in SPLIT_FILES:
        print(
            f"  {split:10s} "
            f"videos={report.split_video_counts.get(split, 0):5,d} "
            f"events={report.split_event_counts.get(split, 0):6,d} "
            "anomalous_videos="
            f"{report.split_anomalous_video_counts.get(split, 0):5,d} "
            "anomalous_events="
            f"{report.split_anomalous_event_counts.get(split, 0):6,d}"
        )

    print()
    print(
        "Annotated IDs without MP4       : "
        f"{len(report.json_video_ids_without_mp4):,}"
    )
    print(
        "Anomalous MP4s without UCA       : "
        f"{len(report.anomalous_physical_videos_without_uca):,}"
    )
    print(
        "Timestamp/sentence mismatches    : "
        f"{len(report.timestamp_sentence_mismatches):,}"
    )
    print(
        "Invalid timestamp records        : "
        f"{len(report.invalid_timestamp_records):,}"
    )
    print(
        "Duration violations              : "
        f"{len(report.duration_violations):,}"
    )
    print(
        "Empty annotations                : "
        f"{len(report.empty_annotation_records):,}"
    )
    print(
        "TXT/JSON event parity            : "
        f"{all(report.txt_json_event_parity.values())}"
    )
    print(f"Integrity OK                     : {report.integrity_ok}")


# ---------------------------------------------------------------------------
# Phase-4 boundary
# ---------------------------------------------------------------------------


def build_sources(*_args: Any, **_kwargs: Any) -> None:
    """Phase-4 entry point reserved by the system contract.

    Phase 3 deliberately does not create or mutate ``sources.csv``.  Phase 4
    completes source-video probing, stable TCE source IDs, eligibility/
    exclusion records, deterministic persistence, and schema validation.
    """

    raise NotImplementedError(
        "build_sources() is implemented in TCE Phase 4. "
        "Phase 3 is read-only dataset inspection/annotation loading."
    )


# ---------------------------------------------------------------------------
# Internal diagnostic entry point
# ---------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only Phase-3 inspection of the repository-local "
            "UCA/UCF-Crime dataset."
        )
    )
    parser.add_argument(
        "--dataset-root",
        default=None,
        help=(
            "UCA root. Defaults to <repo>/data/dataset/uca."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the complete inspection report as JSON.",
    )
    parser.add_argument(
        "--check-load",
        action="store_true",
        help=(
            "Also strictly load/flatten the anomalous-only UCA events and "
            "print the resulting count."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    report = inspect_dataset(args.dataset_root)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print_inspection_summary(report)

    if args.check_load:
        events = load_annotations(
            args.dataset_root,
            anomalous_only=True,
            strict=True,
        )
        print()
        print(
            "Strict anomalous-only flattened events : "
            f"{len(events):,}"
        )

    return 0 if report.integrity_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
