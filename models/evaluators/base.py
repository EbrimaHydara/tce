"""Common evaluator contract for the TCE multiple-choice video exam."""

from __future__ import annotations

import gc
import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

from data.processes.dataset import DatasetError, load_config, resolve_repo_path

ANSWER_RE = re.compile(r"^\s*[\(\[]?([ABCabc])[\)\]\.,:;]?\s*$")
ANSWER_LABEL_RE = re.compile(
    r"^\s*(?:the\s+)?(?:answer|option|choice)\s*(?:is\s*)?[:=\-]?\s*"
    r"[\(\[]?([ABCabc])[\)\]\.,:;]?\s*(?:$|\n|\r)",
    re.IGNORECASE,
)
ANSWER_PREFIX_RE = re.compile(
    r"^\s*[\(\[]?([ABCabc])[\)\]]?[\.:;\-]\s+\S",
    re.IGNORECASE,
)


def normalize_prediction(raw_response: str | None) -> tuple[str, str]:
    """Conservatively normalize an explicit A/B/C choice.

    The raw response is always preserved separately.  We accept a bare answer
    letter, a first-line bare letter, explicit forms such as ``Answer: B``, or
    a leading punctuated choice such as ``C. ...``.  We intentionally do *not*
    search arbitrary prose for an A/B/C character, because that would turn
    semantic repair into part of the benchmark.
    """

    text = str(raw_response or "").strip()
    if not text:
        return "", "empty"

    match = ANSWER_RE.fullmatch(text)
    if match is not None:
        return match.group(1).upper(), "valid"

    first_line = text.splitlines()[0].strip() if text.splitlines() else text
    match = ANSWER_RE.fullmatch(first_line)
    if match is not None:
        return match.group(1).upper(), "valid"

    match = ANSWER_LABEL_RE.match(text)
    if match is not None:
        return match.group(1).upper(), "valid"

    match = ANSWER_PREFIX_RE.match(text)
    if match is not None:
        return match.group(1).upper(), "valid"

    return "", "invalid"


def build_exam_prompt(
    trial: Mapping[str, str],
    *,
    target_duration_sec: float,
    context_before_sec: float,
) -> str:
    """Render the frozen ``tce_exam_v2`` task wording."""

    condition = str(trial.get("condition", "")).strip()
    if condition not in {"TO", "RTC", "ITC"}:
        raise DatasetError(f"Unsupported trial condition for prompt: {condition!r}")
    if str(trial.get("prompt_version", "")) != "tce_exam_v2":
        raise DatasetError(
            f"Unsupported trial prompt version {trial.get('prompt_version')!r}; "
            "Phase 11 implements tce_exam_v2"
        )
    if target_duration_sec <= 0:
        raise DatasetError("target_duration_sec must be positive")
    target_start = 0.0 if condition == "TO" else float(context_before_sec)
    target_end = target_start + float(target_duration_sec)
    return (
        "You are evaluating a target event in surveillance footage.\n\n"
        "Choose the option that most accurately describes the TARGET event.\n"
        "The footage before and after the target, if present, is context only.\n\n"
        f"Target interval: {target_start:.2f}s to {target_end:.2f}s\n\n"
        f"A. {trial['option_a']}\n"
        f"B. {trial['option_b']}\n"
        f"C. {trial['option_c']}\n\n"
        "Respond with only A, B, or C."
    )


def ordered_frame_sequence(frames: Mapping[str, Sequence[Any]]) -> list[Any]:
    """Return canonical frames in temporal before → target → after order."""

    return [
        *list(frames.get("before", [])),
        *list(frames.get("target", [])),
        *list(frames.get("after", [])),
    ]


def cuda_sync() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        return


def reset_peak_vram() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        return


def peak_vram_mb() -> float | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    except Exception:
        return None


class VLMEvaluator(ABC):
    """Shared lifecycle and provenance contract for evaluator adapters."""

    evaluator_name = "base"

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        config_path: str | Path = "configs/tce.yaml",
    ) -> None:
        self.config = dict(config or load_config(config_path))
        self.config_path = str(config_path)
        models = self.config.get("models", {})
        evaluators = models.get("evaluators", {}) if isinstance(models, Mapping) else {}
        model_cfg = evaluators.get(self.evaluator_name, {}) if isinstance(evaluators, Mapping) else {}
        if not isinstance(model_cfg, Mapping):
            raise DatasetError(f"Missing models.evaluators.{self.evaluator_name} configuration")
        self.model_config = dict(model_cfg)
        self.model_id = str(self.model_config.get("model_id", "")).strip()
        self.checkpoint_path = resolve_repo_path(
            str(self.model_config.get("checkpoint_path", f"models/evaluators/{self.evaluator_name}/checkpoint"))
        )
        self.quantization = str(self.model_config.get("quantization", "none")).strip()
        self._checkpoint_metadata = self._read_checkpoint_metadata()
        self.model_revision = str(self._checkpoint_metadata.get("revision") or "").strip()
        self.model: Any = None
        self.processor: Any = None
        self.tokenizer: Any = None

    def _read_checkpoint_metadata(self) -> dict[str, Any]:
        metadata_path = self.checkpoint_path.parent / "checkpoint.json"
        if not metadata_path.is_file():
            raise DatasetError(f"Missing evaluator checkpoint metadata: {metadata_path}")
        try:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DatasetError(f"Invalid evaluator checkpoint metadata: {metadata_path}") from exc
        if not isinstance(payload, dict):
            raise DatasetError(f"Checkpoint metadata must be a JSON object: {metadata_path}")
        if str(payload.get("model_id", "")) != self.model_id:
            raise DatasetError(
                f"Checkpoint model_id {payload.get('model_id')!r} does not match config {self.model_id!r}"
            )
        return payload

    @property
    def checkpoint_metadata(self) -> Mapping[str, Any]:
        return self._checkpoint_metadata

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def require_checkpoint(self) -> Path:
        """Require a local, revision-pinned evaluator checkpoint."""

        if not bool(self._checkpoint_metadata.get("downloaded", False)):
            raise DatasetError(
                f"{self.evaluator_name} checkpoint metadata has downloaded=false. "
                "Download and pin the checkpoint before real inference."
            )
        if not self.model_revision:
            raise DatasetError(
                f"{self.evaluator_name} checkpoint revision is not recorded in checkpoint.json"
            )
        if not self.checkpoint_path.is_dir():
            raise DatasetError(f"Evaluator checkpoint directory does not exist: {self.checkpoint_path}")
        files = [
            path
            for path in self.checkpoint_path.rglob("*")
            if path.is_file() and path.name != ".gitkeep"
        ]
        if not files:
            raise DatasetError(f"Evaluator checkpoint is empty: {self.checkpoint_path}")
        return self.checkpoint_path

    def inference_config(self) -> dict[str, Any]:
        cfg = self.config.get("inference", {})
        return dict(cfg) if isinstance(cfg, Mapping) else {}

    def generation_kwargs(self) -> dict[str, Any]:
        cfg = self.inference_config()
        return {
            "do_sample": bool(cfg.get("do_sample", False)),
            "max_new_tokens": int(cfg.get("max_new_tokens", 8)),
        }

    def finalize_result(
        self,
        *,
        raw_response: str,
        preprocess_time_sec: float,
        inference_time_sec: float,
        total_time_sec: float,
        peak_vram: float | None,
    ) -> dict[str, Any]:
        prediction, parse_status = normalize_prediction(raw_response)
        return {
            "prediction": prediction,
            "raw_response": str(raw_response),
            "parse_status": parse_status,
            "preprocess_time_sec": float(preprocess_time_sec),
            "inference_time_sec": float(inference_time_sec),
            "total_time_sec": float(total_time_sec),
            "peak_vram_mb": peak_vram,
        }

    @abstractmethod
    def load(self) -> None:
        """Load the local checkpoint and model-specific processor."""

    @abstractmethod
    def evaluate(self, frames: Mapping[str, Sequence[Any]], prompt: str) -> dict[str, Any]:
        """Evaluate one independent TCE trial."""

    def unload(self) -> None:
        self.model = None
        self.processor = None
        self.tokenizer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    def _ensure_loaded(self) -> None:
        if not self.loaded:
            raise DatasetError(f"Evaluator {self.evaluator_name} is not loaded")

    @staticmethod
    def timed(callable_obj):
        cuda_sync()
        start = perf_counter()
        value = callable_obj()
        cuda_sync()
        return value, perf_counter() - start


__all__ = [
    "VLMEvaluator",
    "build_exam_prompt",
    "normalize_prediction",
    "ordered_frame_sequence",
    "cuda_sync",
    "reset_peak_vram",
    "peak_vram_mb",
]
