"""Shared evaluator contract for the revised TCE paired MCQ task."""
from __future__ import annotations

import gc
import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

from data.processes.common import PROMPT_ID, TCEError, load_config, resolve_repo_path

_BARE = re.compile(r"^\s*[\(\[]?([ABCabc])[\)\]]?[\.,:;]?\s*$")
_LABEL = re.compile(r"^\s*(?:answer|option|choice)\s*(?:is\s*)?[:=\-]?\s*[\(\[]?([ABCabc])[\)\]]?[\.,:;]?\s*$", re.I)
_LEADING = re.compile(
    r"^\s*(?:(?:answer|option|choice)\s*(?:is\s*)?[:=\-]?\s*)?"
    r"[\(\[]?([ABCabc])[\)\]]?\s*[\.,:;\-—]\s*(\S.*)\s*$",
    re.I | re.S,
)


def parse_choice(raw_response: str | None) -> tuple[str, bool]:
    """Recover only an unambiguous A/B/C response; never semantically repair prose."""
    text = str(raw_response or "").strip()
    if not text:
        return "", False
    for pattern in (_BARE, _LABEL):
        match = pattern.fullmatch(text)
        if match:
            return match.group(1).upper(), True

    # Some instruction-tuned models emit an explicit answer marker and then
    # continue with an explanation despite the prompt requesting only A/B/C.
    # Recover only the leading syntactic marker; never infer a choice from prose.
    match = _LEADING.fullmatch(text)
    if match:
        trailing = match.group(2).strip()
        if _BARE.fullmatch(trailing) or _LABEL.fullmatch(trailing):
            return "", False
        return match.group(1).upper(), True
    return "", False


def build_prompt(trial: Mapping[str, str]) -> str:
    if trial.get("prompt_id") != PROMPT_ID:
        raise TCEError(f"Unsupported prompt_id: {trial.get('prompt_id')!r}")
    start = float(trial["target_start_in_input_sec"]); end = float(trial["target_end_in_input_sec"])
    if end <= start:
        raise TCEError("Target interval in prompt must have positive duration")
    return (
        "You are evaluating a target event in surveillance footage.\n\n"
        "Choose the option that most accurately describes the TARGET event.\n"
        "The footage before and after the target, if present, is context only.\n\n"
        f"Target interval: {start:.2f}s to {end:.2f}s\n\n"
        f"A. {trial['option_a']}\n"
        f"B. {trial['option_b']}\n"
        f"C. {trial['option_c']}\n\n"
        "Respond with only A, B, or C."
    )


def _cuda_sync() -> None:
    try:
        import torch
        if torch.cuda.is_available(): torch.cuda.synchronize()
    except Exception:
        pass


def reset_peak_vram() -> None:
    try:
        import torch
        if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def peak_vram_mb() -> float | None:
    try:
        import torch
        if torch.cuda.is_available(): return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    except Exception:
        pass
    return None


class VLMEvaluator(ABC):
    evaluator_name = "base"

    def __init__(self, config: Mapping[str, Any] | None = None, *, config_path: str | Path = "configs/tce.yaml") -> None:
        self.config = dict(config or load_config(config_path))
        models = self.config.get("models", {})
        evaluators = models.get("evaluators", {}) if isinstance(models, Mapping) else {}
        cfg = evaluators.get(self.evaluator_name, {}) if isinstance(evaluators, Mapping) else {}
        if not isinstance(cfg, Mapping) or not cfg:
            raise TCEError(f"Missing models.evaluators.{self.evaluator_name} configuration")
        self.model_config = dict(cfg)
        self.model_id = str(cfg.get("model_id", ""))
        self.revision = str(cfg.get("revision", ""))
        self.checkpoint_path = resolve_repo_path(cfg.get("checkpoint_path", f"models/evaluators/{self.evaluator_name}/checkpoint"))
        self.model: Any = None
        self.processor: Any = None
        self.tokenizer: Any = None
        self._verify_checkpoint_metadata()

    def _verify_checkpoint_metadata(self) -> None:
        path = self.checkpoint_path.parent / "checkpoint.json"
        if not path.is_file(): raise TCEError(f"Missing checkpoint metadata: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("model_id") != self.model_id or payload.get("revision") != self.revision:
            raise TCEError(f"Checkpoint metadata disagrees with config for {self.evaluator_name}")

    def require_checkpoint(self) -> Path:
        if not self.checkpoint_path.is_dir():
            raise TCEError(f"Missing local checkpoint directory: {self.checkpoint_path}")
        files = [p for p in self.checkpoint_path.rglob("*") if p.is_file() and p.name != ".gitkeep"]
        if not files:
            raise TCEError(
                f"Checkpoint directory is empty for {self.evaluator_name}. "
                "Run `tce models download-evaluators`."
            )
        return self.checkpoint_path

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def generation_kwargs(self) -> dict[str, Any]:
        cfg = self.config.get("inference", {})
        do_sample = bool(cfg.get("do_sample", False)) if isinstance(cfg, Mapping) else False
        if do_sample:
            raise TCEError("TCE requires deterministic generation with do_sample=false")
        return {"do_sample": False, "max_new_tokens": int(cfg.get("max_new_tokens", 8))}

    @staticmethod
    def timed(callable_obj):
        _cuda_sync(); start = perf_counter(); value = callable_obj(); _cuda_sync()
        return value, perf_counter() - start

    def finalize(self, *, raw_response: str, preprocess_time_sec: float, inference_time_sec: float, total_time_sec: float) -> dict[str, Any]:
        parsed, valid = parse_choice(raw_response)
        return {
            "raw_response": str(raw_response), "parsed_choice": parsed, "valid_parse": valid,
            "preprocess_time_sec": float(preprocess_time_sec), "inference_time_sec": float(inference_time_sec),
            "total_time_sec": float(total_time_sec), "peak_vram_mb": peak_vram_mb(),
        }

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def evaluate(self, frames: Sequence[Any], prompt: str, *, sampling_fps: int) -> dict[str, Any]: ...

    def unload(self) -> None:
        self.model = None; self.processor = None; self.tokenizer = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache(); torch.cuda.ipc_collect()
        except Exception:
            pass
