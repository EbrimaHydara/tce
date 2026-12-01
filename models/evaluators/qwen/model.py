"""Qwen2.5-VL AWQ evaluator for canonical TCE frame sequences."""

from __future__ import annotations

from time import perf_counter
from typing import Any, Mapping, Sequence

from data.processes.dataset import DatasetError
from models.evaluators.base import (
    VLMEvaluator,
    ordered_frame_sequence,
    peak_vram_mb,
    reset_peak_vram,
)


class QwenEvaluator(VLMEvaluator):
    evaluator_name = "qwen"

    def load(self) -> None:
        checkpoint = self.require_checkpoint()
        if self.quantization.lower() != "awq":
            raise DatasetError("Qwen evaluator requires the frozen AWQ checkpoint")
        try:
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise DatasetError(
                "Qwen evaluator requires transformers with Qwen2.5-VL support and an AWQ backend"
            ) from exc
        if not torch.cuda.is_available():
            raise DatasetError("Qwen evaluator requires CUDA for the TCE benchmark")

        min_pixels = int(self.model_config.get("min_pixels", 128 * 28 * 28))
        max_pixels = int(self.model_config.get("max_pixels", 256 * 28 * 28))
        raw_attn = self.model_config.get("attn_implementation", None)
        attn_implementation = None
        if raw_attn is not None and str(raw_attn).strip().lower() not in {"", "none", "null"}:
            attn_implementation = str(raw_attn).strip()
        if min_pixels <= 0 or max_pixels < min_pixels:
            raise DatasetError(
                f"Invalid Qwen pixel bounds: min_pixels={min_pixels}, max_pixels={max_pixels}"
            )

        if attn_implementation == "flash_attention_2":
            try:
                import flash_attn
            except ImportError as exc:
                raise DatasetError(
                    "Qwen FlashAttention2 is enabled but flash-attn is not installed"
                ) from exc
            expected_flash_attn = str(
                self.model_config.get("flash_attn_version", "2.7.4.post1")
            ).strip()
            installed_flash_attn = str(getattr(flash_attn, "__version__", "unknown"))
            if expected_flash_attn and installed_flash_attn != expected_flash_attn:
                raise DatasetError(
                    "Qwen evaluator requires flash-attn "
                    f"{expected_flash_attn} with the frozen torch 2.5.1+cu121 runtime; "
                    f"found {installed_flash_attn}. flash-attn 2.8.3 uses "
                    "torch.library.wrap_triton, which is unavailable in torch 2.5.1."
                )

        try:
            self.processor = AutoProcessor.from_pretrained(
                str(checkpoint),
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                use_fast=False,
                local_files_only=True,
            )
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                str(checkpoint),
                device_map="auto",
                torch_dtype=torch.float16,
                attn_implementation=attn_implementation,
                low_cpu_mem_usage=True,
                local_files_only=True,
            ).eval()
            # The checkpoint's generation_config contains sampling-only values.
            # Clear them for deterministic greedy generation to avoid misleading
            # warnings and make the actual inference policy explicit.
            if getattr(self.model, "generation_config", None) is not None:
                self.model.generation_config.do_sample = False
                self.model.generation_config.temperature = None
                self.model.generation_config.top_p = None
                self.model.generation_config.top_k = None
        except Exception as exc:
            raise DatasetError(
                "Failed to load Qwen2.5-VL AWQ. In transformers 4.49.x the AWQ checkpoint "
                "requires a compatible AWQ runtime (for example AutoAWQ)."
            ) from exc

    def _input_device(self):
        try:
            return self.model.device
        except Exception:
            for parameter in self.model.parameters():
                if getattr(parameter, "device", None) is not None and parameter.device.type != "meta":
                    return parameter.device
        raise DatasetError("Unable to determine Qwen input device")

    def evaluate(self, frames: Mapping[str, Sequence[Any]], prompt: str) -> dict[str, Any]:
        self._ensure_loaded()
        try:
            import numpy as np
            import torch
        except ImportError as exc:
            raise DatasetError("Qwen evaluation requires NumPy and PyTorch") from exc

        ordered = ordered_frame_sequence(frames)
        if not ordered:
            raise DatasetError("Qwen received an empty canonical frame sequence")
        video = np.stack(ordered, axis=0)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "video"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        reset_peak_vram()
        total_start = perf_counter()
        preprocess_start = perf_counter()
        rendered = self.processor.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.processor(
            text=[rendered],
            videos=video,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self._input_device())
        torch.cuda.synchronize()
        preprocess_time = perf_counter() - preprocess_start

        generation = self.generation_kwargs()
        inference_start = perf_counter()
        with torch.inference_mode():
            generated = self.model.generate(**inputs, **generation)
        torch.cuda.synchronize()
        inference_time = perf_counter() - inference_start

        input_length = int(inputs["input_ids"].shape[-1])
        continuation = generated[:, input_length:]
        raw = self.processor.batch_decode(
            continuation,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()
        total_time = perf_counter() - total_start
        return self.finalize_result(
            raw_response=raw,
            preprocess_time_sec=preprocess_time,
            inference_time_sec=inference_time,
            total_time_sec=total_time,
            peak_vram=peak_vram_mb(),
        )


__all__ = ["QwenEvaluator"]
