"""InternVL2.5-2B evaluator for canonical TCE frame sequences."""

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


class InternVLEvaluator(VLMEvaluator):
    evaluator_name = "internvl"

    def load(self) -> None:
        checkpoint = self.require_checkpoint()
        if self.quantization.lower() not in {"none", "bf16", "bfloat16"}:
            raise DatasetError("InternVL2.5-2B TCE configuration expects unquantized BF16 inference")
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise DatasetError("InternVL evaluator requires transformers and PyTorch") from exc
        if not torch.cuda.is_available():
            raise DatasetError("InternVL evaluator requires CUDA for the TCE benchmark")

        use_flash_attn = bool(self.model_config.get("use_flash_attn", True))
        if use_flash_attn:
            try:
                import flash_attn  # noqa: F401
            except ImportError as exc:
                raise DatasetError(
                    "InternVL RTC/ITC uses 32 canonical frames and requires FlashAttention2 "
                    "on the 16 GB TCE GPU. Install flash-attn in tce_env or explicitly "
                    "change the benchmark candidate configuration before Phase 13."
                ) from exc

        self.model = AutoModel.from_pretrained(
            str(checkpoint),
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            use_flash_attn=use_flash_attn,
            trust_remote_code=True,
            local_files_only=True,
        ).eval().cuda()
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(checkpoint),
            trust_remote_code=True,
            use_fast=False,
            local_files_only=True,
        )

    @staticmethod
    def _frame_tensor(frame: Any):
        try:
            import numpy as np
            import torch
            from PIL import Image
        except ImportError as exc:
            raise DatasetError("InternVL preprocessing requires NumPy, Pillow, and PyTorch") from exc

        array = np.asarray(frame)
        if array.ndim != 3 or array.shape[-1] != 3:
            raise DatasetError(f"Expected RGB HxWx3 frame, got shape {array.shape}")
        image = Image.fromarray(array.astype("uint8"), mode="RGB").resize(
            (448, 448), Image.Resampling.BICUBIC
        )
        pixels = np.asarray(image, dtype="float32") / 255.0
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=tensor.dtype).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=tensor.dtype).view(3, 1, 1)
        return (tensor - mean) / std

    def evaluate(self, frames: Mapping[str, Sequence[Any]], prompt: str) -> dict[str, Any]:
        self._ensure_loaded()
        try:
            import torch
        except ImportError as exc:
            raise DatasetError("InternVL evaluation requires PyTorch") from exc

        ordered = ordered_frame_sequence(frames)
        if not ordered:
            raise DatasetError("InternVL received an empty canonical frame sequence")

        reset_peak_vram()
        total_start = perf_counter()
        preprocess_start = perf_counter()
        pixel_values = torch.stack([self._frame_tensor(frame) for frame in ordered])
        pixel_values = pixel_values.to(device="cuda", dtype=torch.bfloat16)
        num_patches_list = [1] * len(ordered)
        video_prefix = "".join(f"Frame{i + 1}: <image>\n" for i in range(len(ordered)))
        question = video_prefix + prompt
        torch.cuda.synchronize()
        preprocess_time = perf_counter() - preprocess_start

        generation = self.generation_kwargs()
        generation_config = {
            "max_new_tokens": int(generation["max_new_tokens"]),
            "do_sample": bool(generation["do_sample"]),
        }
        inference_start = perf_counter()
        with torch.inference_mode():
            response = self.model.chat(
                self.tokenizer,
                pixel_values,
                question,
                generation_config,
                num_patches_list=num_patches_list,
                history=None,
                return_history=False,
            )
        torch.cuda.synchronize()
        inference_time = perf_counter() - inference_start
        if isinstance(response, tuple):
            response = response[0]
        raw = str(response).strip()
        total_time = perf_counter() - total_start
        return self.finalize_result(
            raw_response=raw,
            preprocess_time_sec=preprocess_time,
            inference_time_sec=inference_time,
            total_time_sec=total_time,
            peak_vram=peak_vram_mb(),
        )


__all__ = ["InternVLEvaluator"]
