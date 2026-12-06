"""InternVL3.5-8B adapter using one 448x448 normalized patch per canonical frame."""
from __future__ import annotations
import logging
from time import perf_counter
from typing import Any, Sequence
import numpy as np
from PIL import Image
from data.processes.common import TCEError
from models.evaluators.base import VLMEvaluator, reset_peak_vram

_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

_BNB_CAST_NOTICE = (
    "MatMul8bitLt: inputs will be cast from torch.bfloat16 to float16 during quantization"
)


class _SuppressKnownBNBCastNotice(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return record.getMessage() != _BNB_CAST_NOTICE


def _suppress_known_bnb_cast_notice() -> None:
    logger = logging.getLogger("bitsandbytes.autograd._functions")
    if not any(isinstance(item, _SuppressKnownBNBCastNotice) for item in logger.filters):
        logger.addFilter(_SuppressKnownBNBCastNotice())


class InternVL35Evaluator(VLMEvaluator):
    evaluator_name = "internvl35"

    def load(self) -> None:
        if self.loaded: return
        if str(self.model_config.get("quantization", "bnb_8bit")).lower() != "bnb_8bit":
            raise TCEError("InternVL3.5-8B must use BitsAndBytes 8-bit weight loading")
        _suppress_known_bnb_cast_notice()
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
        except ImportError as exc:
            raise TCEError("InternVL3.5 requires transformers==4.57.4 and bitsandbytes==0.50.2") from exc
        if not torch.cuda.is_available(): raise TCEError("InternVL3.5 evaluator requires CUDA")
        checkpoint = self.require_checkpoint()
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                checkpoint, trust_remote_code=True, use_fast=False, local_files_only=True,
            )
            self.model = AutoModel.from_pretrained(
                checkpoint, trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16,
                low_cpu_mem_usage=True, use_flash_attn=True,
                quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map={"": 0},
            ).eval()
        except Exception as exc:
            self.model = None; self.tokenizer = None
            raise TCEError(f"Failed to load InternVL3.5-8B: {exc}") from exc

    def _frame_tensor(self, frame: Any):
        import torch
        arr = np.asarray(frame)
        if arr.ndim != 3 or arr.shape[2] != 3: raise TCEError(f"Invalid RGB frame shape: {arr.shape}")
        size = int(self.model_config.get("frame_size", 448))
        image = Image.fromarray(arr.astype(np.uint8, copy=False)).convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
        values = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        values = (values - _MEAN) / _STD
        return torch.from_numpy(values)

    def evaluate(self, frames: Sequence[Any], prompt: str, *, sampling_fps: int) -> dict[str, Any]:
        if not self.loaded: raise TCEError("InternVL3.5 evaluator is not loaded")
        if not frames: raise TCEError("InternVL3.5 received zero canonical frames")
        import torch
        total_start = perf_counter(); reset_peak_vram(); pre_start = perf_counter()
        pixel_values = torch.stack([self._frame_tensor(frame) for frame in frames]).to(device="cuda", dtype=torch.bfloat16)
        num_patches_list = [1] * len(frames)
        frame_prefix = "".join(f"Frame{i + 1}: <image>\n" for i in range(len(frames)))
        question = frame_prefix + prompt
        preprocess_time = perf_counter() - pre_start
        kwargs = self.generation_kwargs()
        if self.tokenizer.eos_token_id is None:
            raise TCEError("InternVL3.5 tokenizer has no EOS token ID")
        kwargs["pad_token_id"] = int(self.tokenizer.eos_token_id)

        def _generate():
            with torch.inference_mode():
                return self.model.chat(
                    self.tokenizer, pixel_values, question, kwargs,
                    num_patches_list=num_patches_list, history=None, return_history=False,
                )
        response, inference_time = self.timed(_generate)
        if isinstance(response, tuple): response = response[0]
        return self.finalize(
            raw_response=str(response).strip(), preprocess_time_sec=preprocess_time,
            inference_time_sec=inference_time, total_time_sec=perf_counter() - total_start,
        )
