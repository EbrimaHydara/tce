"""Qwen3-VL-4B-Instruct adapter retaining every canonical TCE frame."""
from __future__ import annotations
from time import perf_counter
from typing import Any, Sequence
import numpy as np
from PIL import Image
from data.processes.common import TCEError
from models.evaluators.base import VLMEvaluator, reset_peak_vram


class Qwen3Evaluator(VLMEvaluator):
    evaluator_name = "qwen3"

    def load(self) -> None:
        if self.loaded: return
        if str(self.model_config.get("quantization", "none")).lower() != "none":
            raise TCEError("Qwen3-VL-4B-Instruct must use unquantized BF16 weights")
        try:
            import torch
            from qwen_vl_utils import process_vision_info
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        except ImportError as exc:
            raise TCEError("Qwen3 requires transformers==4.57.4 and qwen-vl-utils==0.0.14") from exc
        if not torch.cuda.is_available(): raise TCEError("Qwen3 evaluator requires CUDA")
        checkpoint = self.require_checkpoint()
        try:
            self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                checkpoint, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
                attn_implementation=str(self.model_config.get("attn_implementation", "flash_attention_2")),
            ).eval()
        except Exception as exc:
            self.model = None; self.processor = None
            raise TCEError(f"Failed to load Qwen3-VL-4B-Instruct: {exc}") from exc
        self._process_vision_info = process_vision_info

    @staticmethod
    def _pil_frames(frames: Sequence[Any]) -> list[Image.Image]:
        out: list[Image.Image] = []
        for frame in frames:
            arr = np.asarray(frame)
            if arr.ndim != 3 or arr.shape[2] != 3: raise TCEError(f"Invalid RGB frame shape: {arr.shape}")
            out.append(Image.fromarray(arr.astype(np.uint8, copy=False)).convert("RGB"))
        return out

    def evaluate(self, frames: Sequence[Any], prompt: str, *, sampling_fps: int) -> dict[str, Any]:
        if not self.loaded: raise TCEError("Qwen3 evaluator is not loaded")
        if not frames: raise TCEError("Qwen3 received zero canonical frames")
        import torch
        total_start = perf_counter(); reset_peak_vram(); pre_start = perf_counter()
        pil_frames = self._pil_frames(frames)

        # Qwen3-VL uses temporal patches of two frames. Preserve every canonical
        # TCE frame and, only when required, duplicate the final frame as
        # processor-level padding so an odd canonical count becomes even.
        processor_frames = list(pil_frames)
        if len(processor_frames) % 2:
            processor_frames.append(processor_frames[-1].copy())

        messages = [{"role": "user", "content": [
            {"type": "video", "video": processor_frames,
             "sample_fps": float(sampling_fps), "raw_fps": float(sampling_fps),
             "min_pixels": int(self.model_config.get("min_pixels", 65536)),
             "max_pixels": int(self.model_config.get("max_pixels", 131072))},
            {"type": "text", "text": prompt},
        ]}]
        rendered = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs, video_kwargs = self._process_vision_info(
            messages, image_patch_size=int(self.model_config.get("image_patch_size", 16)),
            return_video_kwargs=True, return_video_metadata=True,
        )
        video_metadata = None
        if video_inputs is not None:
            pairs = list(video_inputs)
            if len(pairs) != 1: raise TCEError(f"Expected one Qwen video input, got {len(pairs)}")
            videos, metadata = zip(*pairs); video_inputs = list(videos); video_metadata = list(metadata)

            expected_processor_frames = len(processor_frames)
            observed = int(round(float(video_metadata[0].get("total_num_frames", 0))))
            if observed and observed != expected_processor_frames:
                raise TCEError(
                    "Qwen preprocessing changed frame count beyond required temporal padding: "
                    f"canonical={len(frames)} expected={expected_processor_frames} observed={observed}"
                )

            metadata_fps = float(video_metadata[0].get("fps", 0.0))
            if abs(metadata_fps - float(sampling_fps)) > 1e-9:
                raise TCEError(
                    f"Qwen video metadata FPS changed: expected={sampling_fps} observed={metadata_fps}"
                )

            try:
                tensor_frames = int(video_inputs[0].shape[0])
            except Exception:
                tensor_frames = len(video_inputs[0]) if hasattr(video_inputs[0], "__len__") else 0
            if tensor_frames and tensor_frames != expected_processor_frames:
                raise TCEError(
                    "Qwen vision input changed frame count beyond required temporal padding: "
                    f"canonical={len(frames)} expected={expected_processor_frames} observed={tensor_frames}"
                )
        inputs = self.processor(
            text=[rendered], images=image_inputs, videos=video_inputs, video_metadata=video_metadata,
            padding=True, return_tensors="pt", do_resize=False, **video_kwargs,
        ).to(self.model.device)
        preprocess_time = perf_counter() - pre_start
        kwargs = self.generation_kwargs()
        def _generate():
            with torch.inference_mode(): return self.model.generate(**inputs, **kwargs)
        generated, inference_time = self.timed(_generate)
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated)]
        decoded = self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return self.finalize(
            raw_response=decoded[0].strip() if decoded else "", preprocess_time_sec=preprocess_time,
            inference_time_sec=inference_time, total_time_sec=perf_counter() - total_start,
        )
