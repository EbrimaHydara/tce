"""Qwen3-VL-4B-Instruct evaluator for canonical TCE frame sequences."""
from __future__ import annotations

from time import perf_counter
from typing import Any, Mapping, Sequence
import numpy as np
from PIL import Image

from data.processes.dataset import DatasetError
from models.evaluators.base import VLMEvaluator, ordered_frame_sequence, peak_vram_mb, reset_peak_vram


class QwenEvaluator(VLMEvaluator):
    evaluator_name = "qwen"

    def load(self) -> None:
        if self.loaded:
            return
        if self.quantization.lower() != "none":
            raise DatasetError("Qwen3-VL-4B-Instruct expects BF16 inference without weight quantization")
        try:
            import torch
            from qwen_vl_utils import process_vision_info
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        except ImportError as exc:
            raise DatasetError("Qwen3-VL requires transformers 4.57.4 and qwen-vl-utils 0.0.14") from exc
        if not torch.cuda.is_available():
            raise DatasetError("Qwen3-VL evaluator requires CUDA")
        checkpoint = self.require_checkpoint()
        try:
            self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                checkpoint,
                local_files_only=True,
                dtype=torch.bfloat16,
                device_map={"": 0},
                attn_implementation=str(self.model_config.get("attn_implementation", "flash_attention_2")),
            ).eval()
        except Exception as exc:
            self.model = None; self.processor = None
            raise DatasetError(f"Failed to load Qwen3-VL-4B-Instruct checkpoint: {exc}") from exc
        self._process_vision_info = process_vision_info

    @staticmethod
    def _pil_frames(frames: Sequence[Any]) -> list[Image.Image]:
        out=[]
        for frame in frames:
            arr=np.asarray(frame)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise DatasetError(f"Qwen3-VL received invalid frame shape: {arr.shape}")
            out.append(Image.fromarray(arr.astype(np.uint8, copy=False)).convert("RGB"))
        return out

    def evaluate(self, frames: Mapping[str, Sequence[Any]], prompt: str) -> dict[str, Any]:
        self._ensure_loaded()
        import torch
        ordered=ordered_frame_sequence(frames)
        if len(ordered) not in {16,32}:
            raise DatasetError(f"Qwen3-VL expected 16 or 32 canonical frames, got {len(ordered)}")
        total_start=perf_counter(); reset_peak_vram(); pre_start=perf_counter()
        pil_frames=self._pil_frames(ordered)
        messages=[{"role":"user","content":[
            {"type":"video","video":pil_frames,
             "min_pixels":int(self.model_config.get("min_pixels",64*32*32)),
             "max_pixels":int(self.model_config.get("max_pixels",128*32*32))},
            {"type":"text","text":prompt},
        ]}]
        text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        image_inputs, video_inputs, video_kwargs = self._process_vision_info(
            messages,
            image_patch_size=int(self.model_config.get("image_patch_size",16)),
            return_video_kwargs=True,
            return_video_metadata=True,
        )
        video_metadata=None
        if video_inputs is not None:
            pairs=list(video_inputs)
            if len(pairs) != 1:
                raise DatasetError(f"Qwen3-VL expected one video input, got {len(pairs)}")
            videos, metadata=zip(*pairs)
            video_inputs=list(videos); video_metadata=list(metadata)
            observed=int(round(float(video_metadata[0].get("total_num_frames",0))))
            if observed != len(ordered):
                raise DatasetError(f"Qwen3-VL changed canonical frame count: expected {len(ordered)}, observed {observed}")
        inputs=self.processor(
            text=[text], images=image_inputs, videos=video_inputs, video_metadata=video_metadata,
            padding=True, return_tensors="pt", do_resize=False, **video_kwargs,
        ).to(self.model.device)
        pre_time=perf_counter()-pre_start
        kwargs=self.generation_kwargs(); kwargs["do_sample"]=False
        def _generate():
            with torch.inference_mode():
                return self.model.generate(**inputs, **kwargs)
        generated, infer_time=self.timed(_generate)
        trimmed=[out[len(inp):] for inp,out in zip(inputs.input_ids,generated)]
        decoded=self.processor.batch_decode(trimmed,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        return self.finalize_result(
            raw_response=decoded[0].strip() if decoded else "",
            preprocess_time_sec=pre_time,
            inference_time_sec=infer_time,
            total_time_sec=perf_counter()-total_start,
            peak_vram=peak_vram_mb(),
        )

__all__=["QwenEvaluator"]
