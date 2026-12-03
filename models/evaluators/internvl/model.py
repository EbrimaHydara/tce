"""InternVL3.5-8B evaluator for canonical TCE frame sequences."""
from __future__ import annotations

from time import perf_counter
from typing import Any, Mapping, Sequence
import numpy as np
from PIL import Image

from data.processes.dataset import DatasetError
from models.evaluators.base import VLMEvaluator, ordered_frame_sequence, peak_vram_mb, reset_peak_vram

IMAGENET_MEAN=np.asarray([0.485,0.456,0.406],dtype=np.float32).reshape(3,1,1)
IMAGENET_STD=np.asarray([0.229,0.224,0.225],dtype=np.float32).reshape(3,1,1)

class InternVLEvaluator(VLMEvaluator):
    evaluator_name="internvl"

    def load(self) -> None:
        if self.loaded:
            return
        if self.quantization.lower() != "bnb_8bit":
            raise DatasetError("InternVL3.5-8B expects BitsAndBytes 8-bit quantization")
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
        except ImportError as exc:
            raise DatasetError("InternVL3.5 requires transformers 4.57.4 and bitsandbytes") from exc
        if not torch.cuda.is_available():
            raise DatasetError("InternVL3.5 evaluator requires CUDA")
        checkpoint=self.require_checkpoint()
        try:
            self.tokenizer=AutoTokenizer.from_pretrained(checkpoint,trust_remote_code=True,use_fast=False,local_files_only=True)
            self.model=AutoModel.from_pretrained(
                checkpoint, trust_remote_code=True, local_files_only=True,
                dtype=torch.bfloat16, low_cpu_mem_usage=True,
                use_flash_attn=bool(self.model_config.get("use_flash_attn",True)),
                quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map={"":0},
            ).eval()
        except Exception as exc:
            self.model=None; self.tokenizer=None
            raise DatasetError(f"Failed to load InternVL3.5-8B checkpoint: {exc}") from exc

    def _frame_tensor(self, frame: Any):
        import torch
        arr=np.asarray(frame)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise DatasetError(f"InternVL3.5 received invalid frame shape: {arr.shape}")
        size=int(self.model_config.get("frame_size",448))
        image=Image.fromarray(arr.astype(np.uint8,copy=False)).convert("RGB").resize((size,size),Image.Resampling.BICUBIC)
        values=np.asarray(image,dtype=np.float32).transpose(2,0,1)/255.0
        values=(values-IMAGENET_MEAN)/IMAGENET_STD
        return torch.from_numpy(values)

    def evaluate(self, frames: Mapping[str, Sequence[Any]], prompt: str) -> dict[str, Any]:
        self._ensure_loaded(); import torch
        ordered=ordered_frame_sequence(frames)
        if len(ordered) not in {16,32}:
            raise DatasetError(f"InternVL3.5 expected 16 or 32 canonical frames, got {len(ordered)}")
        total_start=perf_counter(); reset_peak_vram(); pre_start=perf_counter()
        pixel_values=torch.stack([self._frame_tensor(f) for f in ordered]).to(device="cuda",dtype=torch.bfloat16)
        num_patches_list=[1]*len(ordered)
        question=''.join(f'Frame{i+1}: <image>\n' for i in range(len(ordered))) + prompt
        pre_time=perf_counter()-pre_start
        kwargs=self.generation_kwargs(); kwargs["do_sample"]=False
        def _generate():
            with torch.inference_mode():
                return self.model.chat(
                    self.tokenizer,pixel_values,question,kwargs,
                    num_patches_list=num_patches_list,history=None,return_history=False,
                )
        response,infer_time=self.timed(_generate)
        if isinstance(response,tuple): response=response[0]
        return self.finalize_result(
            raw_response=str(response).strip(), preprocess_time_sec=pre_time,
            inference_time_sec=infer_time, total_time_sec=perf_counter()-total_start,
            peak_vram=peak_vram_mb(),
        )

__all__=["InternVLEvaluator"]
