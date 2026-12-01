"""Native LLaVA-NeXT-Video evaluator for canonical TCE frame sequences."""

from __future__ import annotations

import copy
from time import perf_counter
from typing import Any, Mapping, Sequence

from data.processes.dataset import DatasetError
from models.evaluators.base import (
    VLMEvaluator,
    ordered_frame_sequence,
    peak_vram_mb,
    reset_peak_vram,
)


class LlavaEvaluator(VLMEvaluator):
    evaluator_name = "llava"

    def load(self) -> None:
        checkpoint = self.require_checkpoint()
        if self.quantization.lower() != "bnb_4bit":
            raise DatasetError("LLaVA-NeXT-Video TCE configuration requires bnb_4bit")
        try:
            import torch
            from transformers import BitsAndBytesConfig
            from llava.model.builder import load_pretrained_model
        except ImportError as exc:
            raise DatasetError(
                "The selected lmms-lab/LLaVA-NeXT-Video-7B-32K checkpoint uses the native "
                "LLaVA-NeXT backend. Install the official LLaVA-NeXT package in tce_env."
            ) from exc
        if not torch.cuda.is_available():
            raise DatasetError("LLaVA evaluator requires CUDA for the TCE benchmark")

        # `model_name` is a native loader selector, not the scientific model ID.
        # The 32K checkpoint is Mistral-based, so an explicit mistral selector
        # forces the native builder onto LlavaMistralForCausalLM rather than its
        # fallback Llama/Vicuna path.
        native_model_name = str(self.model_config.get("native_model_name", "llava_mistral"))
        raw_attn = self.model_config.get("attn_implementation", None)
        attn_implementation = None
        if raw_attn is not None and str(raw_attn).strip().lower() not in {"", "none", "null"}:
            attn_implementation = str(raw_attn).strip()

        # The pinned native LLaVA-NeXT builder sets both a legacy 4-bit
        # flag and a quantization_config when its load_4bit path is used.
        # Transformers 4.49 rejects that duplicate specification, so TCE
        # supplies one explicit NF4 BitsAndBytesConfig through **kwargs.
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

        try:
            loaded = load_pretrained_model(
                str(checkpoint),
                None,
                native_model_name,
                load_4bit=False,
                device_map="auto",
                multimodal=True,
                attn_implementation=attn_implementation,
                quantization_config=quantization_config,
            )
        except Exception as exc:
            raise DatasetError(f"Failed to load native LLaVA-NeXT-Video checkpoint: {exc}") from exc

        if len(loaded) == 4:
            self.tokenizer, self.model, self.processor, _context_len = loaded
        else:
            self.tokenizer, self.model, self.processor, _context_len, *_ = loaded
        self.context_len = int(_context_len)
        self.model.eval()
        # Native LLaVA quick-start calls tie_weights() after loading. Keep the
        # same inference initialization path before multimodal generation.
        self.model.tie_weights()

    def _estimated_visual_tokens(self, frame_count: int) -> int:
        """Estimate pooled video tokens from the loaded vision tower/config."""

        if frame_count <= 0:
            return 0
        stride = int(getattr(self.model.config, "mm_spatial_pool_stride", 2) or 2)
        try:
            tower = self.model.get_vision_tower()
            vision_config = getattr(tower, "config", None)
            if vision_config is None and hasattr(tower, "vision_tower"):
                vision_config = getattr(tower.vision_tower, "config", None)
            image_size = int(getattr(vision_config, "image_size", 336))
            patch_size = int(getattr(vision_config, "patch_size", 14))
        except Exception:
            image_size, patch_size = 336, 14
        patch_side = max(1, image_size // patch_size)
        pooled_side = max(1, patch_side // stride)
        return int(frame_count * pooled_side * pooled_side)

    def evaluate(self, frames: Mapping[str, Sequence[Any]], prompt: str) -> dict[str, Any]:
        self._ensure_loaded()
        try:
            import numpy as np
            import torch
            from transformers import MistralForCausalLM
            from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
            from llava.conversation import conv_templates
            from llava.mm_utils import tokenizer_image_token
        except ImportError as exc:
            raise DatasetError("LLaVA-NeXT native inference dependencies are unavailable") from exc

        ordered = ordered_frame_sequence(frames)
        if not ordered:
            raise DatasetError("LLaVA received an empty canonical frame sequence")
        visual_tokens = self._estimated_visual_tokens(len(ordered))
        context_len = int(getattr(self, "context_len", 0) or 0)
        if context_len > 0 and visual_tokens >= context_len:
            raise DatasetError(
                "context window insufficient: "
                f"{len(ordered)} canonical video frames require approximately {visual_tokens} "
                f"pooled visual tokens before prompt text, but checkpoint context_len={context_len}"
            )
        video = np.stack(ordered, axis=0)

        reset_peak_vram()
        total_start = perf_counter()
        preprocess_start = perf_counter()
        # For video, LLaVA-NeXT maintainers recommend using the vision processor
        # directly rather than the any-resolution multi-image process_images path.
        processed = self.processor.preprocess(video, return_tensors="pt")["pixel_values"]
        processed = processed.to(device="cuda", dtype=torch.float16)
        video_tensor = [processed]

        template_name = str(self.model_config.get("conversation_template", "mistral_instruct"))
        if template_name not in conv_templates:
            raise DatasetError(f"Unknown LLaVA conversation template: {template_name}")
        question = DEFAULT_IMAGE_TOKEN + "\n" + prompt
        conv = copy.deepcopy(conv_templates[template_name])
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], None)
        prompt_question = conv.get_prompt()
        input_ids = tokenizer_image_token(
            prompt_question,
            self.tokenizer,
            IMAGE_TOKEN_INDEX,
            return_tensors="pt",
        ).unsqueeze(0).to("cuda")
        torch.cuda.synchronize()
        preprocess_time = perf_counter() - preprocess_start

        generation = self.generation_kwargs()
        inference_start = perf_counter()
        with torch.inference_mode():
            # The pinned native LlavaMistralForCausalLM.generate() accepts
            # **kwargs but does not forward a `modalities` argument into
            # prepare_inputs_labels_for_multimodal(). Calling it with
            # modalities=["video"] therefore silently falls back to the
            # default image path and can index image_sizes=None. Prepare the
            # canonical frame sequence explicitly as one video, then invoke
            # the parent Mistral generator on the prepared embeddings.
            (
                _prepared_input_ids,
                position_ids,
                attention_mask,
                _past_key_values,
                inputs_embeds,
                _labels,
            ) = self.model.prepare_inputs_labels_for_multimodal(
                input_ids,
                None,
                None,
                None,
                None,
                video_tensor,
                modalities=["video"],
                image_sizes=None,
            )
            if inputs_embeds is None:
                raise DatasetError(
                    "LLaVA video preparation returned no multimodal embeddings"
                )

            # The frozen TCE benchmark evaluates one unpadded example at a time.
            # Native LLaVA can return attention_mask=None when the original
            # text batch has no padding mask, even though multimodal embeddings
            # have already been expanded. GenerationMixin then warns that it
            # cannot infer masking reliably from inputs_embeds alone. For this
            # single-example, no-padding case, every prepared embedding position
            # is valid, so use an explicit all-ones 2D attention mask.
            if attention_mask is None:
                attention_mask = torch.ones(
                    inputs_embeds.shape[:2],
                    dtype=torch.long,
                    device=inputs_embeds.device,
                )

            pad_token_id = self.tokenizer.pad_token_id
            if pad_token_id is None:
                pad_token_id = self.tokenizer.eos_token_id
            if pad_token_id is None:
                raise DatasetError(
                    "LLaVA tokenizer defines neither pad_token_id nor eos_token_id"
                )

            generated = MistralForCausalLM.generate(
                self.model,
                position_ids=position_ids,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                do_sample=bool(generation["do_sample"]),
                max_new_tokens=int(generation["max_new_tokens"]),
                pad_token_id=int(pad_token_id),
            )
        torch.cuda.synchronize()
        inference_time = perf_counter() - inference_start
        # With inputs_embeds and no text input_ids passed to GenerationMixin,
        # returned token IDs represent the generated answer sequence.
        raw = self.tokenizer.batch_decode(
            generated,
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


__all__ = ["LlavaEvaluator"]
