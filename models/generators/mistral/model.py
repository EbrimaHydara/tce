"""Relaxed deterministic Mistral distractor generator for TCE.

For each untouched UCA annotation, Mistral drafts two plausible alternative
sentences that remain close to the original event description while changing
one or a few visually observable details.  TCE intentionally does not force
lexical edit operations, token-count equality, exact span replacement, or a
particular error type.  The generator's automatic gate is deliberately small:
outputs must be structured, non-empty, mutually distinct, and different from
the original annotation.

The scientific safeguard is Phase-8 human review.  Humans decide whether the
original remains the best description, whether both distractors are plausible
and grammatical, and whether each contains at least one visually incorrect
or unsupported detail without relying on audio, intent, motive, causality, or
unseen information.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

from data.processes.dataset import DatasetError, repository_root, resolve_repo_path
from models.generators.base import DistractorGenerator


_WS_RE = re.compile(r"\\s+")


class MistralDistractorGenerator(DistractorGenerator):
    """Generate two relaxed controlled alternative descriptions."""

    prompt_version = "mistral_relaxed_distractors_v2"
    max_new_tokens = 256
    max_attempts = 3

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__(config)
        self._model = None
        self._tokenizer = None
        self._metadata = self._load_metadata()

    def _load_metadata(self) -> dict[str, Any]:
        path = (
            repository_root()
            / "models"
            / "generators"
            / "mistral"
            / "checkpoint.json"
        )
        if not path.is_file():
            raise DatasetError(f"Missing Mistral checkpoint metadata: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise DatasetError("Mistral checkpoint.json must contain an object")
        return payload

    @property
    def model_id(self) -> str:
        return str(
            self._metadata.get("model_id")
            or "mistralai/Mistral-7B-Instruct-v0.3"
        )

    @property
    def revision(self) -> str:
        revision = self._metadata.get("revision")
        if revision is None or not str(revision).strip():
            raise DatasetError(
                "Mistral checkpoint revision is not frozen. Populate "
                "models/generators/mistral/checkpoint.json with the exact "
                "revision before generating distractors."
            )
        return str(revision).strip()

    @property
    def local_path(self) -> Path:
        return resolve_repo_path(
            str(
                self._metadata.get("local_path")
                or "models/generators/mistral/checkpoint"
            )
        )

    def _assert_checkpoint_ready(self) -> None:
        if not bool(self._metadata.get("downloaded")):
            raise DatasetError(
                "Mistral checkpoint metadata has downloaded=false. "
                "Download/freeze the checkpoint into "
                "models/generators/mistral/checkpoint and record its exact "
                "revision first."
            )

        _ = self.revision
        path = self.local_path
        substantive = (
            [
                candidate
                for candidate in path.rglob("*")
                if candidate.is_file() and candidate.name != ".gitkeep"
            ]
            if path.is_dir()
            else []
        )
        if not substantive:
            raise DatasetError(
                f"Mistral local checkpoint files are missing from {path}"
            )

    @staticmethod
    def _normalize_for_equality(text: str) -> str:
        return _WS_RE.sub(" ", text.strip()).casefold()

    @staticmethod
    def build_prompt(
        annotation: str,
        *,
        correction: str = "",
    ) -> tuple[str, str]:
        system = (
            "You create natural standalone candidate descriptions for a "
            "surveillance-video multiple-choice benchmark. Each candidate "
            "must read as if it were independently written to describe the "
            "video, never as a comparison with another sentence. Return JSON "
            "only."
        )

        correction_text = ""
        if correction:
            correction_text = (
                "\n\nYour previous answer failed only a basic structural "
                "check:\n"
                f"{correction}\n"
                "Return two distinct standalone descriptions this time."
            )

        user = (
            f"Original human annotation:\n{annotation}\n"
            f"{correction_text}\n\n"
            "Write TWO plausible but incorrect standalone descriptions of the "
            "SAME target event. Keep each one close to the original in overall "
            "scene, action, writing style, length, and level of detail, while "
            "changing one or a few visually observable details. A viewer "
            "should need to inspect the target footage to decide which "
            "description is correct.\n\n"
            "Guidance:\n"
            "- Write each distractor as a normal affirmative description of "
            "what supposedly happens in the footage.\n"
            "- Make each distractor sound independently authored, not edited "
            "from or compared with the original.\n"
            "- Do NOT use comparative or edit-revealing wording such as "
            "'instead of', 'rather than', 'different', 'changed', "
            "'compared with', 'unlike', 'not X but Y', or references to "
            "'the original'.\n"
            "- Do NOT explain, justify, contrast, or call attention to the "
            "incorrect detail. Simply state the alternative description.\n"
            "- Prefer concrete visible actors, objects, actions, attributes, "
            "directions, quantities, locations, or visible consequences.\n"
            "- Avoid vague placeholders such as 'a different model', "
            "'another object', or 'something else'; state a concrete visible "
            "alternative instead.\n"
            "- You may paraphrase naturally; exact wording and one-word edits "
            "are not required.\n"
            "- Keep each sentence grammatical, concise, and plausible.\n"
            "- Do not make either distractor identical to the original or to "
            "the other distractor.\n"
            "- Avoid audio/speech content, private thoughts, motives, intent, "
            "causality, or unseen/off-screen information.\n"
            "- Do not add commentary before or after the descriptions.\n\n"
            "Return exactly this JSON object and no extra keys:\n"
            '{"distractor_1":"...","distractor_2":"..."}'
        )
        return system, user

    @staticmethod
    def parse_structured_output(text: str) -> dict[str, str]:
        candidate = text.strip()
        if candidate.startswith("```"):
            candidate = candidate.strip("`").strip()
            if candidate.lower().startswith("json"):
                candidate = candidate[4:].lstrip()

        start = candidate.find("{")
        end = candidate.rfind("}")
        if start < 0 or end < start:
            raise DatasetError("Mistral output did not contain a JSON object")

        try:
            payload = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError as exc:
            raise DatasetError(
                f"Unable to parse Mistral distractor JSON: {exc}"
            ) from exc

        expected = {"distractor_1", "distractor_2"}
        if set(payload) != expected:
            raise DatasetError(
                "Mistral output keys must be exactly distractor_1 and "
                "distractor_2"
            )

        return {
            key: str(payload[key]).strip()
            for key in ("distractor_1", "distractor_2")
        }

    def _validate_pair(
        self,
        annotation: str,
        pair: Mapping[str, str],
    ) -> dict[str, str]:
        first = str(pair["distractor_1"]).strip()
        second = str(pair["distractor_2"]).strip()

        if not first or not second:
            raise DatasetError("Both distractors must be non-empty")

        original_norm = self._normalize_for_equality(annotation)
        first_norm = self._normalize_for_equality(first)
        second_norm = self._normalize_for_equality(second)

        if first_norm == original_norm:
            raise DatasetError("distractor_1 is identical to the original")
        if second_norm == original_norm:
            raise DatasetError("distractor_2 is identical to the original")
        if first_norm == second_norm:
            raise DatasetError("The two distractors are identical")

        return {
            "distractor_1": first,
            "distractor_2": second,
        }

    def load(self) -> None:
        if self._model is not None:
            return

        self._assert_checkpoint_ready()

        try:
            import torch
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig,
            )
        except ImportError as exc:
            raise DatasetError(
                "Mistral generation requires torch, transformers, "
                "accelerate, and bitsandbytes in tce_env"
            ) from exc

        generator_cfg = (
            self.config
            .get("models", {})
            .get("generators", {})
            .get("mistral", {})
            if isinstance(self.config.get("models", {}), Mapping)
            else {}
        )
        quantization = str(generator_cfg.get("quantization", "bnb_4bit"))
        if quantization != "bnb_4bit":
            raise DatasetError(
                f"Unsupported Mistral quantization: {quantization}"
            )

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

        self._tokenizer = AutoTokenizer.from_pretrained(
            str(self.local_path),
            local_files_only=True,
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            str(self.local_path),
            local_files_only=True,
            device_map="auto",
            torch_dtype=torch.float16,
            quantization_config=quant_config,
        )
        self._model.eval()

    @staticmethod
    def _set_seed(seed: int | None) -> None:
        if seed is None:
            return

        import torch

        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

    def _generate_raw(
        self,
        annotation: str,
        *,
        correction: str,
    ) -> dict[str, str]:
        assert self._model is not None
        assert self._tokenizer is not None

        import torch

        system, user = self.build_prompt(
            annotation,
            correction=correction,
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer(prompt, return_tensors="pt")
        device = next(self._model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        generated = output[0, inputs["input_ids"].shape[1] :]
        raw = self._tokenizer.decode(generated, skip_special_tokens=True)
        return self.parse_structured_output(raw)

    def generate(
        self,
        annotation: str,
        *,
        seed: int | None = None,
    ) -> dict[str, str]:
        annotation = annotation.strip()
        if not annotation:
            raise DatasetError(
                "Cannot generate distractors for an empty annotation"
            )

        if self._model is None or self._tokenizer is None:
            self.load()
        assert self._model is not None
        assert self._tokenizer is not None

        self._set_seed(seed)
        correction = ""
        last_error: DatasetError | None = None

        for _attempt in range(1, self.max_attempts + 1):
            pair = self._generate_raw(
                annotation,
                correction=correction,
            )
            try:
                return self._validate_pair(annotation, pair)
            except DatasetError as exc:
                last_error = exc
                correction = str(exc)

        assert last_error is not None
        raise DatasetError(
            "Mistral failed basic distractor validation after "
            f"{self.max_attempts} attempts: {last_error}"
        )

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None

        try:
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
