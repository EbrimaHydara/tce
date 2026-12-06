import argparse
import csv
from pathlib import Path

import yaml

from cli.main import build_parser
from data.processes import generate as generate_module
from data.processes.common import derive_seed
from models.generators.mistral.model import MistralDistractorGenerator


def test_cli_surface_is_small_and_explicit():
    parser = build_parser()
    action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    assert set(action.choices) == {"data", "experiments", "designer", "models"}
    assert parser.parse_args(["data", "generate"]).data_command == "generate"
    assert parser.parse_args(["models", "download-generator"]).models_command == "download-generator"
    assert parser.parse_args(["models", "download-evaluators"]).models_command == "download-evaluators"


def test_mistral_prompt_parser_and_original_seed_contract():
    parsed = MistralDistractorGenerator.parse_structured_output(
        '```json\n{"distractor_1":"one","distractor_2":"two"}\n```'
    )
    assert parsed == {"distractor_1": "one", "distractor_2": "two"}
    with open("data/metadata/distractors.csv", newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert str(derive_seed(42, row["target_id"], "distractor")) == row["generation_seed"]
    assert row["generation_prompt_version"] == MistralDistractorGenerator.prompt_version


def test_data_generate_isolated_from_authoritative_metadata(tmp_path, monkeypatch):
    config = {
        "project": {"seed": 42},
        "paths": {"generated_root": str(tmp_path / "generated")},
        "models": {"generators": {"mistral": {
            "model_id": "mistral/test", "revision": "rev", "checkpoint_path": "unused"
        }}},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(generate_module, "load_targets", lambda cfg: [{
        "target_id": "t1", "annotation": "Original event"
    }])

    class FakeGenerator:
        model_id = "mistral/test"
        revision = "rev"
        prompt_version = "mistral_relaxed_distractors_v2"
        def load(self): pass
        def unload(self): pass
        def generate(self, annotation, *, seed=None):
            return {"distractor_1": "Alternative one", "distractor_2": "Alternative two"}

    monkeypatch.setattr(generate_module, "get_generator", lambda *a, **k: FakeGenerator())
    result = generate_module.generate_distractors(config_path=config_path)
    output = Path(result["output"])
    assert output == tmp_path / "generated" / "distractors.csv"
    assert output.is_file()
    assert not (tmp_path / "metadata" / "distractors.csv").exists()
