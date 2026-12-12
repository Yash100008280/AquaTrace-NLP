from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_project_configuration():

    config_path = ROOT / "configs" / "system.yaml"

    assert config_path.exists()

    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    assert config["project"]["name"] == "AquaTrace NLP"

    assert config["retrieval"]["top_k"] > 0


def test_supported_formats():

    config_path = ROOT / "configs" / "system.yaml"

    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    formats = config["ingestion"]["supported_formats"]

    assert len(set(formats)) >= 3

    assert {"pdf", "html", "csv"}.issubset(formats)