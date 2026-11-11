"""Hub publishing: generated cards, validation and refusal to publish empty dirs."""

from __future__ import annotations

import pytest

from vsptrainagents.hub import publisher
from vsptrainagents.hub.cards import render_model_card
from vsptrainagents.hub.publisher import HubNotConfigured, publish_folder, publish_training_output


class FakeApi:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.created = []
        self.uploaded = []

    def create_repo(self, **kwargs):
        self.created.append(kwargs)

    def upload_folder(self, **kwargs):
        self.uploaded.append(kwargs)


def test_a_card_contains_the_base_model_and_metrics() -> None:
    card = render_model_card(
        "persona",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "train.jsonl",
        {"loss": 0.42, "epochs": 3},
        quantize="q4_k_m",
    )

    assert "Qwen/Qwen2.5-0.5B-Instruct" in card
    assert "q4_k_m" in card
    assert "| loss | 0.4200 |" in card
    assert card.startswith("---")


def test_publish_creates_the_repo_and_uploads(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    artifact = tmp_path / "model"
    artifact.mkdir()
    (artifact / "model.safetensors").write_text("weights", encoding="utf-8")
    api = FakeApi()

    result = publish_training_output(
        artifact,
        "org/persona",
        name="persona",
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        dataset="train.jsonl",
        token="hf_secret",
        api_factory=lambda **kwargs: api,
    )

    assert result["repo_id"] == "org/persona"
    assert result["url"] == "https://huggingface.co/org/persona"
    assert api.created[0]["private"] is True
    assert api.uploaded
    assert (artifact / "README.md").exists()


def test_publishing_without_a_token_is_refused(tmp_path, monkeypatch) -> None:
    for name in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    artifact = tmp_path / "model"
    artifact.mkdir()
    (artifact / "model.bin").write_text("weights", encoding="utf-8")

    with pytest.raises(HubNotConfigured):
        publish_folder(artifact, "org/persona")


def test_an_empty_artifact_directory_is_refused(tmp_path) -> None:
    artifact = tmp_path / "empty"
    artifact.mkdir()

    with pytest.raises(ValueError):
        publish_folder(artifact, "org/persona", token="hf_secret")


def test_a_missing_artifact_directory_is_refused(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        publish_folder(tmp_path / "gone", "org/persona", token="hf_secret")


def test_publisher_never_prints_or_returns_the_token(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    artifact = tmp_path / "model"
    artifact.mkdir()
    (artifact / "model.bin").write_text("weights", encoding="utf-8")
    api = FakeApi()

    result = publish_training_output(
        artifact,
        "org/persona",
        name="persona",
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        dataset="train.jsonl",
        token="hf_supersecret",
        api_factory=lambda **kwargs: api,
    )

    assert "hf_supersecret" not in repr(result)
    assert publisher.HubNotConfigured is HubNotConfigured
