"""Security helpers: redaction, allow-lists and private files."""

from __future__ import annotations

import os
import stat

import pytest

from vsptrainagents import security


def test_hf_tokens_are_redacted() -> None:
    text = "pushing with hf_abcdefghijklmnopqrstuvwxyz123456"

    assert "hf_" not in security.redact_secrets(text)
    assert "[REDACTED]" in security.redact_secrets(text)


def test_env_assignments_and_bearer_headers_are_redacted() -> None:
    text = "HF_TOKEN=hf_secretvalue\nAuthorization: Bearer abc123"

    redacted = security.redact_secrets(text)

    assert "secretvalue" not in redacted
    assert "abc123" not in redacted


def test_normal_text_is_left_alone() -> None:
    text = "training loss=0.42 epoch=3"

    assert security.redact_secrets(text) == text


@pytest.mark.parametrize("repo_id", ["vsp-labs/persona-qwen", "user/model_1.0"])
def test_valid_repo_ids_pass(repo_id: str) -> None:
    assert security.validate_repo_id(repo_id) == repo_id


@pytest.mark.parametrize("repo_id", ["persona", "org/", "/name", "org//name", "org/../name", ""])
def test_invalid_repo_ids_are_rejected(repo_id: str) -> None:
    with pytest.raises(ValueError):
        security.validate_repo_id(repo_id)


@pytest.mark.parametrize("quant", ["q4_k_m", "Q8_0", "f16"])
def test_supported_quantization_passes(quant: str) -> None:
    assert security.validate_quant_type(quant) == quant.lower()


@pytest.mark.parametrize("quant", ["q9", "", "../evil"])
def test_unsupported_quantization_is_rejected(quant: str) -> None:
    with pytest.raises(ValueError):
        security.validate_quant_type(quant)


def test_gpu_ids_are_canonicalised() -> None:
    assert security.validate_gpu("a100") == "A100"
    assert security.validate_gpu("auto") == "auto"


def test_unknown_gpu_is_rejected() -> None:
    with pytest.raises(ValueError):
        security.validate_gpu("Banana")


def test_dataset_validation_rejects_empty_and_wrong_suffix(tmp_path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    wrong = tmp_path / "data.txt"
    wrong.write_text("x", encoding="utf-8")

    with pytest.raises(ValueError):
        security.validate_dataset_path(empty)
    with pytest.raises(ValueError):
        security.validate_dataset_path(wrong)
    with pytest.raises(FileNotFoundError):
        security.validate_dataset_path(tmp_path / "missing.jsonl")


def test_dataset_validation_accepts_csv_and_json(tmp_path) -> None:
    for name in ("data.csv", "data.tsv", "data.json", "data.ndjson"):
        path = tmp_path / name
        path.write_text("x", encoding="utf-8")
        assert security.validate_dataset_path(path).is_file()


def test_private_file_is_written_with_mode_600(tmp_path) -> None:
    target = security.write_private_file(tmp_path / "token", "hf_secret")

    mode = stat.S_IMODE(os.stat(target).st_mode)
    assert mode == 0o600
    assert target.read_text(encoding="utf-8") == "hf_secret"


def test_require_hf_token_prefers_the_environment(monkeypatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_from_env")

    assert security.require_hf_token() == "hf_from_env"


def test_require_hf_token_rejects_the_template_placeholder(monkeypatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "your_huggingface_token_here")

    with pytest.raises(ValueError):
        security.require_hf_token()
