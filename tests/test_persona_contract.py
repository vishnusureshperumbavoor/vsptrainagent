"""Contracts of the trainer and the detached remote command."""

from __future__ import annotations

import json

import pytest

from vsptrainagents.jobs import JobLayout, _parse_exit, build_remote_command
from vsptrainagents.trainers.persona import _materialize_chatml, build_arg_parser, build_sequences
from vsptrainagents.trainers.planner import TrainingSpec


def test_only_assistant_tokens_contribute_to_the_loss() -> None:
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok"},
    ]

    encoded = build_sequences(lambda text: [1] * len(text), messages, 10_000)

    assert len(encoded["input_ids"]) == len(encoded["labels"]) == len(encoded["attention_mask"])
    header = len("<|im_start|>user\n")
    user_body = len("hi<|im_end|>\n")
    assistant_header = len("<|im_start|>assistant\n")
    first_trainable = header + user_body + assistant_header
    assert encoded["labels"][:first_trainable] == [-100] * first_trainable
    assert encoded["labels"][first_trainable] != -100


def test_sequences_are_truncated_to_the_limit() -> None:
    messages = [{"role": "assistant", "content": "x" * 100}]

    encoded = build_sequences(lambda text: [1] * len(text), messages, 20)

    assert len(encoded["input_ids"]) == 20
    assert len(encoded["labels"]) == 20


def test_materialize_chatml_converts_csv_and_passes_chatml_through(tmp_path) -> None:
    from vsptrainagents.datasets import load_chatml_rows

    csv_path = tmp_path / "data.csv"
    csv_path.write_text("text,label\nhello there,safe\n", encoding="utf-8")
    materialized, temp_path = _materialize_chatml(str(csv_path))
    try:
        assert temp_path is not None and materialized != str(csv_path)
        rows = load_chatml_rows(materialized)
        assert rows[0]["messages"][1]["content"] == "safe"
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    chatml_path = tmp_path / "chat.jsonl"
    chatml_path.write_text(
        json.dumps(
            {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}
        )
        + "\n",
        encoding="utf-8",
    )
    passthrough, passthrough_temp = _materialize_chatml(str(chatml_path))
    assert passthrough == str(chatml_path)
    assert passthrough_temp is None


def test_tokenizer_config_is_sanitized(tmp_path) -> None:
    from vsptrainagents.trainers.gguf import sanitize_tokenizer_config

    config = tmp_path / "tokenizer_config.json"
    config.write_text(json.dumps({"extra_special_tokens": ["<a>", "<b>"]}), encoding="utf-8")

    sanitize_tokenizer_config(tmp_path)

    assert json.loads(config.read_text(encoding="utf-8"))["extra_special_tokens"] == {}


def test_remote_command_quotes_paths_and_never_inlines_a_token() -> None:
    spec = TrainingSpec(
        name="run",
        dataset="/home/vsp_train/run/dataset.jsonl",
        push_to_hf="vsp-labs/persona",
    )
    layout = JobLayout(job_id="run-abc")

    command = build_remote_command(spec, layout, token_file=layout.token_file)

    assert "hf_secret" not in command
    assert f"cat {layout.token_file}" in command
    assert "-m vsptrainagents.trainers.persona" in command
    assert "--name run" in command
    assert f"echo $? > {layout.exit_file}" in command


def test_public_push_adds_the_public_flag() -> None:
    spec = TrainingSpec(name="run", dataset="/tmp/data.jsonl", push_to_hf="org/name", private=False)
    layout = JobLayout(job_id="run-abc")

    command = build_remote_command(spec, layout)

    assert "--public" in command


def test_exit_codes_are_parsed_defensively() -> None:
    assert _parse_exit("0\n") == 0
    assert _parse_exit("7\n") == 7
    assert _parse_exit("") == 1
    assert _parse_exit("not-a-number") == 1


def test_remote_arg_parser_accepts_the_documented_flags() -> None:
    args = build_arg_parser().parse_args(
        [
            "--dataset",
            "/tmp/data.jsonl",
            "--output-dir",
            "/tmp/out",
            "--push-to-hf",
            "org/name",
            "--public",
        ]
    )

    assert args.push_to_hf == "org/name"
    assert args.private is False
    assert args.quantize == "q4_k_m"


def test_remote_arg_parser_accepts_the_eval_gate_flags() -> None:
    args = build_arg_parser().parse_args(
        [
            "--dataset",
            "/tmp/data.jsonl",
            "--output-dir",
            "/tmp/out",
            "--eval-dataset",
            "/tmp/eval.jsonl",
            "--group-key",
            "patient_id",
            "--allow-eval-regression",
        ]
    )

    assert args.eval_dataset == "/tmp/eval.jsonl"
    assert args.group_key == "patient_id"
    assert args.allow_eval_regression is True


def test_remote_command_includes_the_eval_gate_flags() -> None:
    spec = TrainingSpec(
        name="run",
        dataset="/tmp/data.jsonl",
        eval_dataset="/tmp/eval.jsonl",
        group_key="patient_id",
        require_improvement=False,
    )
    layout = JobLayout(job_id="run-abc")

    command = build_remote_command(spec, layout)

    assert f"--eval-dataset {layout.eval_dataset}" in command
    assert "--group-key patient_id" in command
    assert "--allow-eval-regression" in command


def _gate(tmp_path, tuned: float, *, require: bool):
    """Run the gate against a stubbed loss (no torch on the thin host)."""
    import vsptrainagents.trainers.eval_gate as gate_module
    import vsptrainagents.trainers.persona as persona

    original = gate_module._evaluate_loss
    gate_module._evaluate_loss = lambda _model, _tokenized, _collator: tuned
    try:
        return persona._record_eval_gate(
            object(),
            [{}] * 3,
            collator=None,
            baseline_loss=2.0,
            output_dir=str(tmp_path),
            require_improvement=require,
        )
    finally:
        gate_module._evaluate_loss = original


def test_eval_gate_writes_a_receipt_when_tuning_helps(tmp_path) -> None:
    metrics = _gate(tmp_path, tuned=1.0, require=True)

    assert metrics["baseline_eval_loss"] == 2.0
    assert metrics["tuned_eval_loss"] == 1.0
    assert metrics["eval_loss_improvement"] == 1.0
    receipt = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert receipt == metrics


def test_eval_gate_vetoes_a_regression_but_still_writes_the_receipt(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="eval gate failed"):
        _gate(tmp_path, tuned=3.0, require=True)

    receipt = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert receipt["tuned_eval_loss"] == 3.0
    assert receipt["eval_loss_improvement"] == -1.0


def test_eval_gate_can_allow_a_regression_explicitly(tmp_path) -> None:
    metrics = _gate(tmp_path, tuned=3.0, require=False)

    assert metrics["eval_loss_improvement"] == -1.0
