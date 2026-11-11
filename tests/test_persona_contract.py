"""Contracts of the trainer and the detached remote command."""

from __future__ import annotations

import json

from vsptrainagents.jobs import JobLayout, _parse_exit, build_remote_command
from vsptrainagents.trainers.persona import build_arg_parser, build_sequences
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
