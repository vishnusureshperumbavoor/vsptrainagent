"""CLI wiring, argument contracts and the cheap ``--plan`` path."""

from __future__ import annotations

import json

import pytest

from vsptrainagents.cli import build_parser, main


def write_dataset(tmp_path) -> str:
    path = tmp_path / "train.jsonl"
    path.write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]})
        + "\n",
        encoding="utf-8",
    )
    return str(path)


def test_version_exits_zero(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])

    assert excinfo.value.code == 0
    assert "vsptrainagents" in capsys.readouterr().out


def test_no_command_prints_help(capsys) -> None:
    assert main([]) == 0
    assert "usage:" in capsys.readouterr().out


def test_train_plan_does_not_train(tmp_path, capsys) -> None:
    code = main(["train", "--dataset", write_dataset(tmp_path), "--plan"])

    output = capsys.readouterr().out
    assert code == 0
    assert "GPU:" in output
    assert "Estimate:" in output


def test_train_rejects_a_missing_dataset(tmp_path, capsys) -> None:
    code = main(["train", "--dataset", str(tmp_path / "missing.jsonl"), "--plan"])

    assert code == 1
    assert "dataset not found" in capsys.readouterr().out


def test_train_rejects_a_missing_publish_token(tmp_path, monkeypatch, capsys) -> None:
    for name in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
        monkeypatch.delenv(name, raising=False)

    code = main(
        [
            "train",
            "--dataset",
            write_dataset(tmp_path),
            "--push-to-hf",
            "org/name",
        ]
    )

    assert code == 1
    assert "Hugging Face write token" in capsys.readouterr().out


def test_parser_registers_every_command_group() -> None:
    parser = build_parser()

    for command in ("dataset", "train", "gpu", "publish", "doctor"):
        assert command in parser._subparsers._group_actions[0].choices


def test_dataset_split_and_audit_commands(tmp_path, capsys) -> None:
    source = tmp_path / "all.jsonl"
    source.write_text(
        "\n".join(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": f"prompt {i}"},
                        {"role": "assistant", "content": f"answer {i}"},
                    ]
                }
            )
            for i in range(10)
        ),
        encoding="utf-8",
    )

    split_code = main(
        [
            "dataset",
            "split",
            "-i",
            str(source),
            "--train-out",
            str(tmp_path / "train.jsonl"),
            "--test-out",
            str(tmp_path / "test.jsonl"),
        ]
    )
    audit_code = main(["dataset", "audit", "-i", str(tmp_path / "train.jsonl")])

    output = capsys.readouterr().out
    assert split_code == 0
    assert audit_code == 0
    assert '"group_overlap": 0' in output
    assert (tmp_path / "test.jsonl").exists()


def test_dataset_convert_command(tmp_path, capsys) -> None:
    source = tmp_path / "data.csv"
    source.write_text("text,label\nhello there,safe\nbad words,toxic\n", encoding="utf-8")
    output = tmp_path / "out.jsonl"

    code = main(["dataset", "convert", "-i", str(source), "-o", str(output)])

    result = capsys.readouterr().out
    assert code == 0
    assert '"mode": "classification"' in result
    assert output.exists()


def test_train_plan_reports_the_eval_gate(tmp_path, capsys) -> None:
    held_out = tmp_path / "eval.jsonl"
    held_out.write_text(
        json.dumps({"messages": [{"role": "user", "content": "other"}, {"role": "assistant", "content": "reply"}]})
        + "\n",
        encoding="utf-8",
    )

    code = main(
        ["train", "--dataset", write_dataset(tmp_path), "--eval-dataset", str(held_out), "--plan"]
    )

    assert code == 0
    assert "held-out eval" in capsys.readouterr().out


def test_train_plan_rejects_a_leaky_eval_dataset(tmp_path, capsys) -> None:
    code = main(
        ["train", "--dataset", write_dataset(tmp_path), "--eval-dataset", write_dataset(tmp_path), "--plan"]
    )

    output = capsys.readouterr().out
    assert code == 1
    assert "overlap" in output


def test_auto_gpu_is_resolved_before_remote_provisioning(tmp_path, monkeypatch) -> None:
    from vsptrainagents.commands import train as train_cmd

    captured: dict[str, str] = {}

    def fake_remote(spec, _args, _token) -> int:
        captured["gpu"] = spec.gpu
        return 0

    monkeypatch.setattr(train_cmd, "_remote_run", fake_remote)

    code = main(["train", "--dataset", write_dataset(tmp_path), "--backend", "jarvis"])

    assert code == 0
    assert captured["gpu"] != "auto"
    assert captured["gpu"] in {"A30", "L4", "A100", "RTX6000", "H100"}


def test_adopt_parser_accepts_jupyter_credentials() -> None:
    args = build_parser().parse_args(
        [
            "gpu",
            "adopt",
            "203.0.113.10",
            "--jupyter-url",
            "https://jupyter.example/lab",
            "--password",
            "pw",
        ]
    )

    assert args.jupyter_url == "https://jupyter.example/lab"
    assert args.password == "pw"


def test_gpu_parser_accepts_lifecycle_commands() -> None:
    args = build_parser().parse_args(["gpu", "pause", "42"])

    assert args.gpu_command == "pause"
    assert args.id == "42"
