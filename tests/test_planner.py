"""Planning and validation of a run before any GPU exists."""

from __future__ import annotations

import json

from vsptrainagents.trainers.planner import (
    TrainingSpec,
    choose_gpu,
    estimate_minutes,
    minimum_vram_gb,
    model_params_b,
    plan_training,
    validate_spec,
)


def dataset(tmp_path) -> str:
    path = tmp_path / "train.jsonl"
    path.write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]})
        + "\n",
        encoding="utf-8",
    )
    return str(path)


def test_a_valid_spec_has_no_problems(tmp_path) -> None:
    spec = TrainingSpec(name="run", dataset=dataset(tmp_path))

    assert validate_spec(spec) == []


def test_a_missing_dataset_is_reported(tmp_path) -> None:
    spec = TrainingSpec(name="run", dataset=str(tmp_path / "missing.jsonl"))

    assert any("not found" in problem for problem in validate_spec(spec))


def test_an_unknown_quantization_is_rejected(tmp_path) -> None:
    spec = TrainingSpec(name="run", dataset=dataset(tmp_path), quantize="q9_magic")

    assert any("quantization" in problem for problem in validate_spec(spec))


def test_skipping_quantization_is_valid(tmp_path) -> None:
    spec = TrainingSpec(name="run", dataset=dataset(tmp_path), quantize="")

    assert validate_spec(spec) == []


def test_an_unknown_gpu_is_rejected_for_jarvis(tmp_path) -> None:
    spec = TrainingSpec(name="run", dataset=dataset(tmp_path), backend="jarvis", gpu="Banana")

    assert any("GPU" in problem for problem in validate_spec(spec))


def test_model_size_is_read_from_the_identifier() -> None:
    assert model_params_b("Qwen/Qwen2.5-0.5B-Instruct") == 0.5
    assert model_params_b("meta-llama/Llama-3.1-8B") == 8.0


def test_bigger_models_need_more_vram(tmp_path) -> None:
    small = TrainingSpec(name="run", dataset=dataset(tmp_path), base_model="Qwen/Qwen2.5-0.5B-Instruct")
    large = TrainingSpec(name="run", dataset=dataset(tmp_path), base_model="meta-llama/Llama-3.1-8B")

    assert minimum_vram_gb(small) < minimum_vram_gb(large)


def test_auto_gpu_picks_something_that_fits(tmp_path) -> None:
    spec = TrainingSpec(name="run", dataset=dataset(tmp_path), gpu="auto")

    gpu = choose_gpu(spec)

    assert gpu in {"L4", "A30", "A100", "A100-80GB", "H100"}


def test_an_explicit_gpu_is_honoured(tmp_path) -> None:
    spec = TrainingSpec(name="run", dataset=dataset(tmp_path))

    assert choose_gpu(spec, "A30") == "A30"


def test_plan_has_a_cost_and_reasons(tmp_path) -> None:
    spec = TrainingSpec(name="run", dataset=dataset(tmp_path), dataset_samples=40)

    plan = plan_training(spec, "A30")

    assert plan.gpu == "A30"
    assert plan.cost_inr > 0
    assert plan.minutes > 0
    assert any("params" in reason for reason in plan.reasons)
    assert "INR" in plan.render()


def _chat_file(tmp_path, name: str, prompt: str) -> str:
    path = tmp_path / name
    path.write_text(
        json.dumps({"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": "hello"}]})
        + "\n",
        encoding="utf-8",
    )
    return str(path)


def test_an_eval_dataset_with_group_overlap_is_rejected(tmp_path) -> None:
    train = _chat_file(tmp_path, "train.jsonl", "same prompt")
    leaked = _chat_file(tmp_path, "eval.jsonl", "same prompt")
    held_out = _chat_file(tmp_path, "heldout.jsonl", "a different prompt")

    leaky = TrainingSpec(name="run", dataset=train, eval_dataset=leaked)
    clean = TrainingSpec(name="run", dataset=train, eval_dataset=held_out)

    assert any("overlap" in problem for problem in validate_spec(leaky))
    assert validate_spec(clean) == []


def test_a_missing_eval_dataset_is_rejected(tmp_path) -> None:
    spec = TrainingSpec(name="run", dataset=dataset(tmp_path), eval_dataset=str(tmp_path / "nope.jsonl"))

    assert any("not found" in problem for problem in validate_spec(spec))


def test_a_blank_group_key_is_rejected(tmp_path) -> None:
    spec = TrainingSpec(name="run", dataset=dataset(tmp_path), group_key="   ")

    assert any("group_key" in problem for problem in validate_spec(spec))


def test_csv_and_json_datasets_are_valid_specs(tmp_path) -> None:
    csv_path = tmp_path / "train.csv"
    csv_path.write_text("text,label\nhello,safe\n", encoding="utf-8")
    json_path = tmp_path / "train.json"
    json_path.write_text(json.dumps([{"text": "hello", "label": "safe"}]), encoding="utf-8")

    assert validate_spec(TrainingSpec(name="run", dataset=str(csv_path))) == []
    assert validate_spec(TrainingSpec(name="run", dataset=str(json_path))) == []


def test_csv_train_eval_overlap_is_rejected(tmp_path) -> None:
    def csv_file(name: str, text: str) -> str:
        path = tmp_path / name
        path.write_text(f"text,label\n{text},safe\n", encoding="utf-8")
        return str(path)

    spec = TrainingSpec(
        name="run",
        dataset=csv_file("train.csv", "same comment"),
        eval_dataset=csv_file("eval.csv", "same comment"),
    )

    assert any("overlap" in problem for problem in validate_spec(spec))


def test_estimate_grows_with_epochs(tmp_path) -> None:
    short = TrainingSpec(name="run", dataset=dataset(tmp_path), epochs=1)
    long = TrainingSpec(name="run", dataset=dataset(tmp_path), epochs=10)

    assert estimate_minutes(short) < estimate_minutes(long)
