"""Dataset PII masking and cleaning."""

from __future__ import annotations

import json

from vsptrainagents.datasets import (
    audit_jsonl,
    audit_samples,
    clean_jsonl,
    clean_samples,
    convert_file,
    find_group_overlap,
    mask_pii,
    split_jsonl,
    split_samples,
)


def test_mask_pii_hides_phones_and_emails() -> None:
    masked = mask_pii("call 9876543210 or mail bob@example.com")

    assert "9876543210" not in masked
    assert "bob@example.com" not in masked
    assert "[PHONE]" in masked
    assert "[EMAIL]" in masked


def test_clean_samples_drops_duplicates_and_code() -> None:
    sample = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello there"}]}
    code = {"messages": [{"role": "user", "content": "code"}, {"role": "assistant", "content": "```python\nprint(1)\n```"}]}
    system = {
        "messages": [
            {"role": "system", "content": "be nice"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello there"},
        ]
    }

    cleaned, report = clean_samples([sample, sample, code, system])

    # The system prompt is stripped, which makes that sample identical too.
    assert len(cleaned) == 1
    assert report["duplicate_exact"] == 2
    assert report["code"] == 1
    assert all(message["role"] != "system" for sample in cleaned for message in sample["messages"])


def test_clean_jsonl_writes_a_report_and_a_file(tmp_path) -> None:
    source = tmp_path / "in.jsonl"
    source.write_text(
        "\n".join(
            json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello there"}]})
            for _ in range(2)
        ),
        encoding="utf-8",
    )
    output = tmp_path / "out.jsonl"

    report = clean_jsonl(source, output, dedupe_by="exact")

    assert report["input_samples"] == 2
    assert report["output_samples"] == 1
    assert output.exists()


def _chat(prompt: str, answer: str, **extra) -> dict:
    sample = {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}
    sample.update(extra)
    return sample


def test_audit_recommends_macro_f1_only_under_imbalance() -> None:
    skewed = [_chat(f"p{i}", "ok", label="safe") for i in range(90)] + [
        _chat(f"q{i}", "ok", label="toxic") for i in range(10)
    ]
    balanced = [_chat(f"p{i}", "ok", label="safe") for i in range(50)] + [
        _chat(f"q{i}", "ok", label="toxic") for i in range(50)
    ]

    assert audit_samples(skewed, label_key="label")["recommended_metric"] == "macro_f1"
    assert audit_samples(balanced, label_key="label")["recommended_metric"] == "accuracy"
    assert audit_samples(balanced)["recommended_metric"] is None


def test_split_keeps_groups_disjoint_and_is_deterministic() -> None:
    rows = [_chat(f"patient-{i // 3}", f"answer {i}") for i in range(30)]

    train, test, report = split_samples(rows, test_fraction=0.3, seed=7)
    train2, test2, _ = split_samples(rows, test_fraction=0.3, seed=7)

    assert report["group_overlap"] == 0
    assert find_group_overlap(train, test) == []
    assert len(train) + len(test) == 30
    assert 0 < len(test) < 30
    assert train == train2 and test == test2


def test_split_uses_the_group_key_field_for_leakage_groups() -> None:
    rows = [_chat(f"prompt {i}", f"answer {i}", patient_id=f"p{i // 2}") for i in range(20)]

    train, test, report = split_samples(rows, group_key="patient_id")

    assert find_group_overlap(train, test, group_key="patient_id") == []
    assert report["groups"] == 10


def test_split_rejects_a_single_group_and_a_bad_fraction() -> None:
    rows = [_chat("same prompt", f"answer {i}") for i in range(4)]

    for kwargs in ({}, {"test_fraction": 1.5}):
        try:
            split_samples(rows, **kwargs)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("expected ValueError")


def test_split_jsonl_writes_train_test_and_report(tmp_path) -> None:
    source = tmp_path / "all.jsonl"
    source.write_text(
        "\n".join(json.dumps(_chat(f"p{i}", f"a{i}")) for i in range(10)), encoding="utf-8"
    )
    report_path = tmp_path / "report.json"

    report = split_jsonl(
        source, tmp_path / "train.jsonl", tmp_path / "test.jsonl", report_path=report_path
    )

    assert json.loads(report_path.read_text(encoding="utf-8"))["group_overlap"] == 0
    assert report["train_samples"] + report["test_samples"] == 10


def test_audit_jsonl_counts_parse_errors(tmp_path) -> None:
    source = tmp_path / "mixed.jsonl"
    source.write_text(json.dumps(_chat("hi", "hello")) + "\n{broken\n", encoding="utf-8")

    report = audit_jsonl(source)

    assert report["samples"] == 1
    assert report["parse_errors"] == 1


def test_convert_csv_classification_rows(tmp_path) -> None:
    source = tmp_path / "data.csv"
    source.write_text("text,label\nGreat movie,safe\nAwful hateful comment,toxic\n", encoding="utf-8")
    output = tmp_path / "out.jsonl"

    report = convert_file(source, output)

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert report["input_format"] == "csv"
    assert report["mode"] == "classification"
    assert report["labels"] == ["safe", "toxic"]
    assert rows[1]["messages"][0]["content"].startswith("Classify the following text")
    assert rows[1]["messages"][1]["content"] == "toxic"
    assert rows[1]["label"] == "toxic"


def test_convert_json_array_and_flat_jsonl(tmp_path) -> None:
    array = tmp_path / "data.json"
    array.write_text(json.dumps([{"text": "hello there", "label": "safe"}]), encoding="utf-8")
    flat = tmp_path / "flat.jsonl"
    flat.write_text('{"text": "bad words", "label": "toxic"}\n', encoding="utf-8")

    from vsptrainagents.datasets import load_chatml_rows

    assert load_chatml_rows(array)[0]["messages"][1]["content"] == "safe"
    assert load_chatml_rows(flat)[0]["label"] == "toxic"


def test_convert_passes_chatml_through_and_requires_columns(tmp_path) -> None:
    chatml = tmp_path / "chat.jsonl"
    chatml.write_text(json.dumps(_chat("hi", "hello there")) + "\n", encoding="utf-8")
    out = tmp_path / "out.jsonl"
    convert_file(chatml, out)
    assert json.loads(out.read_text(encoding="utf-8")) == _chat("hi", "hello there")

    bare = tmp_path / "bare.csv"
    bare.write_text("foo,bar\n1,2\n", encoding="utf-8")
    try:
        convert_file(bare, tmp_path / "x.jsonl")
    except ValueError as exc:
        assert "no text column" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def test_clean_preserves_label_and_group_fields() -> None:
    sample = _chat("hi", "hello there", label="safe", group="patient-1")

    cleaned, _report = clean_samples([sample])

    assert cleaned[0]["label"] == "safe"
    assert cleaned[0]["group"] == "patient-1"


def test_clean_jsonl_rejects_a_missing_file(tmp_path) -> None:
    try:
        clean_jsonl(tmp_path / "missing.jsonl")
    except FileNotFoundError as exc:
        assert "not found" in str(exc)
    else:  # pragma: no cover - the assertion above is the real test
        raise AssertionError("expected FileNotFoundError")
