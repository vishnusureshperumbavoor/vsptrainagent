"""Dataset parsing, PII masking and cleaning."""

from __future__ import annotations

import json

from vsptrainagents.datasets import clean_jsonl, clean_samples, mask_pii, parse_whatsapp_chats

CHAT = """12/01/2024, 10:30 - Bob: Hi, my number is 9876543210
12/01/2024, 10:31 - Alice: Hello! I will call you.
12/01/2024, 10:32 - Bob: Thanks, mail me at bob@example.com
12/01/2024, 10:33 - Alice: Sent you an email.
"""


def test_mask_pii_hides_phones_and_emails() -> None:
    masked = mask_pii("call 9876543210 or mail bob@example.com")

    assert "9876543210" not in masked
    assert "bob@example.com" not in masked
    assert "[PHONE]" in masked
    assert "[EMAIL]" in masked


def test_whatsapp_export_becomes_chatml(tmp_path) -> None:
    source = tmp_path / "chat.txt"
    source.write_text(CHAT, encoding="utf-8")
    output = tmp_path / "dataset.jsonl"

    dialogues = parse_whatsapp_chats(source, "Alice", output)

    assert dialogues
    assert dialogues[0]["messages"][-1]["role"] == "assistant"
    assert all(message["role"] in {"user", "assistant"} for message in dialogues[0]["messages"])
    written = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert written == dialogues


def test_whatsapp_parser_can_keep_pii_when_asked(tmp_path) -> None:
    source = tmp_path / "chat.txt"
    source.write_text(CHAT, encoding="utf-8")

    dialogues = parse_whatsapp_chats(source, "Alice", mask_private_info=False)

    text = json.dumps(dialogues)
    assert "9876543210" in text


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


def test_clean_jsonl_rejects_a_missing_file(tmp_path) -> None:
    try:
        clean_jsonl(tmp_path / "missing.jsonl")
    except FileNotFoundError as exc:
        assert "not found" in str(exc)
    else:  # pragma: no cover - the assertion above is the real test
        raise AssertionError("expected FileNotFoundError")
