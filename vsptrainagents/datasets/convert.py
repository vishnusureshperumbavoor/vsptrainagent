"""Convert row datasets (JSON / CSV / TSV / JSONL records) into ChatML.

Pure text processing, like ``clean.py`` and ``audit.py``.  ChatML rows pass
through unchanged; flat records are mapped onto a conversation using column
conventions (``text``/``input``/… + ``label``/``target``/…), or an explicit
``--instruction-col`` + target column for generation tasks.
"""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path
from typing import Any

from .audit import load_jsonl, write_jsonl

TEXT_COLUMNS = ("text", "input", "content", "prompt", "question")
LABEL_COLUMNS = ("label", "target", "class", "category")
TARGET_COLUMNS = ("output", "answer", "response", "summary")
GROUP_COLUMNS = ("group", "group_id", "patient_id")
_SUFFIX_FORMATS = {".jsonl": "jsonl", ".ndjson": "jsonl", ".json": "json", ".csv": "csv", ".tsv": "tsv"}
MAX_CLASSIFICATION_LABELS = 20


def detect_format(path: str | Path, fmt: str | None = None) -> str:
    """Return the record format for a path, by override or file suffix."""
    if fmt:
        value = fmt.lower()
        if value not in {"jsonl", "json", "csv", "tsv"}:
            raise ValueError(f"unknown dataset format: {fmt!r} (use jsonl, json, csv or tsv)")
        return value
    suffix = Path(path).suffix.lower()
    if suffix not in _SUFFIX_FORMATS:
        raise ValueError(
            f"unsupported dataset format {suffix or '(none)'}: use .jsonl, .json, .csv or .tsv"
        )
    return _SUFFIX_FORMATS[suffix]


def load_records(path: str | Path, fmt: str | None = None) -> tuple[list[dict[str, Any]], str]:
    """Load flat records from JSONL/JSON/CSV/TSV, returning ``(records, format)``."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"dataset not found: {source}")
    resolved = detect_format(source, fmt)
    if resolved == "jsonl":
        rows, _errors = load_jsonl(source)
        return [row for row in rows if isinstance(row, dict)], resolved
    if resolved == "json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            for key in ("data", "rows", "examples"):
                if isinstance(payload.get(key), list):
                    payload = payload[key]
                    break
            else:
                payload = [payload]
        if not isinstance(payload, list):
            raise ValueError("JSON dataset must be an array of records (or contain data/rows/examples)")
        return [row for row in payload if isinstance(row, dict)], resolved
    delimiter = "\t" if resolved == "tsv" else ","
    with open(source, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        records = [
            {key: (value or "") for key, value in row.items() if key is not None} for row in reader
        ]
    return records, resolved


def _pick(record: dict[str, Any], columns: tuple[str, ...], override: str | None) -> str | None:
    if override:
        return override if override in record else None
    return next((column for column in columns if column in record), None)


def _resolve_columns(records, text_col, label_col, instruction_col):
    present: set[str] = set()
    for record in records:
        present.update(record.keys())
    resolved_text = _pick({k: 1 for k in present}, TEXT_COLUMNS, text_col)
    resolved_label = _pick({k: 1 for k in present}, LABEL_COLUMNS, label_col)
    resolved_instruction = _pick({k: 1 for k in present}, ("instruction",), instruction_col)
    if resolved_instruction:
        target = _pick({k: 1 for k in present}, TARGET_COLUMNS, label_col)
        return resolved_text, target, resolved_instruction, "generation"
    if resolved_label:
        return resolved_text, resolved_label, None, "classification"
    target = _pick({k: 1 for k in present}, TARGET_COLUMNS, None)
    return resolved_text, target, None, "generation"


def _record_to_chatml(record, *, text_col, label_col, instruction_col, mode, labels):
    if isinstance(record.get("messages"), list) and record["messages"]:
        return dict(record)
    text = str(record.get(text_col) or "").strip() if text_col else ""
    target = str(record.get(label_col) or "").strip() if label_col else ""
    if instruction_col:
        instruction = str(record.get(instruction_col) or "").strip()
        user = instruction.format(text=text) if "{text}" in instruction else (
            f"{instruction}\n\n{text}" if text else instruction
        )
        assistant = target
    elif mode == "classification":
        choices = " or ".join(labels)
        user = (
            f"Classify the following text. Reply with exactly one word: {choices}.\n\n{text}"
        )
        assistant = target
    else:
        user, assistant = text, target
    if not user.strip() or not assistant.strip():
        return None
    row: dict[str, Any] = {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }
    if label_col and mode == "classification":
        row["label"] = assistant
    group_col = next((c for c in GROUP_COLUMNS if c in record), None)
    if group_col and record.get(group_col) not in (None, ""):
        row["group"] = str(record[group_col])
    return row


def convert_records(
    records: list[dict[str, Any]],
    *,
    text_col: str | None = None,
    label_col: str | None = None,
    instruction_col: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Map flat records to ChatML rows; returns ``(rows, report)``."""
    # ChatML records pass through untouched and never need column resolution.
    flat = [
        r for r in records
        if not (isinstance(r.get("messages"), list) and r["messages"])
    ]
    if flat:
        text_name, label_name, instruction_name, mode = _resolve_columns(
            flat, text_col, label_col, instruction_col
        )
    else:
        text_name, label_name, instruction_name, mode = None, None, None, "passthrough"
    if flat and not instruction_name and not text_name:
        raise ValueError(
            "no text column found (looked for text/input/content/prompt/question); "
            "pass --text-col to choose one"
        )
    if flat and not label_name and not instruction_name:
        raise ValueError(
            "no target column found (looked for label/target/class or output/answer/response); "
            "pass --label-col to choose one"
        )
    labels: list[str] = []
    if mode == "classification" and label_name:
        labels = sorted({str(r.get(label_name)).strip() for r in records if str(r.get(label_name) or "").strip()})
        if len(labels) > MAX_CLASSIFICATION_LABELS:
            mode = "generation"
    rows: list[dict[str, Any]] = []
    skipped = 0
    for record in records:
        converted = _record_to_chatml(
            record,
            text_col=text_name,
            label_col=label_name,
            instruction_col=instruction_name,
            mode=mode,
            labels=labels,
        )
        if converted is None:
            skipped += 1
        else:
            rows.append(converted)
    report = {
        "input_samples": len(records),
        "output_samples": len(rows),
        "skipped": skipped,
        "mode": mode,
        "text_col": text_name,
        "label_col": label_name,
        "instruction_col": instruction_name,
        "labels": labels if mode == "classification" else None,
    }
    return rows, report


def load_chatml_rows(path: str | Path, fmt: str | None = None, **kwargs: Any) -> list[dict[str, Any]]:
    """Load any supported dataset file as ChatML rows (in memory)."""
    records, _resolved = load_records(path, fmt)
    rows, _report = convert_records(records, **kwargs)
    return rows


def convert_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    format: str | None = None,
    text_col: str | None = None,
    label_col: str | None = None,
    instruction_col: str | None = None,
) -> dict[str, Any]:
    """Convert a dataset file to ChatML JSONL and return the report."""
    records, resolved = load_records(input_path, format)
    rows, report = convert_records(
        records, text_col=text_col, label_col=label_col, instruction_col=instruction_col
    )
    report["input_format"] = resolved
    report["output_path"] = str(write_jsonl(output_path, rows))
    return report


def materialize_chatml(dataset_path: str) -> tuple[str, Path | None]:
    """Return a ChatML JSONL path for any supported dataset format.

    JSON/CSV/TSV files (and JSONL files holding flat records instead of
    ``messages``) are converted to a temp ChatML file; native ChatML passes
    through untouched. The caller owns unlinking the temp path.
    """
    suffix = Path(dataset_path).suffix.lower()
    needs_convert = suffix in {".json", ".csv", ".tsv"}
    if suffix in {".jsonl", ".ndjson"}:
        try:
            with open(dataset_path, encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        first = json.loads(line)
                        needs_convert = not (isinstance(first, dict) and "messages" in first)
                        break
        except (OSError, ValueError):
            needs_convert = False  # let the loader surface the real error
    if not needs_convert:
        return dataset_path, None
    handle = tempfile.NamedTemporaryFile(prefix="vibeml-chatml-", suffix=".jsonl", delete=False)
    handle.close()
    convert_file(dataset_path, handle.name)
    return handle.name, Path(handle.name)
