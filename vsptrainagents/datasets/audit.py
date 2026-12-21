"""Dataset auditing and leakage-safe train/test splitting.

Pure text processing (no torch, no transport), like ``clean.py``.  The point
is methodological: a plain row shuffle can put the same patient, claim or
prompt on both sides of a split and silently inflate every metric.  Splits
here are made *by group* — every sample sharing a group lands on one side —
and, when a label field is present, stratified by the group's dominant label.
Grouping defaults to a hash of the first user message; pass ``group_key`` to
group by a top-level field such as ``patient_id`` instead.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

DEFAULT_TEST_FRACTION = 0.2


def load_jsonl(path: str | Path) -> tuple[list[Any], int]:
    """Load a JSONL file, returning ``(samples, parse_errors)``."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"dataset not found: {source}")
    samples: list[Any] = []
    parse_errors = 0
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            samples.append(json.loads(line))
        except json.JSONDecodeError:
            parse_errors += 1
    return samples, parse_errors


def write_jsonl(path: str | Path, samples: Iterable[Any]) -> Path:
    """Write samples as JSONL, creating parent directories."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(sample, ensure_ascii=False) for sample in samples]
    target.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return target


def _first_user_content(sample: Any) -> str:
    messages = sample.get("messages") if isinstance(sample, dict) else None
    if not isinstance(messages, list):
        return ""
    for wanted in ("user", None):
        for message in messages:
            if not isinstance(message, dict):
                continue
            if wanted is not None and message.get("role") != wanted:
                continue
            content = message.get("content")
            if isinstance(content, str) and content:
                return content
    return ""


def group_of(sample: Any, index: int, group_key: str | None = None) -> str:
    """Return the leakage group for one sample.

    An explicit ``group_key`` field wins; otherwise the first user message is
    hashed, so identical prompts can never straddle a split.
    """
    if group_key and isinstance(sample, dict) and sample.get(group_key) is not None:
        return f"{group_key}:{sample[group_key]}"
    text = _first_user_content(sample)
    if text:
        return "prompt:" + hashlib.sha256(text.encode()).hexdigest()[:16]
    return f"row:{index}"


def label_of(sample: Any, label_key: str | None = None) -> str | None:
    """Return the sample's label as a string, or ``None`` when absent."""
    if label_key and isinstance(sample, dict) and sample.get(label_key) is not None:
        return str(sample[label_key])
    return None


def recommend_metric(label_counts: Counter[str]) -> str | None:
    """Pick a headline metric that an imbalanced label set cannot game.

    With a dominant class, raw accuracy rewards predicting the majority for
    everything, so recommend macro-F1; otherwise accuracy is fine.
    """
    if len(label_counts) < 2:
        return None
    largest = max(label_counts.values())
    smallest = min(label_counts.values())
    total = sum(label_counts.values())
    if largest / total >= 0.8 or largest / max(smallest, 1) >= 10:
        return "macro_f1"
    return "accuracy"


def audit_samples(
    samples: Iterable[Any],
    *,
    group_key: str | None = None,
    label_key: str | None = None,
) -> dict[str, Any]:
    """Profile samples: groups, duplicates, label balance and metric advice."""
    rows = list(samples)
    groups: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    seen_exact: set[str] = set()
    report: dict[str, Any] = {
        "samples": len(rows),
        "invalid": 0,
        "duplicate_exact": 0,
        "missing_group_keys": 0,
        "missing_labels": 0,
        "grouping": group_key or "first_user_content",
        "label_key": label_key,
    }
    for index, sample in enumerate(rows):
        if (
            not isinstance(sample, dict)
            or not isinstance(sample.get("messages"), list)
            or not sample["messages"]
        ):
            report["invalid"] += 1
        groups[group_of(sample, index, group_key)] += 1
        if group_key and _field(sample, group_key) is None:
            report["missing_group_keys"] += 1
        label = label_of(sample, label_key)
        if label is None:
            report["missing_labels"] += 1
        else:
            labels[label] += 1
        canonical = json.dumps(sample, sort_keys=True, ensure_ascii=False, default=str)
        if canonical in seen_exact:
            report["duplicate_exact"] += 1
        else:
            seen_exact.add(canonical)

    report["groups"] = len(groups)
    report["multi_sample_groups"] = sum(1 for size in groups.values() if size > 1)
    report["max_group_size"] = max(groups.values(), default=0)
    report["labels"] = dict(sorted(labels.items())) if labels else None
    if len(labels) >= 2:
        total = sum(labels.values())
        report["majority_label_share"] = round(max(labels.values()) / total, 4)
        report["imbalance_ratio"] = round(max(labels.values()) / min(labels.values()), 4)
    else:
        report["majority_label_share"] = None
        report["imbalance_ratio"] = None
    report["recommended_metric"] = recommend_metric(labels)
    return report


def _field(sample: Any, key: str) -> Any:
    return sample.get(key) if isinstance(sample, dict) else None


def find_group_overlap(
    first: Iterable[Any],
    second: Iterable[Any],
    *,
    group_key: str | None = None,
) -> list[str]:
    """Return groups present in both collections (sorted; empty means clean)."""
    first_groups = {group_of(sample, i, group_key) for i, sample in enumerate(first)}
    second_groups = {group_of(sample, i, group_key) for i, sample in enumerate(second)}
    return sorted(first_groups & second_groups)


def _dominant_label(rows: list[Any], indices: list[int], label_key: str | None) -> str:
    counts: Counter[str] = Counter()
    for index in indices:
        label = label_of(rows[index], label_key)
        if label is not None:
            counts[label] += 1
    return counts.most_common(1)[0][0] if counts else ""


def split_samples(
    samples: Iterable[Any],
    *,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = 42,
    group_key: str | None = None,
    label_key: str | None = None,
) -> tuple[list[Any], list[Any], dict[str, Any]]:
    """Split samples by whole groups, stratified by dominant label.

    Returns ``(train, test, report)`` preserving input order within each
    side.  No group appears on both sides — that is the leakage guarantee
    the report's ``group_overlap`` field attests to.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    rows = list(samples)
    if len(rows) < 2:
        raise ValueError("need at least two samples to make a train/test split")

    groups: dict[str, list[int]] = {}
    for index, sample in enumerate(rows):
        groups.setdefault(group_of(sample, index, group_key), []).append(index)
    if len(groups) < 2:
        raise ValueError(
            "need at least two distinct groups to split without leakage; "
            "pass --group-key or use a dataset with more distinct prompts"
        )

    buckets: dict[str, list[str]] = {}
    for key, indices in groups.items():
        buckets.setdefault(_dominant_label(rows, indices, label_key), []).append(key)

    rng = random.Random(seed)
    test_groups: set[str] = set()
    for keys in buckets.values():
        rng.shuffle(keys)
        target = round(sum(len(groups[key]) for key in keys) * test_fraction)
        taken = 0
        for position, key in enumerate(keys):
            if taken >= target:
                break
            if len(keys) == 1 or position == len(keys) - 1:
                break  # always leave one whole group for training in this bucket
            test_groups.add(key)
            taken += len(groups[key])
    if not test_groups:  # every bucket was a single group; move one anywhere
        test_groups.add(rng.choice(list(groups)))

    test_indices = sorted(index for key in test_groups for index in groups[key])
    train_indices = [index for index in range(len(rows)) if index not in set(test_indices)]
    train = [rows[index] for index in train_indices]
    test = [rows[index] for index in test_indices]

    report = audit_samples(rows, group_key=group_key, label_key=label_key)
    report.update(
        {
            "train_samples": len(train),
            "test_samples": len(test),
            "test_fraction": test_fraction,
            "test_fraction_actual": round(len(test) / len(rows), 4),
            "seed": seed,
            "train_groups": len(groups) - len(test_groups),
            "test_groups": len(test_groups),
            "group_overlap": len(find_group_overlap(train, test, group_key=group_key)),
        }
    )
    return train, test, report


def audit_jsonl(
    path: str | Path,
    *,
    group_key: str | None = None,
    label_key: str | None = None,
) -> dict[str, Any]:
    """Audit a JSONL file on disk and return its report."""
    samples, parse_errors = load_jsonl(path)
    report = audit_samples(samples, group_key=group_key, label_key=label_key)
    report["parse_errors"] = parse_errors
    return report


def split_jsonl(
    input_path: str | Path,
    train_path: str | Path,
    test_path: str | Path,
    *,
    report_path: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Split a JSONL file into train/test files and return the report."""
    samples, parse_errors = load_jsonl(input_path)
    train, test, report = split_samples(samples, **kwargs)
    report["parse_errors"] = parse_errors
    report["train_path"] = str(write_jsonl(train_path, train))
    report["test_path"] = str(write_jsonl(test_path, test))
    if report_path:
        target = Path(report_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        report["report_path"] = str(target)
    return report
