"""Security helpers shared by every layer.

Three rules are enforced here rather than left to reviewers:

* secrets never reach logs, generated scripts or command lines;
* identifiers that end up in remote shell commands are allow-listed and quoted;
* private files (tokens) are written mode 600 and deleted by the caller.

The module is pure Python: it imports neither torch nor the transport.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

TOKEN_ENV_VARS = ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN")

TOKEN_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(
        r"(?i)\b(JARVIS_LABS_API_TOKEN|JL_API_KEY|JARVISLABS_API_KEY|"
        r"HF_TOKEN|HUGGINGFACE_HUB_TOKEN)\b\s*[=:]\s*\S+"
    ),
    re.compile(r"(?i)\b(authorization:\s*bearer)\s+\S+"),
)

REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
MODEL_ID_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?$"
)
GPU_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")

ALLOWED_QUANT_TYPES = frozenset(
    {
        "f32",
        "f16",
        "bf16",
        "q8_0",
        "q6_k",
        "q5_k_s",
        "q5_k_m",
        "q5_0",
        "q5_1",
        "q4_k_s",
        "q4_k_m",
        "q4_0",
        "q4_1",
        "q3_k_s",
        "q3_k_m",
        "q3_k_l",
        "q2_k",
    }
)

ALLOWED_GPUS = frozenset(
    {
        "A30",
        "A100",
        "A100-80GB",
        "H100",
        "L4",
        "L40S",
        "RTX6000",
        "RTX6000Ada",
        "RTX-A6000",
        "auto",
    }
)

MAX_DATASET_BYTES = 20 * 1024**3  # 20 GiB; larger sets belong on the Hub
DATASET_SUFFIXES = frozenset({".jsonl", ".ndjson", ".json", ".csv", ".tsv"})


def redact_secrets(text: str) -> str:
    """Remove token-shaped strings from text before printing or logging it."""
    if not text:
        return text
    redacted = text
    for pattern in TOKEN_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def validate_repo_id(repo_id: str) -> str:
    """Return a normalised ``org/name`` Hub repo id, or raise ``ValueError``."""
    value = (repo_id or "").strip().strip("/")
    if not REPO_ID_RE.match(value):
        raise ValueError(
            "repo id must look like 'org/name' (letters, digits, '.', '_' or '-')"
        )
    if ".." in value:
        raise ValueError("repo id must not contain '..'")
    return value


def validate_model_id(model_id: str) -> str:
    """Validate a base-model identifier; local paths are not accepted."""
    value = (model_id or "").strip()
    if not MODEL_ID_RE.match(value) or ".." in value:
        raise ValueError(
            "base model must look like 'org/name' or a bare model name "
            "(letters, digits, '.', '_' or '-')"
        )
    return value


def validate_gpu(gpu: str) -> str:
    """Validate a JarvisLabs GPU id against the known set."""
    value = (gpu or "").strip()
    if not GPU_RE.match(value):
        raise ValueError(f"invalid GPU id: {gpu!r}")
    if value.lower() == "auto":
        return "auto"
    for known in ALLOWED_GPUS:
        if known.lower() == value.lower():
            return known
    allowed = ", ".join(sorted(ALLOWED_GPUS - {"auto"}))
    raise ValueError(f"unknown GPU {value!r}; choose one of: {allowed}")


def validate_quant_type(quant_type: str) -> str:
    """Validate a llama.cpp quantization profile."""
    value = (quant_type or "").strip().lower()
    if value not in ALLOWED_QUANT_TYPES:
        allowed = ", ".join(sorted(ALLOWED_QUANT_TYPES))
        raise ValueError(f"unsupported quantization {quant_type!r}; choose one of: {allowed}")
    return value


def validate_dataset_path(path: str | Path) -> Path:
    """Validate a local ChatML JSONL dataset and return its resolved path."""
    candidate = Path(path).expanduser()
    if not candidate.is_file():
        raise FileNotFoundError(f"dataset not found: {candidate}")
    if candidate.suffix.lower() not in DATASET_SUFFIXES:
        raise ValueError(f"dataset must be .jsonl, .json, .csv or .tsv: {candidate}")
    size = candidate.stat().st_size
    if size == 0:
        raise ValueError(f"dataset is empty: {candidate}")
    if size > MAX_DATASET_BYTES:
        raise ValueError(
            f"dataset is {size / 1024**3:.1f} GiB; the limit is "
            f"{MAX_DATASET_BYTES / 1024**3:.0f} GiB"
        )
    return candidate.resolve()


def count_jsonl_lines(path: str | Path) -> int:
    """Count non-empty JSONL records without parsing them (cheap planning input)."""
    total = 0
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip():
                total += 1
    return total


def require_hf_token(explicit: str | None = None) -> str:
    """Return a Hub write token, rejecting the template placeholder."""
    token = (explicit or "").strip()
    if not token:
        for name in TOKEN_ENV_VARS:
            candidate = os.getenv(name, "").strip()
            if candidate:
                token = candidate
                break
    if not token or "your_huggingface" in token.lower():
        raise ValueError(
            "a Hugging Face write token is required to publish; set HF_TOKEN "
            "(preferred) or pass --hf-token"
        )
    return token


def write_private_file(path: str | Path, content: str, mode: int = 0o600) -> Path:
    """Write a secret file with restrictive permissions before its bytes land."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
    finally:
        try:
            os.chmod(target, mode)
        except OSError:  # Windows without POSIX modes
            pass
    return target
