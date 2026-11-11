"""GGUF conversion and quantization via a local llama.cpp checkout.

All subprocess calls use argument lists (never ``shell=True``), and the
quantization profile is validated before it reaches a command.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from vsptrainagents.security import validate_quant_type

DEFAULT_LLAMA_DIR = "/tmp/vsptrainagents-llama.cpp"
LLAMA_REPO_URL = "https://github.com/ggerganov/llama.cpp.git"


def _run(command: list[str], cwd: str | None = None) -> None:
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=cwd)


def build_llama_cpp(repo_dir: str = DEFAULT_LLAMA_DIR, jobs: int = 4) -> str:
    """Clone (once) and compile llama.cpp so ``llama-quantize`` exists."""
    root = Path(repo_dir).expanduser().resolve()
    print(f"🛠️ Setting up llama.cpp at {root}...", flush=True)

    if not (root / "convert_hf_to_gguf.py").exists():
        if root.exists() and any(root.iterdir()):
            raise RuntimeError(
                f"{root} exists but is not a llama.cpp checkout; remove it or pass another dir"
            )
        _run(["git", "clone", "--depth", "1", LLAMA_REPO_URL, str(root)])

    _run([sys.executable, "-m", "pip", "install", "-q", "gguf"])
    requirements = root / "requirements.txt"
    if requirements.exists():
        _run([sys.executable, "-m", "pip", "install", "-q", "-r", str(requirements)])

    build_dir = root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    _run(["cmake", "-B", str(build_dir), str(root)])
    _run(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "-j",
            str(max(1, jobs)),
            "--target",
            "llama-quantize",
        ]
    )
    return str(root)


def sanitize_tokenizer_config(model_dir: str | Path) -> None:
    """Fix Transformers v5 saving ``extra_special_tokens`` as a list."""
    cfg_path = Path(model_dir) / "tokenizer_config.json"
    if not cfg_path.exists():
        return
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(data.get("extra_special_tokens"), list):
            data["extra_special_tokens"] = {}
            cfg_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            print("✨ Sanitized tokenizer_config.json for the GGUF converter.", flush=True)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Warning: could not sanitize tokenizer_config.json: {exc}", flush=True)


def find_quantize_binary(llama_dir: str | Path) -> str:
    """Locate ``llama-quantize`` across the layouts llama.cpp has shipped."""
    root = Path(llama_dir)
    candidates = [
        root / "build" / "bin" / "llama-quantize",
        root / "build" / "llama-quantize",
    ]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    for path in root.rglob("llama-quantize"):
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    raise FileNotFoundError(f"llama-quantize not found under {root}")


def convert_to_gguf(
    merged_dir: str | Path,
    llama_dir: str | Path,
    quant_type: str,
) -> Path:
    """Convert a merged HF model to f16 GGUF, then quantize it."""
    quant_type = validate_quant_type(quant_type)
    merged = Path(merged_dir)
    root = Path(llama_dir)
    sanitize_tokenizer_config(merged)

    f16_path = merged / "model-f16.gguf"
    quant_path = merged / f"model-{quant_type}.gguf"

    print("🔄 Converting to F16 GGUF...", flush=True)
    _run(
        [
            sys.executable,
            str(root / "convert_hf_to_gguf.py"),
            str(merged),
            "--outfile",
            str(f16_path),
            "--outtype",
            "f16",
        ]
    )

    print(f"📉 Quantizing to {quant_type.upper()} GGUF...", flush=True)
    _run([find_quantize_binary(root), str(f16_path), str(quant_path), quant_type])
    if f16_path.exists():
        f16_path.unlink()
    return quant_path
