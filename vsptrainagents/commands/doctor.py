"""``vsptrainagents doctor``: local pre-flight without touching a GPU."""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
from pathlib import Path

from vsptrainagents import __version__, security
from vsptrainagents.commands.common import error, print_rows, success

MODULES = ("torch", "transformers", "peft", "datasets", "huggingface_hub", "gguf")
BINARIES = ("git", "cmake", "ssh", "scp", "jl")


def _module_row(name: str) -> tuple[str, str, str]:
    found = importlib.util.find_spec(name) is not None
    return (
        f"py:{name}",
        "ok" if found else "warn",
        "installed" if found else "not installed (needed by the training backend that uses it)",
    )


def cmd_doctor(args: argparse.Namespace) -> int:
    import vsptrainagents

    package_path = Path(vsptrainagents.__file__).resolve().parent
    rows: list[tuple[str, str, str]] = [
        ("package", "ok", f"v{__version__} at {package_path}"),
        ("interpreter", "ok", sys.executable),
        ("python", "ok" if sys.version_info >= (3, 10) else "fail", sys.version.split()[0]),
    ]
    rows.extend(_module_row(name) for name in MODULES)
    for binary in BINARIES:
        found = shutil.which(binary)
        rows.append((f"bin:{binary}", "ok" if found else "warn", found or "not on PATH"))

    token = _env_token()
    rows.append(
        ("HF token", "ok", f"found (len {len(token)})")
        if token
        else ("HF token", "warn", "not set — publishing will refuse to run")
    )
    jarvis = bool(os.getenv("JARVIS_LABS_API_TOKEN") or os.getenv("JL_API_KEY"))
    rows.append(
        ("Jarvis token", "ok", "found in the environment")
        if jarvis
        else ("Jarvis token", "warn", "not set — `gpu create` needs it; `gpu adopt` does not")
    )

    print("\nvsptrainagents pre-flight:\n")
    failures = print_rows(rows)
    print()
    if failures:
        error(f"{failures} critical check(s) failed.")
    else:
        success("No critical problems found.")
    return 1 if failures and args.strict else 0


def _env_token() -> str:
    for name in security.TOKEN_ENV_VARS:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return ""


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("doctor", help="Check the local environment")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on critical failures")
    parser.set_defaults(func=cmd_doctor)
