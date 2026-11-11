"""Command line entrypoint for vsptrainagents.

Wiring only: each command group lives in ``vsptrainagents.commands.<group>``.
"""

from __future__ import annotations

import argparse
import sys

from vsptrainagents import __version__
from vsptrainagents.commands import dataset, doctor, gpu, publish, train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vsptrainagents",
        description="Fine-tune, quantize and publish persona models on local or JarvisLabs GPUs.",
    )
    parser.add_argument("--version", action="version", version=f"vsptrainagents {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    dataset.register(subparsers)
    train.register(subparsers)
    gpu.register(subparsers)
    publish.register(subparsers)
    doctor.register(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "func", None)
    if handler is None:
        parser.print_help()
        return 0
    try:
        return int(handler(args) or 0)
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - a CLI reports a sentence, not a traceback
        from vsptrainagents.security import redact_secrets

        print(f"Error: {redact_secrets(str(exc))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
