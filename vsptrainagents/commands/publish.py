"""``vsptrainagents publish`` command."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vsptrainagents import security
from vsptrainagents.commands.common import error, info, success
from vsptrainagents.hub.publisher import HubNotConfigured, publish_training_output


def _read_metrics(path: str | None) -> dict[str, float]:
    if not path:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("metrics JSON must be an object of name -> number")
    return {str(key): float(value) for key, value in payload.items()}


def cmd_publish(args: argparse.Namespace) -> int:
    try:
        metrics = _read_metrics(args.metrics_json)
        result = publish_training_output(
            args.dir,
            args.repo,
            name=args.name,
            base_model=args.base_model,
            dataset=args.dataset,
            quantize=args.quantize,
            metrics=metrics,
            token=args.hf_token,
            private=args.private,
        )
    except (HubNotConfigured, FileNotFoundError, ValueError, OSError) as exc:
        error(security.redact_secrets(str(exc)))
        return 1

    info(f"Uploaded {', '.join(result['files'])}")
    success(f"Published {result['repo_id']} -> {result['url']}")
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("publish", help="Publish an artifact folder to Hugging Face")
    parser.add_argument("--dir", required=True, help="Local merged-model directory")
    parser.add_argument("--repo", required=True, metavar="ORG/NAME")
    parser.add_argument("--name", default="persona")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--dataset", default="local dataset")
    parser.add_argument("--quantize", default=None)
    parser.add_argument("--metrics-json", help="JSON file of validation metrics")
    parser.add_argument("--hf-token", help="Prefer HF_TOKEN in the environment")
    parser.add_argument("--private", action="store_true", default=True)
    parser.add_argument("--public", dest="private", action="store_false")
    parser.set_defaults(func=cmd_publish)
