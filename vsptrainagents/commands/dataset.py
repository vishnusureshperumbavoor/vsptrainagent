"""``vsptrainagents dataset`` commands."""

from __future__ import annotations

import argparse

from vsptrainagents.commands.common import error, info, success
from vsptrainagents.datasets import clean_jsonl, parse_whatsapp_chats


def cmd_parse_whatsapp(args: argparse.Namespace) -> int:
    info(f"Parsing WhatsApp exports from '{args.input}' for '{args.assistant}'...")
    try:
        dialogues = parse_whatsapp_chats(
            input_path=args.input,
            assistant_names=args.assistant,
            output_path=args.output,
            mask_private_info=not args.no_mask_pii,
            max_turns=args.max_turns,
        )
    except (FileNotFoundError, OSError, ValueError) as exc:
        error(str(exc))
        return 1
    success(f"Generated {len(dialogues)} dialogue samples -> {args.output}")
    return 0


def cmd_clean(args: argparse.Namespace) -> int:
    info(f"Cleaning dataset '{args.input}'...")
    try:
        report = clean_jsonl(
            input_path=args.input,
            output_path=args.output,
            max_chars=args.max_chars,
            min_2turn_answer=args.min_2turn_answer,
            max_url_len=args.max_url_len,
            max_turns=args.max_turns,
            drop_code=not args.keep_code,
            drop_patterns=args.drop_regex,
            dedupe_by=args.dedupe_by,
            max_answer_variants=args.max_answer_variants,
            mask_private_info=args.mask_pii,
            shuffle=args.shuffle,
            seed=args.seed,
        )
    except (FileNotFoundError, OSError, ValueError) as exc:
        error(str(exc))
        return 1

    for key, value in report.items():
        print(f"{key}: {value}")
    if report.get("output_path"):
        success(f"Wrote {report['output_samples']} samples -> {report['output_path']}")
    else:
        success(f"Kept {report['output_samples']} samples (dry run, no output written)")
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("dataset", help="Prepare and sanitize training data")
    dataset = parser.add_subparsers(dest="dataset_command")

    whatsapp = dataset.add_parser("parse-whatsapp", help="Parse WhatsApp exports to ChatML JSONL")
    whatsapp.add_argument("-i", "--input", required=True, help="A .txt export or a directory")
    whatsapp.add_argument("-a", "--assistant", required=True, help="Your name (comma-separated aliases)")
    whatsapp.add_argument("-o", "--output", default="train_persona.jsonl")
    whatsapp.add_argument("--no-mask-pii", action="store_true", help="Do not mask phones/emails")
    whatsapp.add_argument("--max-turns", type=int, default=24)
    whatsapp.set_defaults(func=cmd_parse_whatsapp)

    clean = dataset.add_parser("clean", help="Deduplicate and sanitize a ChatML JSONL dataset")
    clean.add_argument("-i", "--input", required=True)
    clean.add_argument("-o", "--output", help="Omit for a dry-run report")
    clean.add_argument("--max-chars", type=int, default=700)
    clean.add_argument("--min-2turn-answer", type=int, default=8)
    clean.add_argument("--max-url-len", type=int, default=100)
    clean.add_argument("--max-turns", type=int, default=8)
    clean.add_argument("--keep-code", action="store_true")
    clean.add_argument("--dedupe-by", choices=["answer", "exact", "none"], default="answer")
    clean.add_argument("--max-answer-variants", type=int, default=3)
    clean.add_argument("--drop-regex", action="append")
    clean.add_argument("--mask-pii", action="store_true")
    clean.add_argument("--shuffle", action="store_true")
    clean.add_argument("--seed", type=int, default=42)
    clean.set_defaults(func=cmd_clean)

    parser.set_defaults(func=lambda _args: parser.print_help() or 0)
