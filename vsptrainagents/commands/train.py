"""``vsptrainagents train`` command: plan, validate, run, download."""

from __future__ import annotations

import argparse
from pathlib import Path

from vsptrainagents import security
from vsptrainagents.commands.common import error, info, success
from vsptrainagents.jobs import RemoteTrainingJob, new_layout
from vsptrainagents.trainers.persona import train_persona
from vsptrainagents.trainers.planner import TrainingSpec, plan_training
from vsptrainagents.transport import JarvisTransport, TransportError


def build_spec(args: argparse.Namespace) -> TrainingSpec:
    spec = TrainingSpec(
        name=args.name,
        dataset=args.dataset,
        base_model=args.base_model,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.lr,
        max_seq_len=args.max_seq_len,
        quantize="" if args.no_quantize else args.quantize,
        backend=args.backend,
        gpu=args.gpu,
        push_to_hf=args.push_to_hf,
        private=args.private,
        auto_pause=args.auto_pause,
        download=args.download,
        download_dir=args.download_dir,
        eval_dataset=args.eval_dataset,
        group_key=args.group_key,
        require_improvement=not args.allow_eval_regression,
    )
    try:
        spec.dataset_samples = security.count_jsonl_lines(security.validate_dataset_path(spec.dataset))
    except (FileNotFoundError, ValueError):
        spec.dataset_samples = None
    return spec


def _local_run(spec: TrainingSpec, args: argparse.Namespace, token: str) -> int:
    try:
        result = train_persona(
            dataset_path=spec.dataset,
            base_model=spec.base_model,
            output_dir=spec.output_dir,
            epochs=spec.epochs,
            batch_size=spec.batch_size,
            grad_accum=spec.grad_accum,
            lr=spec.learning_rate,
            max_seq_len=spec.max_seq_len,
            repo_id=spec.push_to_hf,
            hf_token=token or None,
            quant_type=spec.quantize,
            private=spec.private,
            llama_dir=args.llama_dir,
            name=spec.name,
            eval_dataset=spec.eval_dataset,
            group_key=spec.group_key,
            require_improvement=spec.require_improvement,
        )
    except Exception as exc:  # noqa: BLE001 - the CLI must print a sentence, not a traceback
        error(security.redact_secrets(str(exc)))
        return 1
    success(f"Merged model: {result['merged_dir']}")
    if result.get("gguf_path"):
        success(f"GGUF artifact: {result['gguf_path']}")
    if result.get("metrics"):
        success(f"Eval gate metrics: {result['metrics']}")
    return 0


def _remote_run(spec: TrainingSpec, args: argparse.Namespace, token: str) -> int:
    transport = JarvisTransport()
    job = RemoteTrainingJob(
        transport,
        spec,
        job=new_layout(spec.name),
        hf_token=token,
        timeout=args.timeout,
        interval=args.interval,
    )
    try:
        result = job.run()
    except TransportError as exc:
        error(security.redact_secrets(str(exc)))
        return 1
    print(f"job: {result['job_id']}  status: {result['status']}  remote: {result['remote_dir']}")
    if spec.download:
        if job.download(spec.download_dir):
            success(f"Artifacts downloaded -> {Path(spec.download_dir).expanduser()}")
        else:
            error("artifact download failed; the files remain on the GPU box")
    if result["status"] != "succeeded":
        error("training failed; inspect the log tail above")
        return 1
    success("Remote training completed successfully.")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    try:
        spec = build_spec(args)
        plan = plan_training(spec, args.gpu)
        spec.gpu = plan.gpu  # concrete GPU: 'auto' must never reach provisioning
    except ValueError as exc:
        error(str(exc))
        return 1

    print(plan.render())
    print()
    if args.plan:
        return 0

    token = ""
    if spec.push_to_hf:
        try:
            token = security.require_hf_token(args.hf_token)
        except ValueError as exc:
            error(str(exc))
            return 1

    info(f"Starting {spec.backend} fine-tune '{spec.name}'...")
    if spec.backend == "local":
        return _local_run(spec, args, token)
    return _remote_run(spec, args, token)


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("train", help="Fine-tune, merge, quantize and publish")
    parser.add_argument("-n", "--name", default="persona", help="Run name (default: persona)")
    parser.add_argument("-d", "--dataset", required=True, help="Path to a ChatML .jsonl dataset")
    parser.add_argument("-m", "--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("-o", "--output-dir", default="./vsp_model_output")
    parser.add_argument("-e", "--epochs", type=int, default=3)
    parser.add_argument("-b", "--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("-q", "--quantize", default="q4_k_m", help="GGUF profile (default: q4_k_m)")
    parser.add_argument("--no-quantize", action="store_true", help="Skip GGUF conversion")
    parser.add_argument("--llama-dir", default="/tmp/vsptrainagents-llama.cpp")
    parser.add_argument("--push-to-hf", metavar="ORG/NAME")
    parser.add_argument("--hf-token", help="Prefer HF_TOKEN in the environment; this flag is a fallback")
    parser.add_argument("--private", action="store_true", default=True)
    parser.add_argument("--public", dest="private", action="store_false")
    parser.add_argument("--backend", choices=["local", "jarvis"], default="local")
    parser.add_argument("--gpu", default="auto", help="GPU id for the jarvis backend ('auto' picks one)")
    parser.add_argument("--plan", action="store_true", help="Print the cost estimate and stop")
    parser.add_argument("--timeout", type=int, default=6 * 3600)
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--auto-pause", action="store_true", default=True)
    parser.add_argument("--no-auto-pause", dest="auto_pause", action="store_false")
    parser.add_argument("--download", action="store_true", help="Download artifacts after a remote run")
    parser.add_argument("--download-dir", default="./vsp_model_output")
    parser.add_argument(
        "--eval-dataset",
        help="Held-out JSONL; the tuned model must beat baseline eval loss to publish",
    )
    parser.add_argument("--group-key", help="Top-level field identifying a leakage group")
    parser.add_argument(
        "--allow-eval-regression",
        action="store_true",
        help="Publish even when tuned eval loss does not beat the baseline",
    )
    parser.set_defaults(func=cmd_train)
