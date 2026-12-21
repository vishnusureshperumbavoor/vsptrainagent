"""Persona LoRA fine-tuning, merge, GGUF quantization and Hub publishing.

This module is the single implementation used in two places:

* locally, by ``vsptrainagents train --backend local``;
* on a JarvisLabs GPU, as ``python -m vsptrainagents.trainers.persona``.

Heavy imports (torch, transformers, peft, datasets, huggingface_hub) stay inside
the functions that need them, so the module is safe to import on a thin host and
inside tests.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from vsptrainagents import security
from vsptrainagents.datasets.audit import find_group_overlap, load_jsonl
from vsptrainagents.trainers.gguf import build_llama_cpp, convert_to_gguf

ZERO_SYSTEM_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{'<|im_start|>assistant\n'}}"
    "{% endif %}"
)

START_MARKER = "=== TRAIN_START"
EPOCH_MARKER = "=== TRAIN_EPOCH"
SUCCESS_MARKER = "=== TRAIN_SUCCESS"
FAILED_MARKER = "=== TRAIN_FAILED"
EVAL_MARKER = "=== EVAL_GATE"


def build_sequences(
    encode: Callable[[str], list[int]],
    messages: Iterable[dict[str, str]],
    max_seq_len: int,
) -> dict[str, list[int]]:
    """Tokenize one ChatML sample, masking everything except assistant replies."""
    input_ids: list[int] = []
    labels: list[int] = []
    for message in messages:
        header = f"<|im_start|>{message['role']}\n"
        body = f"{message['content']}<|im_end|>\n"
        header_ids = encode(header)
        body_ids = encode(body)
        input_ids.extend(header_ids + body_ids)
        if message.get("role") == "assistant":
            labels.extend([-100] * len(header_ids))
            labels.extend(body_ids)
        else:
            labels.extend([-100] * (len(header_ids) + len(body_ids)))

    input_ids = input_ids[:max_seq_len]
    labels = labels[:max_seq_len]
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": [1] * len(input_ids),
    }


def _prepare_model(model_id: str, dtype: Any):
    from transformers import AutoModelForCausalLM

    try:
        return AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, device_map="auto", trust_remote_code=True
        )
    except TypeError:  # transformers < 4.56 spells the argument differently
        return AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, device_map="auto", trust_remote_code=True
        )


def _attach_lora(model: Any):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, config)


def _tokenize_dataset(
    dataset_path: str,
    tokenizer: Any,
    max_seq_len: int,
) -> Any:
    from datasets import load_dataset

    raw_dataset = load_dataset("json", data_files=dataset_path, split="train")

    def preprocess(example: dict[str, Any]) -> dict[str, list[int]]:
        return build_sequences(
            lambda text: tokenizer.encode(text, add_special_tokens=False),
            example["messages"],
            max_seq_len,
        )

    return raw_dataset.map(preprocess, remove_columns=raw_dataset.column_names)


def _make_collator(tokenizer: Any, model: Any):
    from transformers import DataCollatorForSeq2Seq

    return DataCollatorForSeq2Seq(
        tokenizer=tokenizer, model=model, padding=True, pad_to_multiple_of=8
    )


def _evaluate_loss(model: Any, tokenized: Any, collator: Any) -> float:
    """Mean assistant-token cross-entropy over a tokenized eval dataset."""
    import torch

    device = next(model.parameters()).device
    weighted_loss = 0.0
    scored_tokens = 0
    model.eval()
    with torch.no_grad():
        for index in range(len(tokenized)):
            batch = collator([tokenized[index]])
            batch = {key: value.to(device) for key, value in batch.items()}
            output = model(**batch)
            if output.loss is None:
                continue
            count = int((batch["labels"] != -100).sum())
            weighted_loss += float(output.loss) * count
            scored_tokens += count
    model.train()
    if scored_tokens == 0:
        raise ValueError("eval dataset has no assistant tokens to score (all labels are -100)")
    return weighted_loss / scored_tokens


def _check_eval_overlap(train_path: str, eval_path: str, group_key: str | None) -> None:
    train_samples, _ = load_jsonl(train_path)
    eval_samples, _ = load_jsonl(eval_path)
    overlap = find_group_overlap(train_samples, eval_samples, group_key=group_key)
    if overlap:
        raise ValueError(
            f"train/eval group overlap: {len(overlap)} group(s) appear in both datasets "
            "(data leakage); re-split with `vsptrainagents dataset split`"
        )


def _baseline_eval(
    model: Any, tokenizer: Any, eval_dataset: str, max_seq_len: int
) -> tuple[Any, Any, float]:
    """Tokenize the eval set and score the *untuned* base model on it."""
    eval_tokenized = _tokenize_dataset(eval_dataset, tokenizer, max_seq_len)
    if len(eval_tokenized) == 0:
        raise ValueError(f"eval dataset is empty: {eval_dataset}")
    collator = _make_collator(tokenizer, model)
    return eval_tokenized, collator, _evaluate_loss(model, eval_tokenized, collator)


def _write_metrics(output_dir: str, metrics: dict[str, Any]) -> Path:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    path = target / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _record_eval_gate(
    model: Any,
    eval_tokenized: Any,
    collator: Any,
    baseline_loss: float,
    output_dir: str,
    *,
    require_improvement: bool,
) -> dict[str, Any]:
    """Score the tuned model, write the receipt, and veto a regression.

    The veto is the point: when tuning makes held-out loss worse, the caller
    must not merge or publish the tuned weights — the untuned baseline is
    kept.  Metrics are written either way so the run leaves a receipt.
    """
    tuned_loss = _evaluate_loss(model, eval_tokenized, collator)
    metrics: dict[str, Any] = {
        "baseline_eval_loss": round(float(baseline_loss), 6),
        "tuned_eval_loss": round(float(tuned_loss), 6),
        "eval_loss_improvement": round(float(baseline_loss) - float(tuned_loss), 6),
        "eval_samples": len(eval_tokenized),
    }
    _write_metrics(output_dir, metrics)
    improved = tuned_loss < baseline_loss
    verdict = "passed" if improved else ("regression_allowed" if not require_improvement else "failed")
    print(
        f"{EVAL_MARKER}: baseline_eval_loss={metrics['baseline_eval_loss']:.4f} "
        f"tuned_eval_loss={metrics['tuned_eval_loss']:.4f} "
        f"improvement={metrics['eval_loss_improvement']:+.4f} ({verdict})",
        flush=True,
    )
    if not improved and require_improvement:
        raise RuntimeError(
            "eval gate failed: tuned eval loss "
            f"{tuned_loss:.4f} is not better than the untuned baseline {baseline_loss:.4f}; "
            "refusing to merge or publish the tuned model (metrics.json has the receipt). "
            "Re-run with --allow-eval-regression to publish anyway."
        )
    return metrics


def _trainer(model: Any, tokenized: Any, tokenizer: Any, args: Any):
    from transformers import Trainer, TrainerCallback, TrainingArguments

    class MarkerCallback(TrainerCallback):
        """Emit a parseable line per logged step so the CLI can follow the run."""

        def on_log(self, training_args, state, control, logs=None, **kwargs):  # noqa: ANN001
            if logs and "loss" in logs:
                epoch = state.epoch or 0.0
                print(
                    f"{EPOCH_MARKER}: {epoch:.2f}/{training_args.num_train_epochs} "
                    f"loss={float(logs['loss']):.4f}",
                    flush=True,
                )
            return control

    collator = _make_collator(tokenizer, model)
    training_args = TrainingArguments(
        output_dir=args["output_dir"],
        num_train_epochs=args["epochs"],
        per_device_train_batch_size=args["batch_size"],
        gradient_accumulation_steps=args["grad_accum"],
        learning_rate=args["learning_rate"],
        warmup_steps=10,
        lr_scheduler_type="cosine",
        fp16=args["fp16"],
        bf16=args["bf16"],
        logging_steps=1,
        save_strategy="no",
        report_to="none",
    )
    return Trainer(
        model=model,
        train_dataset=tokenized,
        data_collator=collator,
        args=training_args,
        callbacks=[MarkerCallback()],
    )


def _publish(
    merged_dir: Path,
    repo_id: str,
    token: str,
    name: str,
    base_model: str,
    dataset: str,
    quant_type: str,
    private: bool,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from vsptrainagents.hub.publisher import publish_training_output

    return publish_training_output(
        merged_dir,
        repo_id,
        name=name,
        base_model=base_model,
        dataset=dataset,
        quantize=quant_type or None,
        metrics=metrics,
        token=token,
        private=private,
    )


def _prepare_run(
    base_model: str,
    dataset_path: str,
    eval_dataset: str | None,
    max_seq_len: int,
) -> tuple[Any, Any, Any, Any, Any, Any, float | None]:
    """Load tokenizer/model/datasets; score the baseline eval loss if asked."""
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.chat_template = ZERO_SYSTEM_CHAT_TEMPLATE
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenized = _tokenize_dataset(dataset_path, tokenizer, max_seq_len)
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    model = _prepare_model(base_model, dtype)
    eval_tokenized = eval_collator = None
    baseline_loss: float | None = None
    if eval_dataset:
        eval_tokenized, eval_collator, baseline_loss = _baseline_eval(
            model, tokenizer, eval_dataset, max_seq_len
        )
    return tokenizer, tokenized, model, dtype, eval_tokenized, eval_collator, baseline_loss


def train_persona(
    dataset_path: str,
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    output_dir: str = "./vsp_model_output",
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum: int = 2,
    lr: float = 2e-4,
    max_seq_len: int = 1024,
    repo_id: str | None = None,
    hf_token: str | None = None,
    quant_type: str = "q4_k_m",
    private: bool = True,
    llama_dir: str = "/tmp/vsptrainagents-llama.cpp",
    name: str = "persona",
    eval_dataset: str | None = None,
    group_key: str | None = None,
    require_improvement: bool = True,
) -> dict[str, Any]:
    """Train, gate on held-out loss, merge, optionally quantize and publish.

    With ``eval_dataset`` the untuned baseline is scored first and the tuned
    model must beat it; a regression refuses the merge/publish (metrics.json
    is still written) unless ``require_improvement`` is False.
    """
    import torch

    security.validate_dataset_path(dataset_path)
    if eval_dataset:
        security.validate_dataset_path(eval_dataset)
        _check_eval_overlap(dataset_path, eval_dataset, group_key)
    security.validate_model_id(base_model)
    if quant_type:
        quant_type = security.validate_quant_type(quant_type)
    token = security.require_hf_token(hf_token) if repo_id else ""

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"🚀 Persona fine-tuning on {device} ({gpu_name})", flush=True)
    print(f"{START_MARKER}: {base_model} on {dataset_path}", flush=True)

    (
        tokenizer,
        tokenized,
        model,
        dtype,
        eval_tokenized,
        eval_collator,
        baseline_loss,
    ) = _prepare_run(base_model, dataset_path, eval_dataset, max_seq_len)
    model = _attach_lora(model)
    trainer = _trainer(
        model,
        tokenized,
        tokenizer,
        {
            "output_dir": output_dir,
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "learning_rate": lr,
            "fp16": dtype == torch.float16,
            "bf16": dtype == torch.bfloat16,
        },
    )

    print("⚡ Beginning supervised fine-tuning...", flush=True)
    trainer.train()

    metrics: dict[str, Any] = {}
    if eval_tokenized is not None and baseline_loss is not None:
        metrics = _record_eval_gate(
            model,
            eval_tokenized,
            eval_collator,
            baseline_loss,
            output_dir,
            require_improvement=require_improvement,
        )

    print("🧬 Merging the LoRA adapter into the base weights...", flush=True)
    merged_model = model.merge_and_unload()
    merged_dir = Path(output_dir) / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)

    gguf_path: Path | None = None
    if quant_type:
        llama_root = build_llama_cpp(llama_dir)
        gguf_path = convert_to_gguf(merged_dir, llama_root, quant_type)

    published = None
    if repo_id:
        published = _publish(
            merged_dir,
            repo_id,
            token,
            name,
            base_model,
            dataset_path,
            quant_type,
            private,
            metrics=metrics or None,
        )
        print(f"🎉 Published: {published['url']}", flush=True)

    result = {
        "status": "success",
        "merged_dir": str(merged_dir),
        "gguf_path": str(gguf_path) if gguf_path else None,
        "repo_id": published["repo_id"] if published else None,
        "metrics": metrics,
    }
    print(f"{SUCCESS_MARKER}: merged={result['merged_dir']} gguf={result['gguf_path']}", flush=True)
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m vsptrainagents.trainers.persona",
        description="Fine-tune a persona model, merge LoRA, quantize and publish.",
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--name", default="persona")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--quantize", default="q4_k_m")
    parser.add_argument("--push-to-hf", default=None)
    parser.add_argument("--private", action="store_true", default=True)
    parser.add_argument("--public", dest="private", action="store_false")
    parser.add_argument("--llama-dir", default="/tmp/vsptrainagents-llama.cpp")
    parser.add_argument("--eval-dataset", default=None, help="Held-out JSONL for the eval gate")
    parser.add_argument("--group-key", default=None, help="Top-level leakage-group field")
    parser.add_argument(
        "--allow-eval-regression",
        action="store_true",
        help="Publish even when tuned eval loss does not beat the baseline",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        train_persona(
            dataset_path=args.dataset,
            base_model=args.base_model,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            max_seq_len=args.max_seq_len,
            repo_id=args.push_to_hf or None,
            hf_token=os.getenv("HF_TOKEN"),
            quant_type=args.quantize,
            private=args.private,
            llama_dir=args.llama_dir,
            name=args.name,
            eval_dataset=args.eval_dataset,
            group_key=args.group_key,
            require_improvement=not args.allow_eval_regression,
        )
    except Exception as exc:  # noqa: BLE001 - the marker is the contract with the CLI
        import traceback

        traceback.print_exc()
        print(f"{FAILED_MARKER}: {security.redact_secrets(str(exc))}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
