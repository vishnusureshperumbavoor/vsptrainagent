"""Validation and cost planning for a fine-tuning run.

Pure Python: no GPU, no network, no torch.  The expensive mistake is
provisioning a cloud GPU for a run that could never have trained, so every
check runs before an instance exists and is cheap to test.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from vsptrainagents import security
from vsptrainagents.datasets.audit import find_group_overlap
from vsptrainagents.datasets.convert import load_chatml_rows

GPU_VRAM_GB = {
    "L4": 24,
    "A30": 24,
    "A100": 40,
    "RTX6000": 48,
    "RTX6000Ada": 48,
    "RTX-A6000": 48,
    "L40S": 48,
    "H100": 80,
    "A100-80GB": 80,
}

GPU_PRICES_INR_PER_HOUR = {
    "L4": 41.31,
    "A30": 38.88,
    "A100": 84.24,
    "RTX6000": 56.16,
    "RTX6000Ada": 64.80,
    "RTX-A6000": 56.16,
    "L40S": 74.52,
    "H100": 194.40,
    "A100-80GB": 140.94,
}

MODEL_SIZE_RE = re.compile(r"(?<![A-Za-z0-9])(\d+(?:\.\d+)?)\s*[bB](?![A-Za-z0-9])")
SETUP_MINUTES = 20.0
QUANTIZE_MINUTES = 15.0
DEFAULT_SAMPLES = 500


@dataclass
class TrainingSpec:
    """One fine-tuning run, fully described before a GPU is provisioned."""

    name: str
    dataset: str
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    output_dir: str = "./vsp_model_output"
    epochs: int = 3
    batch_size: int = 4
    grad_accum: int = 2
    learning_rate: float = 2e-4
    max_seq_len: int = 1024
    quantize: str = "q4_k_m"
    backend: str = "local"
    gpu: str = "auto"
    push_to_hf: str | None = None
    private: bool = True
    auto_pause: bool = True
    download: bool = False
    download_dir: str = "./vsp_model_output"
    dataset_samples: int | None = None
    eval_dataset: str | None = None
    group_key: str | None = None
    require_improvement: bool = True
    extra_reasons: list[str] = field(default_factory=list)


@dataclass
class TrainingPlan:
    """A validated run plus its estimated cost."""

    gpu: str
    minutes: float
    cost_inr: float
    reasons: list[str]

    def render(self) -> str:
        lines = [
            f"GPU:      {self.gpu} ({GPU_PRICES_INR_PER_HOUR[self.gpu]:.2f} INR/hour)",
            f"Estimate: ~{self.minutes:.0f} min, ~{self.cost_inr:.0f} INR",
            "Why:",
        ]
        lines.extend(f"  - {reason}" for reason in self.reasons)
        return "\n".join(lines)


def model_params_b(model_id: str) -> float:
    """Best-effort parameter count in billions from a model id."""
    matches = MODEL_SIZE_RE.findall(model_id or "")
    if not matches:
        return 7.0  # conservative default for an unlabelled LLM
    try:
        return float(matches[-1])
    except ValueError:
        return 7.0


def minimum_vram_gb(spec: TrainingSpec) -> int:
    """Peak estimate for one LoRA training step, in GB of VRAM."""
    params_b = model_params_b(spec.base_model)
    weights_and_activations = params_b * 2.0 * 1.2  # bf16 weights + LoRA overhead
    batch_overhead = max(0, spec.batch_size - 1) * 1.5
    sequence_overhead = max(0, spec.max_seq_len - 1024) / 1024 * params_b * 0.4
    return max(8, math.ceil(weights_and_activations + batch_overhead + sequence_overhead + 4))


def choose_gpu(spec: TrainingSpec, requested: str | None = None) -> str:
    """Pick the cheapest known GPU that fits, or honour an explicit request."""
    requested = (requested or spec.gpu or "auto").strip()
    if requested.lower() != "auto":
        return security.validate_gpu(requested)
    needed = minimum_vram_gb(spec)
    candidates = sorted(GPU_VRAM_GB.items(), key=lambda item: (item[1], item[0]))
    for name, vram in candidates:
        if vram >= needed:
            return name
    return "A100-80GB"


def estimate_minutes(spec: TrainingSpec) -> float:
    """Rough wall clock before data loading, tuned to the existing GPU jobs."""
    samples = spec.dataset_samples or DEFAULT_SAMPLES
    steps_per_epoch = math.ceil(samples / max(1, spec.batch_size * spec.grad_accum))
    seconds_per_step = 0.35 + model_params_b(spec.base_model) * 0.12
    per_epoch = max(1.5, steps_per_epoch * seconds_per_step / 60)
    minutes = SETUP_MINUTES + spec.epochs * per_epoch
    if spec.quantize:
        minutes += QUANTIZE_MINUTES
    return round(minutes, 1)


def _validate_ranges(spec: TrainingSpec, problems: list[str]) -> None:
    if not 1 <= spec.epochs <= 100:
        problems.append("epochs must be between 1 and 100")
    if not 1 <= spec.batch_size <= 64:
        problems.append("batch_size must be between 1 and 64")
    if not 1 <= spec.grad_accum <= 64:
        problems.append("grad_accum must be between 1 and 64")
    if not 0.0 < spec.learning_rate <= 1.0:
        problems.append("learning_rate must be between 0 and 1")
    if not 128 <= spec.max_seq_len <= 32768:
        problems.append("max_seq_len must be between 128 and 32768")


def _validate_identity(spec: TrainingSpec, problems: list[str]) -> None:
    if spec.backend not in {"local", "jarvis"}:
        problems.append("backend must be 'local' or 'jarvis'")
    try:
        security.validate_model_id(spec.base_model)
    except ValueError as exc:
        problems.append(str(exc))
    if not spec.name or len(spec.name) > 64 or not re.match(r"^[A-Za-z0-9._-]+$", spec.name):
        problems.append("name must be 1-64 characters of letters, digits, '.', '_' or '-'")
    if spec.quantize:
        try:
            security.validate_quant_type(spec.quantize)
        except ValueError as exc:
            problems.append(str(exc))
    if spec.push_to_hf:
        try:
            security.validate_repo_id(spec.push_to_hf)
        except ValueError as exc:
            problems.append(str(exc))


def _validate_eval(spec: TrainingSpec, problems: list[str]) -> None:
    if spec.group_key is not None and not spec.group_key.strip():
        problems.append("group_key must be a non-empty field name")
    if not spec.eval_dataset:
        return
    try:
        security.validate_dataset_path(spec.eval_dataset)
        train_path = security.validate_dataset_path(spec.dataset)
    except (FileNotFoundError, ValueError) as exc:
        problems.append(str(exc))
        return
    try:
        train_samples = load_chatml_rows(train_path)
        eval_samples = load_chatml_rows(spec.eval_dataset)
    except (OSError, ValueError) as exc:
        problems.append(str(exc))
        return
    overlap = find_group_overlap(train_samples, eval_samples, group_key=spec.group_key or None)
    if overlap:
        problems.append(
            f"train/eval group overlap: {len(overlap)} group(s) appear in both datasets "
            "(data leakage); re-split with `vsptrainagents dataset split`"
        )


def validate_spec(spec: TrainingSpec) -> list[str]:
    """Return every problem with the spec. An empty list means it is runnable."""
    problems: list[str] = []
    try:
        security.validate_dataset_path(spec.dataset)
    except (FileNotFoundError, ValueError) as exc:
        problems.append(str(exc))

    _validate_identity(spec, problems)
    _validate_ranges(spec, problems)
    _validate_eval(spec, problems)

    if spec.backend == "jarvis":
        try:
            security.validate_gpu(spec.gpu)
        except ValueError as exc:
            problems.append(str(exc))
    return problems


def plan_training(spec: TrainingSpec, requested_gpu: str | None = None) -> TrainingPlan:
    """Validate and price a run. Raises ``ValueError`` when it is not runnable."""
    problems = validate_spec(spec)
    if problems:
        raise ValueError("; ".join(problems))

    gpu = choose_gpu(spec, requested_gpu)
    needed = minimum_vram_gb(spec)
    reasons = [
        f"base model {spec.base_model} (~{model_params_b(spec.base_model):g}B params)",
        f"~{needed} GB peak VRAM for batch {spec.batch_size}, seq {spec.max_seq_len}",
        f"{spec.epochs} epoch(s) on {spec.dataset_samples or DEFAULT_SAMPLES} samples",
    ]
    available = GPU_VRAM_GB.get(gpu)
    if available is not None and available < needed:
        reasons.append(
            f"WARNING: {gpu} has {available} GB but this spec needs ~{needed} GB"
        )
    if spec.quantize:
        reasons.append(f"GGUF quantization {spec.quantize} adds ~{QUANTIZE_MINUTES:.0f} min")
    if spec.push_to_hf:
        reasons.append(f"publish to Hugging Face repo {spec.push_to_hf}")
    if spec.eval_dataset:
        gate = "refuses to publish unless tuned eval loss beats the baseline" if (
            spec.require_improvement
        ) else "records eval loss without gating the publish"
        reasons.append(f"held-out eval on {spec.eval_dataset}; gate {gate}")
    minutes = estimate_minutes(spec)
    cost = round(minutes / 60 * GPU_PRICES_INR_PER_HOUR.get(gpu, 84.24), 2)
    return TrainingPlan(gpu=gpu, minutes=minutes, cost_inr=cost, reasons=reasons)


def spec_from_mapping(payload: dict[str, Any]) -> TrainingSpec:
    """Build a spec from CLI/MCP-style data, ignoring unknown keys."""
    allowed = set(TrainingSpec.__dataclass_fields__)
    clean = {key: value for key, value in payload.items() if key in allowed}
    return TrainingSpec(**clean)
