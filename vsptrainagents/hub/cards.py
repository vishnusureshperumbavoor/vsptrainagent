"""Generated model cards.

The Hub page is derived from the same spec and metrics as the weights, so it
cannot silently drift from what was trained.  Pure Python: easy to test.
"""

from __future__ import annotations

from collections.abc import Mapping


def _yaml_value(value: object) -> str:
    text = str(value).replace("\n", " ").strip()
    return text if text else "unknown"


def render_model_card(
    name: str,
    base_model: str,
    dataset: str,
    metrics: Mapping[str, float] | None = None,
    quantize: str | None = None,
) -> str:
    """Render a small, valid model card for a fine-tuned persona model."""
    lines = [
        "---",
        "library_name: peft",
        f"base_model: {_yaml_value(base_model)}",
        "tags:",
        "  - fine-tuned",
        "  - lora",
        "  - gguf",
        "---",
        "",
        f"# {_yaml_value(name)}",
        "",
        "Fine-tuned with **vsptrainagents** (LoRA, merged and quantized).",
        "",
        "## Training",
        "",
        f"- Base model: `{_yaml_value(base_model)}`",
        f"- Dataset: `{_yaml_value(dataset)}`",
    ]
    if quantize:
        lines.append(f"- GGUF quantization: `{_yaml_value(quantize)}`")

    lines += ["", "## Metrics", ""]
    if metrics:
        lines += ["| Metric | Value |", "| :--- | ---: |"]
        for key in sorted(metrics):
            value = metrics[key]
            rendered = f"{value:.4f}" if isinstance(value, float) else str(value)
            lines.append(f"| {_yaml_value(key)} | {rendered} |")
    else:
        lines.append("No validation metrics were recorded for this run.")

    lines += [
        "",
        "## Usage",
        "",
        "```python",
        "from transformers import AutoModelForCausalLM, AutoTokenizer",
        "",
        f'tokenizer = AutoTokenizer.from_pretrained("{_yaml_value(base_model)}")',
        f'model = AutoModelForCausalLM.from_pretrained("{_yaml_value(base_model)}")',
        "```",
        "",
        "The quantized GGUF file can be loaded by llama.cpp / Ollama.",
        "",
    ]
    return "\n".join(lines)
