"""Generation-based macro-F1 eval: untuned base vs tuned merged model (CPU).

Uses the exact ChatML prompt format the LoRA training used, greedy-decodes
a few tokens, and parses the first toxic/safe word.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
BATCH = 16
MAX_NEW_TOKENS = 4


def find_merged_dir(artifacts: Path) -> Path:
    candidates = sorted(p for p in artifacts.rglob("config.json"))
    merged = [p.parent for p in candidates if p.parent.name == "merged"]
    if merged:
        return merged[0]
    if candidates:
        return candidates[0].parent
    raise FileNotFoundError(f"no model config found under {artifacts}")


def prompts_and_labels() -> tuple[list[str], list[str]]:
    rows = [json.loads(line) for line in open(HERE / "chatml/eval_chatml.jsonl", encoding="utf-8")]
    labels = json.loads((HERE / "chatml/eval_labels.json").read_text(encoding="utf-8"))
    prompts = []
    for row in rows:
        user = next(m["content"] for m in row["messages"] if m["role"] == "user")
        prompts.append(f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
    return prompts, labels


def predict(model_id_or_path: str, prompts: list[str], device: str = "cpu") -> tuple[list[str], int]:
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id_or_path, dtype=dtype).to(device)
    model.eval()
    predictions: list[str] = []
    invalid = 0
    with torch.no_grad():
        for start in range(0, len(prompts), BATCH):
            batch = prompts[start : start + BATCH]
            encoded = tokenizer(batch, return_tensors="pt", padding=True)
            encoded = {k: v.to(device) for k, v in encoded.items()}
            generated = model.generate(
                **encoded, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            for row_ids in generated:
                reply = tokenizer.decode(
                    row_ids[encoded["input_ids"].shape[1]:], skip_special_tokens=True
                ).strip().lower()
                word = "".join(ch for ch in reply.split()[0] if ch.isalpha()) if reply.split() else ""
                if word in {"toxic", "safe"}:
                    predictions.append(word)
                else:
                    invalid += 1
                    predictions.append("safe")
            print(f"  {min(start + BATCH, len(prompts))}/{len(prompts)}", flush=True)
    return predictions, invalid


def _f1(y_true: list[str], y_pred: list[str], label: str) -> float:
    tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == label and p == label)
    fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != label and p == label)
    fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == label and p != label)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def score(name: str, y_true: list[str], y_pred: list[str], invalid: int) -> dict:
    toxic_f1 = _f1(y_true, y_pred, "toxic")
    safe_f1 = _f1(y_true, y_pred, "safe")
    correct = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == p)
    return {
        "model": name,
        "accuracy": round(correct / len(y_true), 4),
        "macro_f1": round((toxic_f1 + safe_f1) / 2, 4),
        "toxic_f1": round(toxic_f1, 4),
        "safe_f1": round(safe_f1, 4),
        "invalid_rate": round(invalid / len(y_true), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--artifacts", type=Path, default=HERE / "artifacts")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    prompts, labels = prompts_and_labels()
    print(f"eval rows={len(prompts)} toxic={labels.count('toxic')}")
    tuned_dir = find_merged_dir(args.artifacts)
    print(f"tuned dir: {tuned_dir}")

    print("scoring untuned baseline...")
    base_pred, base_invalid = predict(args.base_model, prompts, args.device)
    base = score("untuned_base", labels, base_pred, base_invalid)
    print(base)

    print("scoring tuned...")
    tuned_pred, tuned_invalid = predict(str(tuned_dir), prompts, args.device)
    tuned = score("tuned_lora", labels, tuned_pred, tuned_invalid)
    print(tuned)

    results = {
        "dataset": "google/civil_comments (toxicity>=0.5, natural prevalence sample)",
        "base_model": args.base_model,
        "untuned_base": base,
        "tuned_lora": tuned,
        "macro_f1_gain_points": round((tuned["macro_f1"] - base["macro_f1"]) * 100, 2),
    }
    (HERE / "results_phase_b.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
