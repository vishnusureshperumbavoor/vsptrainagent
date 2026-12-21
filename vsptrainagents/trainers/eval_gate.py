"""Held-out eval gate: baseline-vs-tuned loss, receipt, and publish veto.

Extracted from ``persona.py`` to keep that module under the size ratchet.
Heavy imports (torch) stay inside the functions that need them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EVAL_MARKER = "=== EVAL_GATE"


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


