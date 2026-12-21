"""Civil Comments audit/split/baseline experiment (Phase A, CPU-only).

Validates the vsptrainagents audit+split features on Google's own benchmark
dataset: imbalance profile, metric recommendation, group-disjoint split
(leakage check), majority-baseline trap, and a class-balanced TF-IDF
baseline. This is NOT the LLM fine-tune replication (Phase B, GPU).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from datasets import load_dataset  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402

from vsptrainagents.datasets.audit import (  # noqa: E402
    audit_samples,
    find_group_overlap,
    split_samples,
)

SEED = 42
N_TOXIC = 2000
N_SAFE = 6000
OUT = Path(__file__).with_name("results.json")


def main() -> dict:
    ds = load_dataset("google/civil_comments", split="train")
    # Labels are annotator-fraction toxicity scores; binarize at >= 0.5.
    toxicity = ds["toxicity"]
    is_toxic = [value >= 0.5 for value in toxicity]
    prevalence = sum(is_toxic) / len(ds)
    print(f"full train rows={len(ds)} toxic(>=0.5) prevalence={prevalence:.4%}")

    # Natural-prevalence sample: do NOT resample away the imbalance — the
    # audit/metric-recommendation path is exactly what must handle it.
    rng = random.Random(SEED)
    chosen = rng.sample(range(len(ds)), N_TOXIC + N_SAFE)
    rows = [
        {"text": ds[i]["text"], "label": "toxic" if is_toxic[i] else "safe"}
        for i in chosen
    ]
    print(f"sampled rows={len(rows)} (toxic={N_TOXIC}, safe={N_SAFE})")

    audit = audit_samples(rows, group_key="text", label_key="label")
    print("audit:", {k: audit[k] for k in
          ("groups", "multi_sample_groups", "duplicate_exact",
           "majority_label_share", "imbalance_ratio", "recommended_metric")})

    train, test, split_report = split_samples(
        rows, test_fraction=0.2, seed=SEED, group_key="text", label_key="label"
    )
    overlap = find_group_overlap(train, test, group_key="text")
    print(f"split train={len(train)} test={len(test)} group_overlap={len(overlap)}")
    print(f"test label counts: toxic={sum(r['label']=='toxic' for r in test)} "
          f"safe={sum(r['label']=='safe' for r in test)}")

    y_test = [r["label"] for r in test]
    majority = ["safe"] * len(y_test)
    majority_metrics = {
        "accuracy": round(accuracy_score(y_test, majority), 4),
        "macro_f1": round(f1_score(y_test, majority, average="macro"), 4),
    }

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=30_000),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )
    model.fit([r["text"] for r in train], [r["label"] for r in train])
    pred = model.predict([r["text"] for r in test])
    tfidf_metrics = {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "macro_f1": round(f1_score(y_test, pred, average="macro"), 4),
        "toxic_f1": round(f1_score(y_test, pred, pos_label="toxic"), 4),
        "safe_f1": round(f1_score(y_test, pred, pos_label="safe"), 4),
    }

    results = {
        "dataset": "google/civil_comments",
        "phase": "A (CPU classical baseline; not the LLM replication)",
        "full_train_rows": len(ds),
        "toxic_prevalence_full": round(prevalence, 6),
        "sample": {
            "toxic": sum(r["label"] == "toxic" for r in rows),
            "safe": sum(r["label"] == "safe" for r in rows),
            "sampling": "natural prevalence, seed=42",
        },
        "seed": SEED,
        "audit": {
            "groups": audit["groups"],
            "multi_sample_groups": audit["multi_sample_groups"],
            "duplicate_exact": audit["duplicate_exact"],
            "majority_label_share": audit["majority_label_share"],
            "imbalance_ratio": audit["imbalance_ratio"],
            "recommended_metric": audit["recommended_metric"],
        },
        "split": {
            "train": len(train),
            "test": len(test),
            "group_overlap": len(overlap),
        },
        "majority_baseline": majority_metrics,
        "tfidf_logreg_balanced": tfidf_metrics,
    }
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
