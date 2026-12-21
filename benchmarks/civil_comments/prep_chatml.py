"""Export the Phase A split as ChatML classification files for LoRA training."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from datasets import load_dataset  # noqa: E402

from vsptrainagents.datasets.audit import split_samples  # noqa: E402

SEED = 42
N = 8000
MAX_CHARS = 1500
OUT = Path(__file__).with_name("chatml")
PROMPT = (
    "Classify the following comment as toxic or safe. "
    "Reply with exactly one word: toxic or safe.\n\nComment: {text}"
)


def to_chatml(row: dict) -> dict:
    return {
        "messages": [
            {"role": "user", "content": PROMPT.format(text=row["text"])},
            {"role": "assistant", "content": row["label"]},
        ]
    }


def main() -> None:
    ds = load_dataset("google/civil_comments", split="train")
    is_toxic = [value >= 0.5 for value in ds["toxicity"]]
    rng = random.Random(SEED)
    chosen = rng.sample(range(len(ds)), N)
    rows = [
        {"text": ds[i]["text"], "label": "toxic" if is_toxic[i] else "safe"}
        for i in chosen
        if len(ds[i]["text"]) <= MAX_CHARS
    ]
    train, test, report = split_samples(
        rows, test_fraction=0.2, seed=SEED, group_key="text", label_key="label"
    )
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "train_chatml.jsonl", "w", encoding="utf-8") as handle:
        for row in train:
            handle.write(json.dumps(to_chatml(row), ensure_ascii=False) + "\n")
    with open(OUT / "eval_chatml.jsonl", "w", encoding="utf-8") as handle:
        for row in test:
            handle.write(json.dumps(to_chatml(row), ensure_ascii=False) + "\n")
    (OUT / "eval_labels.json").write_text(
        json.dumps([row["label"] for row in test]), encoding="utf-8"
    )
    print(f"train={len(train)} test={len(test)} overlap={report['group_overlap']}")
    print(f"test toxic={sum(r['label'] == 'toxic' for r in test)} "
          f"safe={sum(r['label'] == 'safe' for r in test)}")


if __name__ == "__main__":
    main()
