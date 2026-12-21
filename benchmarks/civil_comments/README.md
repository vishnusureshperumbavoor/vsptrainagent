# Civil Comments replication (vsptrainagents)

A receipts-first replication of the accuracy-trap handling highlighted in
Google's Model Specializer paper, using only this repository's tooling.

**Setup:** `google/civil_comments` (1.80M rows), toxicity binarized at
≥0.5 (measured prevalence 8.0%). Natural-prevalence sample of 8,000
(seed 42), group-safe split by exact comment text → 6,400 train / 1,600 eval,
verified zero group overlap. Note Google's paper reports <0.2% toxic under
their binarization; ours differs, so absolute numbers aren't directly
comparable — the baseline→tuned gain on the same model is the comparison.

## Phase A — audit + classical baseline (`run_bench.py`, `results.json`)

- Audit: 4 duplicate-comment groups in 8,000 rows; 92.55% majority class
  (12.4:1) → macro-F1 recommended over accuracy.
- Majority baseline: 92.56% accuracy, **0.481 macro-F1** (toxic-F1 = 0).
- Class-balanced TF-IDF logistic regression: 92.31% accuracy,
  **0.682 macro-F1** (toxic-F1 0.406).

## Phase B — LLM fine-tune (`prep_chatml.py`, `eval_macro_f1.py`, `results_phase_b.json`)

LoRA SFT of `Qwen/Qwen2.5-0.5B-Instruct` (2 epochs) on the ChatML-split
training set via `vsptrainagents train --backend jarvis`, with the eval-gate
receipt (`baseline_eval_loss 0.313 → tuned 0.059`). Generation-based eval
(greedy, exact toxic/safe parsing) on the held-out 1,600:

| Model | Accuracy | Macro-F1 | Toxic-F1 |
| :--- | ---: | ---: | ---: |
| Untuned Qwen2.5-0.5B-Instruct | 0.636 | 0.482 | 0.200 |
| Tuned (LoRA, this repo) | 0.948 | **0.780** | 0.587 |

**Gain: +29.8 macro-F1 points** (Google reported +29.37 for open-weight
models on this dataset under their setup). Invalid-output rate 0% for both.

## Reproduce

```bash
pip install datasets scikit-learn          # Phase A
python benchmarks/civil_comments/run_bench.py

python benchmarks/civil_comments/prep_chatml.py
vsptrainagents train --backend jarvis --dataset benchmarks/civil_comments/chatml/train_chatml.jsonl \
  --eval-dataset benchmarks/civil_comments/chatml/eval_chatml.jsonl \
  --allow-eval-regression --epochs 2 --no-quantize --download
python benchmarks/civil_comments/eval_macro_f1.py --device cuda   # or cpu
```
