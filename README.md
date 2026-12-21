# 🧠 vsptrainagents

**Independent fine-tuning, GGUF quantization and Hugging Face publishing harness.**

`vsptrainagents` is the training-only sibling of `vspagent`. It shares no runtime
code, state directory or package namespace with `vspagent`: the JarvisLabs
transport is vendored, frozen by sha256, and the CLI is self-contained.

It covers the full persona-model workflow:

1. **Prepare data** — normalize chat exports into ChatML JSONL, mask PII,
   deduplicate and sanitize; audit groups/labels and make a leakage-safe,
   group-disjoint train/test split (`dataset audit` / `dataset split`).
2. **Plan before spending** — validate the spec (including train/eval group
   overlap) and print a GPU/INR estimate before provisioning anything.
3. **Fine-tune** — LoRA SFT with assistant-only loss masking, locally or on a
   JarvisLabs GPU. With `--eval-dataset`, the tuned model must beat the
   untuned baseline's held-out loss or the merge/publish is refused
   (`metrics.json` keeps the receipt).
4. **Merge & quantize** — merge the adapter into the base weights and produce a
   GGUF file with llama.cpp.
5. **Publish** — upload the merged model and GGUF to the Hugging Face Hub with a
   generated model card.

> **Thin-host rule:** the local machine never needs `torch` or CUDA. Heavy
> packages are imported only inside functions and installed on the GPU box.

---

## 📦 Install

```bash
pip install vsptrainagents
# with JarvisLabs lifecycle support:
pip install "vsptrainagents[jarvis]"
# local training extras (or just use a JarvisLabs GPU):
pip install "vsptrainagents[train]"
```

The CLI is `vsptrainagents` (alias: `vsp-train`).

---

## 🔐 Safety model

| Risk | Control |
| :--- | :--- |
| Token leaks | `HF_TOKEN` is read from the environment, uploaded as a mode-`600` file, deleted after the run, and redacted from every printed line. Tokens are never interpolated into generated code. |
| Shell injection | Remote commands are built from validated allow-lists and `shlex.quote`; no `shell=True` anywhere. |
| Expensive mistakes | `train --plan` validates the spec and prints GPU/cost before provisioning. Unknown GPUs, quantization profiles, repo ids and oversized datasets are rejected. |
| Runaway GPU billing | Detached training writes an exit-code file; newly created instances are auto-paused. Adopted instances are never paused implicitly. |
| Agent sprawl | `scripts/check_quality.py` enforces file/function size ratchets, import boundaries, near-duplicate detection and frozen vendored code. |

See [SECURITY.md](SECURITY.md) and [AGENTS.md](AGENTS.md).

---

## 🛠️ Quickstart

### 1. Prepare a dataset

```bash
vsptrainagents dataset clean \
  -i ./train_persona.jsonl \
  -o ./train_persona_clean.jsonl \
  --mask-pii
```

`dataset clean` drops repeated answers, code dumps, oversized URLs and short
filler turns; `--mask-pii` redacts phone numbers and emails.

`dataset audit` profiles leakage groups, duplicates and label balance (and
recommends macro-F1 over accuracy when labels are imbalanced); `dataset split`
writes a group-disjoint, label-stratified train/test pair so the same prompt
(or `--group-key patient_id`) can never land on both sides:

```bash
vsptrainagents dataset split -i ./train_persona_clean.jsonl \
  --train-out ./train.jsonl --test-out ./eval.jsonl --group-key patient_id
```

### 2. Plan, then train on a JarvisLabs GPU

```bash
export JARVIS_LABS_API_TOKEN=...
export HF_TOKEN=...                 # only needed for publishing

vsptrainagents train \
  --name persona-qwen \
  --backend jarvis \
  --gpu auto \
  --dataset ./train_persona_clean.jsonl \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --epochs 3 \
  --quantize q4_k_m \
  --push-to-hf your-user/vsp-persona-qwen-0.5b \
  --plan
```

Remove `--plan` to provision, train, quantize and publish. The default is to
auto-pause a **newly created** instance when the run ends.

### 3. Train locally

```bash
vsptrainagents train \
  --backend local \
  --dataset ./train_persona_clean.jsonl \
  --epochs 3
```

### 4. Publish an existing artifact directory

```bash
vsptrainagents publish \
  --dir ./vsp_model_output/merged \
  --repo your-user/vsp-persona-qwen-0.5b \
  --name persona-qwen \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --metrics-json ./vsp_model_output/metrics.json
```

### 5. Manage the GPU

```bash
vsptrainagents gpu doctor
vsptrainagents gpu list
vsptrainagents gpu create --gpu A30 --name trainer
vsptrainagents gpu adopt 203.0.113.10 --gpu A30
vsptrainagents gpu exec -c "nvidia-smi"
vsptrainagents gpu pause
```

---

## 🧱 Layout

| Path | Responsibility |
| :--- | :--- |
| `vsptrainagents/cli.py` | Argument wiring only |
| `vsptrainagents/commands/` | One module per command group |
| `vsptrainagents/datasets/` | Pure text transforms (cleaning, PII masking) |
| `vsptrainagents/trainers/` | Planner (pure), persona trainer, GGUF bridge |
| `vsptrainagents/hub/` | Model cards and Hub publishing |
| `vsptrainagents/transport/` | Adapter over the vendored Jarvis harness |
| `vendor/jarvis_harness/` | Frozen third-party transport (sha256 in `quality/budgets.json`) |
| `scripts/` | Quality gate and near-duplicate detector |
| `tests/` | No GPU, no network |

---

## ✅ Definition of done

Every change must pass all three, and they run in CI:

```bash
ruff check .
python scripts/check_quality.py
python -m pytest
```

---

## 📄 License

MIT License © [Vishnu Suresh Perumbavoor](https://github.com/vishnusureshperumbavoor)
