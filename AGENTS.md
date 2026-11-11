# 🤖 AGENTS.md — VSP Train Agents Instruction Manual

Instructions for autonomous coding agents working on this repository.
Read **How This Codebase Stays Small** before adding code.

`vsptrainagents` is **independent of `vspagent`**. It does not import
`vspagent`, share its state directory, or call its CLI. The JarvisLabs transport
is vendored in `vendor/jarvis_harness/` and frozen by sha256.

---

## 📏 How This Codebase Stays Small

This repository is maintained mostly by coding agents. Layout is enforced
mechanically, not by good intentions.

### Definition of done

```bash
.venv/bin/ruff check .
.venv/bin/python scripts/check_quality.py
.venv/bin/python -m pytest
```

They take seconds and need no GPU and no network. If a test needs a GPU, it is
testing at the wrong layer — use a fake transport.

### Where code goes

| You are adding… | Put it in | Never in |
| :--- | :--- | :--- |
| A CLI command | `vsptrainagents/commands/<group>.py` | `cli.py` |
| Dataset parsing/cleaning | `vsptrainagents/datasets/` | `commands/` |
| Training math or validation | `vsptrainagents/trainers/planner.py` | the CLI |
| A heavy training step | `vsptrainagents/trainers/` with the import inside the function | module top level |
| A remote-GPU primitive | `vsptrainagents/transport/` **and** a fake in `tests/` | a command |
| A remote job lifecycle change | `vsptrainagents/jobs.py` | a trainer |
| Hub publishing | `vsptrainagents/hub/` | a trainer |

`cli.py` is wiring only: add a subparser module, not another `if` branch.

### Hard limits — `quality/budgets.json`

| Rule | Limit |
| :--- | :--- |
| New file | 500 lines (warn at 300) |
| Function | 120 lines (warn at 80) |
| `vendor/jarvis_harness/` | frozen, verified by sha256 |
| Near-duplicate code | 0 duplicated lines (ratchet to stay at 0) |

The budget file is a **ratchet**: limits may go down, never up. Raising one is a
deliberate edit that appears in review as a change to that file.

### Frozen vendored code

`vendor/jarvis_harness/` is third-party. Do not edit, reformat or "improve" it —
the gate fails on a checksum mismatch. To upgrade it, re-copy the files from
upstream `vspagent`, keep the package/state paths independent, and update the
hashes in `quality/budgets.json` in the same commit.

### Import boundaries

Enforced by `scripts/check_quality.py`:

* `datasets/` may not import `subprocess`, torch, transformers, peft or the
  transport — it is pure text processing.
* `trainers/` may not import the transport or command layer.
* `commands/` may not import `vendor` directly; go through
  `vsptrainagents.transport`.
* `cli.py` may not import the transport or any heavy package.
* `tests/` may not import torch, transformers, peft or the vendored client.

---

## 🔐 Security rules (non-negotiable)

1. **Never commit a token.** `.env` and `*.secret` are gitignored. Use
   `HF_TOKEN` / `JARVIS_LABS_API_TOKEN` from the environment.
2. **Never interpolate a secret into a command or generated script.** The remote
   trainer receives `HF_TOKEN="$(cat /home/vsp_train/<job>/.hf_token)"`; the file
   is mode `600` and removed in a `finally` block.
3. **Never use `shell=True`.** Build argument lists, or quote every remote
   fragment with `shlex.quote`.
4. **Validate before provisioning.** Dataset paths, model ids, repo ids, GPU ids
   and quantization profiles pass through `vsptrainagents/security.py` and
   `trainers/planner.py` first.
5. **Redact output.** Anything printed from a subprocess or exception goes
   through `security.redact_secrets()`.
6. **Do not silently pause an adopted GPU.** Auto-pause only applies to an
   instance this run created; a user's existing instance is left alone.
7. **No heavy imports on the thin host.** `torch`, `transformers`, `peft`,
   `datasets` and `huggingface_hub` are imported inside the functions that use
   them, so `--help`, `doctor`, planning and the test suite stay fast.

---

## ⚡ Remote execution model

Training is **detached** (fire and poll):

1. Stage `/home/vsp_train/<job_id>/` with the dataset and a copy of the
   `vsptrainagents` package.
2. Install runtime packages with `pip` on the GPU box.
3. Spawn:
   `setsid nohup bash -lc '<python -u -m vsptrainagents.trainers.persona ...; echo $? > train.exit>' > train.log 2>&1 < /dev/null &`
4. Poll `train.log` and `train.exit`; do not hold a blocking SSH call open for
   hours.
5. Parse the markers emitted by the trainer:
   `=== TRAIN_START`, `=== TRAIN_EPOCH`, `=== TRAIN_SUCCESS`, `=== TRAIN_FAILED`.

The marker strings are the contract between the trainer and `jobs.py`; change
them in both places and add a test.

---

## 🧪 Test pyramid

| File | Covers |
| :--- | :--- |
| `tests/test_datasets.py` | WhatsApp parsing, PII masking, cleaning |
| `tests/test_planner.py` | CPU-only validation, VRAM and cost estimation |
| `tests/test_security.py` | redaction, allow-lists, mode-600 writes |
| `tests/test_persona_contract.py` | loss masking, truncation, remote command quoting |
| `tests/test_jobs.py` | stage → install → spawn → poll → pause lifecycle on a fake |
| `tests/test_transport.py` | adapter quoting and secret upload |
| `tests/test_hub.py` | cards, publishing, refusal without a token |
| `tests/test_cli.py` | command registration and the `--plan` path |
| `tests/test_quality_gate.py` | the gate itself |
| `tests/test_clone_detection.py` | the near-duplicate detector |

Add the regression test in the cheapest layer that can catch it.
