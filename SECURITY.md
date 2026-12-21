# Security Policy

`vsptrainagents` runs on a thin developer machine and on rented GPUs. The
controls below exist because both ends handle credentials and execute remote
commands.

## Secrets

* **Never commit tokens.** `.env`, `*.secret`, model weights and GGUF files are
  gitignored.
* Use `HF_TOKEN` (Hugging Face, write scope) and `JARVIS_LABS_API_TOKEN`
  (JarvisLabs). `--hf-token` exists only as a fallback for CI; prefer the
  environment.
* Tokens are never placed in generated code, shell command lines or logs.
  A publish run uploads a mode-`600` file to the GPU, the remote shell reads it
  with `cat`, and `jobs.py` removes it in a `finally` block.
* `security.redact_secrets()` runs over every exception and subprocess line that
  is printed.

## Command execution

* No `shell=True`.
* Local commands use argument lists.
* Remote commands are composed from validated values and every fragment is
  quoted with `shlex.quote`.
* Model ids, repo ids, GPU ids and quantization profiles are allow-listed.
* When Jupyter credentials are saved (`gpu adopt --jupyter-url ...` with the
  password in `JARVIS_JUPYTER_PASSWORD`), exec/upload/download prefer the
  Jupyter HTTPS transport (port 443) over SSH — this keeps the tools working
  from networks that block outbound port 22. The credentials live in
  `~/.vsptrainagents/jarvislabs_instances.json`; treat that file like a token.

## Cost and resource safety

* `train` validates the spec and can print a GPU/INR plan before provisioning.
* Training is detached and polled; a dropped SSH session does not kill the run.
* A newly created GPU instance is paused when the run ends (`--no-auto-pause`
  disables this). An adopted instance is never paused implicitly.
* Datasets larger than 20 GiB are rejected; publish datasets through the Hub
  instead of uploading them with the trainer.

## Repository checks

`python scripts/check_quality.py` enforces:

1. file and function size ratchets;
2. import-layer boundaries (datasets are pure, commands do not touch vendor, the
   CLI does not import torch or the transport);
3. frozen `vendor/jarvis_harness/` checksums;
4. near-duplicate detection, so renamed copies of a function are still caught.

`ruff check .` and `python -m pytest` run in CI on every push.

## Reporting

Open a private security advisory on GitHub, or contact the maintainer directly.
Do not file a public issue containing a token, a private repository name or
patient/user data.
