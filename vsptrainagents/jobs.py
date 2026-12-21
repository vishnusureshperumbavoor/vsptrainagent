"""Detached remote training jobs on a JarvisLabs GPU.

The GPU never runs anything from the local shell inline.  A job is staged in
``/home/vsp_train/<job_id>/``, spawned with ``setsid`` and then polled from its
log and exit-code files.  Because the run is detached, a dropped SSH connection
does not kill training.
"""

from __future__ import annotations

import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vsptrainagents import security
from vsptrainagents.trainers.persona import FAILED_MARKER, SUCCESS_MARKER
from vsptrainagents.trainers.planner import TrainingSpec, choose_gpu
from vsptrainagents.transport import JarvisTransport, TransportError

REMOTE_ROOT = "/home/vsp_train"
PIP_PACKAGES = (
    "transformers",
    "peft",
    "datasets",
    "accelerate",
    "huggingface_hub",
    "cmake",
    "gguf",
    "sentencepiece",
)


@dataclass
class JobLayout:
    """Every remote path for one run, derived from its id."""

    job_id: str
    root: str = REMOTE_ROOT

    @property
    def remote_dir(self) -> str:
        return f"{self.root}/{self.job_id}"

    @property
    def code_dir(self) -> str:
        return f"{self.remote_dir}/code"

    @property
    def dataset(self) -> str:
        return f"{self.remote_dir}/dataset.jsonl"

    @property
    def eval_dataset(self) -> str:
        return f"{self.remote_dir}/eval.jsonl"

    @property
    def log(self) -> str:
        return f"{self.remote_dir}/train.log"

    @property
    def exit_file(self) -> str:
        return f"{self.remote_dir}/train.exit"

    @property
    def token_file(self) -> str:
        return f"{self.remote_dir}/.hf_token"

    @property
    def output_dir(self) -> str:
        return f"{self.remote_dir}/output"


def new_layout(prefix: str = "run") -> JobLayout:
    return JobLayout(job_id=f"{prefix}-{uuid.uuid4().hex[:12]}")


def build_install_command() -> str:
    packages = " ".join(PIP_PACKAGES)
    return f"python3 -m pip install -q --upgrade {packages}"


def build_remote_command(
    spec: TrainingSpec,
    layout: JobLayout,
    *,
    token_file: str | None = None,
) -> str:
    """Build the exact shell string executed on the GPU (fully quoted)."""
    import shlex

    arguments = [
        "-m",
        "vsptrainagents.trainers.persona",
        "--dataset",
        layout.dataset,
        "--name",
        spec.name,
        "--base-model",
        spec.base_model,
        "--output-dir",
        layout.output_dir,
        "--epochs",
        str(spec.epochs),
        "--batch-size",
        str(spec.batch_size),
        "--grad-accum",
        str(spec.grad_accum),
        "--lr",
        str(spec.learning_rate),
        "--max-seq-len",
        str(spec.max_seq_len),
        "--quantize",
        spec.quantize or "",
    ]
    if spec.eval_dataset:
        arguments += ["--eval-dataset", layout.eval_dataset]
        if spec.group_key:
            arguments += ["--group-key", spec.group_key]
        if not spec.require_improvement:
            arguments.append("--allow-eval-regression")
    if spec.push_to_hf:
        arguments += ["--push-to-hf", spec.push_to_hf]
        if not spec.private:
            arguments.append("--public")

    env = "PYTHONUNBUFFERED=1 "
    if token_file:
        env += f'HF_TOKEN="$(cat {shlex.quote(token_file)})" '
    invocation = "python3 -u " + " ".join(shlex.quote(part) for part in arguments)
    return f"{env}{invocation}; echo $? > {shlex.quote(layout.exit_file)}"


class RemoteTrainingJob:
    """Stage, spawn, poll and collect one fine-tuning run."""

    def __init__(
        self,
        transport: JarvisTransport,
        spec: TrainingSpec,
        *,
        job: JobLayout | None = None,
        hf_token: str | None = None,
        source_root: str | Path | None = None,
        timeout: int = 6 * 3600,
        interval: int = 10,
    ) -> None:
        self.transport = transport
        self.spec = spec
        self.job = job or new_layout(spec.name)
        self.hf_token = hf_token or ""
        self.source_root = Path(source_root or Path(__file__).resolve().parent)
        self.timeout = timeout
        self.interval = interval
        self.created = False

    def _ensure_instance(self) -> str:
        instance = self.transport.active_instance()
        if instance:
            status = str(instance.get("status", "")).lower()
            if status == "running":
                return str(instance.get("machine_id"))
            raise TransportError(
                f"active instance {instance.get('machine_id')} is {status or 'not running'}; "
                "resume it with `vsptrainagents gpu resume` or destroy it first"
            )
        gpu = self.spec.gpu
        if gpu.lower() == "auto":
            gpu = choose_gpu(self.spec)
        print(f"Provisioning a {gpu} GPU instance...", flush=True)
        created = self.transport.create(gpu, name=f"train-{self.spec.name}")
        self.created = True
        return str(created.get("machine_id"))

    def _stage_package(self) -> Path:
        staging = Path(tempfile.mkdtemp(prefix="vsptrain-src-"))
        target = staging / "vsptrainagents"
        shutil.copytree(
            self.source_root,
            target,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )
        return target

    def _upload_inputs(self) -> None:
        self.transport.ensure_dir(self.job.remote_dir)
        self.transport.ensure_dir(self.job.code_dir)
        if not self.transport.upload(self.spec.dataset, self.job.dataset):
            raise TransportError(f"failed to upload dataset to {self.job.dataset}")
        if self.spec.eval_dataset and not self.transport.upload(
            self.spec.eval_dataset, self.job.eval_dataset
        ):
            raise TransportError(f"failed to upload eval dataset to {self.job.eval_dataset}")

        package = self._stage_package()
        try:
            if not self.transport.upload(package, self.job.code_dir):
                raise TransportError("failed to upload the trainer package")
        finally:
            shutil.rmtree(package.parent, ignore_errors=True)

    def _install(self) -> None:
        print("Installing training packages on the GPU...", flush=True)
        code, out = self.transport.run(build_install_command())
        if code != 0:
            tail = security.redact_secrets(out)[-1500:]
            raise TransportError(f"dependency install failed (exit {code}): {tail}")

    def _spawn(self) -> None:
        command = build_remote_command(
            self.spec,
            self.job,
            token_file=self.job.token_file if self.spec.push_to_hf else None,
        )
        code, out = self.transport.spawn(
            f"bash -lc {_quote(command)}", log_path=self.job.log, workdir=self.job.code_dir
        )
        if code != 0:
            raise TransportError(f"could not spawn the trainer: {out.strip()}")

    def _poll(self) -> tuple[int, str]:
        deadline = time.time() + self.timeout
        printed = 0
        while time.time() < deadline:
            lines = self.transport.tail(self.job.log, lines=200).splitlines()
            if printed > len(lines):
                printed = 0
            for line in lines[printed:]:
                print(security.redact_secrets(line), flush=True)
            printed = len(lines)
            if self.transport.exists(self.job.exit_file):
                raw = self.transport.read_text(self.job.exit_file)
                return _parse_exit(raw), "\n".join(lines)
            time.sleep(self.interval)
        raise TransportError(
            f"training did not finish within {self.timeout}s; "
            f"the job is still detached at {self.job.remote_dir}"
        )

    def run(self) -> dict[str, Any]:
        """Execute the whole lifecycle and return a result summary."""
        instance_id = self._ensure_instance()
        try:
            self._upload_inputs()
            if self.spec.push_to_hf:
                if not self.hf_token:
                    raise TransportError("--push-to-hf requires HF_TOKEN or --hf-token")
                self.transport.upload_text(self.hf_token, self.job.token_file)
            self._install()
            self._spawn()
            exit_code, tail = self._poll()
        finally:
            if self.spec.push_to_hf:
                try:
                    self.transport.remove(self.job.token_file)
                except Exception as exc:  # noqa: BLE001 - cleanup must not hide the result
                    print(
                        f"Warning: could not remove the token file: "
                        f"{security.redact_secrets(str(exc))}",
                        flush=True,
                    )
            if self.spec.auto_pause and self.created:
                self._pause()

        status = "succeeded" if exit_code == 0 else "failed"
        if SUCCESS_MARKER not in tail:
            status = "failed"
        return {
            "status": status,
            "exit_code": exit_code,
            "instance_id": instance_id,
            "job_id": self.job.job_id,
            "remote_dir": self.job.remote_dir,
            "log_tail": tail,
            "failed_marker": FAILED_MARKER in tail,
        }

    def _pause(self) -> None:
        try:
            self.transport.pause()
            print("Instance paused; compute billing stopped.", flush=True)
        except Exception as exc:  # noqa: BLE001 - a pause failure must not hide the run result
            print(f"Warning: could not pause the instance: {security.redact_secrets(str(exc))}", flush=True)

    def download(self, local_dir: str | Path) -> bool:
        Path(local_dir).expanduser().mkdir(parents=True, exist_ok=True)
        return self.transport.download(self.job.output_dir, str(Path(local_dir).expanduser()))


def _quote(text: str) -> str:
    import shlex

    return shlex.quote(text)


def _parse_exit(raw: str) -> int:
    try:
        return int((raw or "").strip().splitlines()[0])
    except (ValueError, IndexError):
        return 1
