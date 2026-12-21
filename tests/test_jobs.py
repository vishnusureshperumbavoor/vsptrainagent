"""Lifecycle of a detached remote training job, against a fake transport."""

from __future__ import annotations

import pytest

from vsptrainagents.jobs import RemoteTrainingJob
from vsptrainagents.trainers.persona import FAILED_MARKER, SUCCESS_MARKER
from vsptrainagents.trainers.planner import TrainingSpec
from vsptrainagents.transport import TransportError


class FakeTransport:
    def __init__(self, *, active=True, exit_code="0", log=None) -> None:
        self.active = active
        self.exit_code = exit_code
        self.log_lines = log or [f"{SUCCESS_MARKER}: merged=/tmp/out gguf=/tmp/out/model.gguf"]
        self.files: dict[str, str] = {}
        self.calls: list[str] = []
        self.paused = False

    def active_instance(self):
        if not self.active:
            return None
        return {"machine_id": "42", "status": "Running", "host": "1.2.3.4", "gpu_type": "A30"}

    def create(self, gpu: str, name: str = "trainer", hdd: int = 50):
        self.calls.append(f"create:{gpu}:{name}:{hdd}")
        return {"machine_id": "43", "host": "5.6.7.8"}

    def ensure_dir(self, path: str) -> None:
        self.calls.append(f"mkdir:{path}")

    def upload(self, local_path, remote_path: str) -> bool:
        self.calls.append(f"upload:{remote_path}")
        return True

    def upload_text(self, content: str, remote_path: str, **kwargs) -> str:
        self.calls.append(f"secret:{remote_path}")
        self.files[remote_path] = content
        return remote_path

    def run(self, command: str, **kwargs):
        self.calls.append(f"run:{command.split()[0]}")
        return 0, ""

    def spawn(self, command: str, *, log_path: str, workdir: str, **kwargs):
        self.calls.append(f"spawn:{workdir}")
        self.files[log_path] = "\n".join(self.log_lines)
        self.files[log_path.replace("train.log", "train.exit")] = self.exit_code
        return 0, ""

    def tail(self, remote_path: str, lines: int = 40, **kwargs) -> str:
        return "\n".join(self.log_lines[-lines:])

    def exists(self, remote_path: str, **kwargs) -> bool:
        return remote_path in self.files

    def read_text(self, remote_path: str, **kwargs) -> str:
        return self.exit_code

    def remove(self, remote_path: str, **kwargs) -> None:
        self.calls.append(f"remove:{remote_path}")

    def pause(self, machine_id=None) -> bool:
        self.paused = True
        self.calls.append("pause")
        return True

    def download(self, remote_path: str, local_path: str) -> bool:
        self.calls.append(f"download:{remote_path}")
        return True


def spec(**overrides) -> TrainingSpec:
    values = {
        "name": "run",
        "dataset": "/tmp/data.jsonl",
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
    }
    values.update(overrides)
    return TrainingSpec(**values)


def test_a_successful_run_stages_polls_and_does_not_pause_an_adopted_instance() -> None:
    transport = FakeTransport()
    job = RemoteTrainingJob(transport, spec(), interval=1)

    result = job.run()

    assert result["status"] == "succeeded"
    assert result["exit_code"] == 0
    assert any(call.startswith("upload:/home/vsp_train/run-") for call in transport.calls)
    assert any(call.startswith("spawn:") for call in transport.calls)
    assert transport.paused is False


def test_a_created_instance_is_paused_when_auto_pause_is_on() -> None:
    transport = FakeTransport(active=False)
    job = RemoteTrainingJob(transport, spec(auto_pause=True), interval=1)

    result = job.run()

    assert result["status"] == "succeeded"
    assert any(call.startswith("create:") for call in transport.calls)
    assert transport.paused is True


def test_a_failed_exit_code_is_reported() -> None:
    transport = FakeTransport(exit_code="1", log=[f"{FAILED_MARKER}: boom"])
    job = RemoteTrainingJob(transport, spec(), interval=1)

    result = job.run()

    assert result["status"] == "failed"
    assert result["exit_code"] == 1
    assert result["failed_marker"] is True


def test_a_missing_success_marker_fails_even_with_exit_zero() -> None:
    transport = FakeTransport(exit_code="0", log=["just some output"])
    job = RemoteTrainingJob(transport, spec(), interval=1)

    assert job.run()["status"] == "failed"


def test_a_publish_run_uploads_then_removes_the_token_file() -> None:
    transport = FakeTransport()
    job = RemoteTrainingJob(transport, spec(push_to_hf="org/name"), hf_token="hf_secret", interval=1)

    result = job.run()

    assert result["status"] == "succeeded"
    assert any(call.startswith("secret:") for call in transport.calls)
    assert any(call.startswith("remove:") for call in transport.calls)


def test_a_paused_instance_must_be_resumed_explicitly() -> None:
    transport = FakeTransport()
    transport.active_instance = lambda: {
        "machine_id": "42",
        "status": "Paused",
        "host": "1.2.3.4",
        "gpu_type": "A30",
    }
    job = RemoteTrainingJob(transport, spec(), interval=1)

    with pytest.raises(TransportError, match="resume it"):
        job.run()


def test_an_eval_dataset_is_uploaded_with_the_training_data() -> None:
    transport = FakeTransport()
    job = RemoteTrainingJob(
        transport, spec(eval_dataset="/tmp/eval.jsonl", group_key="patient_id"), interval=1
    )

    assert job.run()["status"] == "succeeded"
    assert any(call.endswith("/eval.jsonl") for call in transport.calls)


def test_auto_gpu_is_resolved_before_provisioning() -> None:
    transport = FakeTransport(active=False)
    job = RemoteTrainingJob(transport, spec(gpu="auto"), interval=1)

    assert job.run()["status"] == "succeeded"
    assert any(call.startswith("create:A30:") for call in transport.calls)


def test_artifacts_can_be_downloaded(tmp_path) -> None:
    transport = FakeTransport()
    job = RemoteTrainingJob(transport, spec(), interval=1)
    job.run()

    assert job.download(tmp_path / "out") is True
    assert any(call.startswith("download:") for call in transport.calls)
